"""Event-driven replay with continuous decode and finite, paged KV pools.

This is not a vLLM scheduler. Prefills use fixed per-visit wall time and may
coincide with decode; every decoder uses the per-stream rate for the number of
resident sequences, including prefills. A decoder gets its next page before
working on its first token in that page. On a growth conflict the newest
resident is evicted, even if it is the stream asking for memory. Admissions
then wait for a tier completion, so the oldest resident can make progress.
A resumed stream pays cold setup and decodes its retained prefix to rebuild KV;
only unfinished fractional token work is discarded. No prefix KV crosses tiers.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import floor, fsum, inf, isfinite
from typing import Any, NamedTuple, Protocol

from .control import Tier


Row = Mapping[str, Any]
State = tuple[tuple[int, int, float], tuple[int, int, float]]
NEAR_FULL = 0.9


class ReplayModel(Protocol):
    @property
    def tiers(self) -> tuple[Tier, Tier]: ...

    def choose(self, policy: str, domain: str, question: str, state: State) -> tuple[str, int]: ...


class OpenVisit(NamedTuple):
    """Observable progress of one unfinished visit; its final length is not exposed."""
    request: int  # index of the arrival that owns the visit
    running: bool
    generated: int  # longest output produced so far, including an evicted prefix
    decoded: int  # output tokens resident in KV now; zero while waiting


class Arrival(NamedTuple):
    """Everything a dispatcher may use for one request."""
    index: int
    time: float
    domain: str
    question: str
    state: State
    visits: tuple[tuple[OpenVisit, ...], tuple[OpenVisit, ...]]  # gate, specialist


class KVCapacityError(ValueError):
    """A prompt or an attempted decode page cannot fit on an empty tier."""


@dataclass(frozen=True)
class _Request:
    index: int
    arrival: float
    row: Row
    mode: str
    cap: int


@dataclass
class _Visit:
    request: _Request
    outcome: Mapping[str, Any]
    prompt: int
    tokens: int
    setup_left: float = 0.0
    decoded: float = 0.0
    retained: int = 0
    page_end: int = 0
    memory: float = 0.0
    evicted: bool = False

    @property
    def target(self) -> int:
        return min(self.tokens, self.page_end)


@dataclass
class _Pressure:
    running_seconds: float = 0.0
    waiting_seconds: float = 0.0
    kv_fraction_seconds: float = 0.0
    queued_seconds: float = 0.0
    kv_ge_90_seconds: float = 0.0
    queued_and_kv_ge_90_seconds: float = 0.0
    kv_admission_blocked_seconds: float = 0.0
    max_running: int = 0
    max_waiting: int = 0
    max_kv_fraction: float = 0.0

    def add(self, dt: float, running: int, waiting: int, kv: float, kv_blocked: bool) -> None:
        self.running_seconds += dt * running
        self.waiting_seconds += dt * waiting
        self.kv_fraction_seconds += dt * kv
        self.queued_seconds += dt * (waiting > 0)
        self.kv_ge_90_seconds += dt * (kv >= NEAR_FULL)
        self.queued_and_kv_ge_90_seconds += dt * (waiting > 0 and kv >= NEAR_FULL)
        self.kv_admission_blocked_seconds += dt * kv_blocked
        self.max_running = max(self.max_running, running)
        self.max_waiting = max(self.max_waiting, waiting)
        self.max_kv_fraction = max(self.max_kv_fraction, kv)

    def report(self, elapsed: float) -> dict:
        scale = elapsed or 1.0
        return {
            "mean_running": self.running_seconds / scale,
            "mean_waiting": self.waiting_seconds / scale,
            "mean_kv_fraction": self.kv_fraction_seconds / scale,
            "max_running": self.max_running,
            "max_waiting": self.max_waiting,
            "max_kv_fraction": self.max_kv_fraction,
            "queued_seconds": self.queued_seconds,
            "queued_fraction": self.queued_seconds / scale,
            "kv_ge_90_seconds": self.kv_ge_90_seconds,
            "kv_ge_90_fraction": self.kv_ge_90_seconds / scale,
            "queued_and_kv_ge_90_seconds": self.queued_and_kv_ge_90_seconds,
            "queued_and_kv_ge_90_fraction": self.queued_and_kv_ge_90_seconds / scale,
            "kv_admission_blocked_seconds": self.kv_admission_blocked_seconds,
        }


@dataclass
class _Pool:
    tier: Tier
    name: str
    rates: tuple[float, ...] = field(init=False)
    waiting: list[tuple[int, _Visit]] = field(default_factory=list)
    active: dict[int, _Visit] = field(default_factory=dict)
    next_ticket: int = 0
    used: float = 0.0
    hold_admissions: bool = False
    kv_blocked: bool = False
    pressure: _Pressure = field(default_factory=_Pressure)
    preemptions: int = 0
    resumptions: int = 0
    recomputed_tokens: int = 0
    recompute_decode_seconds: float = 0.0
    recompute_prefill_seconds: float = 0.0
    cold_prefills: int = 0
    prefill_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not isfinite(self.tier.capacity) or self.tier.capacity <= 0:
            raise ValueError(f"{self.name} capacity must be finite and positive")
        if not isfinite(self.tier.setup) or self.tier.setup < 0:
            raise ValueError(f"{self.name} setup must be finite and nonnegative")
        if type(self.tier.block_tokens) is not int or self.tier.block_tokens <= 0:
            raise ValueError(f"{self.name} block_tokens must be a positive integer")
        if type(self.tier.max_num_seqs) is not int or self.tier.max_num_seqs <= 0:
            raise ValueError(f"{self.name} max_num_seqs must be a positive integer")
        self.rates = (0.0, *(self.tier.rate(b) for b in range(1, self.tier.max_num_seqs + 1)))
        if any(not isfinite(rate) or rate <= 0 for rate in self.rates[1:]):
            raise ValueError(f"{self.name} rates must be finite and positive")

    def state(self) -> tuple[int, int, float]:
        return len(self.active), len(self.waiting), min(self.used / self.tier.capacity, 1.0)

    def visits(self) -> tuple[OpenVisit, ...]:
        return (*(OpenVisit(v.request.index, True, max(v.retained, floor(v.decoded)), floor(v.decoded))
                  for v in self.active.values()),
                *(OpenVisit(v.request.index, False, v.retained, 0) for _, v in self.waiting))

    def _fits(self, memory: float) -> bool:
        return memory <= self.tier.capacity * (1.0 + 1e-12)

    def _reserve(self, visit: _Visit, generated: int) -> float:
        memory = self.tier.reserved(visit.prompt, generated)
        if not isfinite(memory) or memory < 0:
            raise ValueError(f"{self.name} reserved memory must be finite and nonnegative")
        if not self._fits(memory):
            raise KVCapacityError(
                f"{self.name} request {visit.request.row['id']!r} needs {memory:.6g} MiB "
                f"at {visit.prompt} prompt + {generated} generated tokens; "
                f"singleton capacity is {self.tier.capacity:.6g} MiB"
            )
        return memory

    def submit(self, request: _Request, outcome: Mapping[str, Any]) -> None:
        prompt = _tokens(outcome["prompt_tokens"], "prompt_tokens")
        visit = _Visit(request, outcome, prompt, _tokens(outcome["tokens"], "tokens"))
        visit.memory = self._reserve(visit, 0)
        heappush(self.waiting, (self.next_ticket, visit))
        self.next_ticket += 1

    def _refresh_memory(self) -> None:
        self.used = fsum(visit.memory for visit in self.active.values())

    def admit(self) -> bool:
        self.kv_blocked = False
        if self.hold_admissions or not self.waiting or len(self.active) == self.tier.max_num_seqs:
            return False
        ticket, visit = self.waiting[0]
        if not self._fits(self.used + visit.memory):
            self.kv_blocked = True
            return False
        heappop(self.waiting)
        visit.setup_left = self.tier.setup
        visit.decoded = 0.0
        visit.page_end = (-visit.prompt) % self.tier.block_tokens
        self.active[ticket] = visit
        self._refresh_memory()
        if visit.evicted:
            self.resumptions += 1
        else:
            self.cold_prefills += 1
        return True

    def completions(self) -> list[_Visit]:
        done = [ticket for ticket, v in self.active.items() if v.setup_left == 0 and v.decoded == v.tokens]
        if not done:
            return []
        visits = [self.active.pop(ticket) for ticket in done]
        self._refresh_memory()
        self.hold_admissions = False
        return visits

    def grow(self) -> None:
        # The dict keeps admission order; the last resident is the first victim.
        due = [ticket for ticket, v in self.active.items() if v.setup_left == 0 and v.decoded == v.page_end]
        for ticket in due:
            if (visit := self.active.get(ticket)) is None:
                continue
            memory = self._reserve(visit, visit.page_end + 1)
            while not self._fits(self.used - visit.memory + memory):
                victim_ticket, victim = self.active.popitem()
                self.preemptions += 1
                self.hold_admissions = True
                victim.evicted = True
                victim.retained = max(victim.retained, floor(victim.decoded))
                victim.memory = self._reserve(victim, 0)
                heappush(self.waiting, (victim_ticket, victim))
                self._refresh_memory()
                if victim_ticket == ticket:
                    break
            else:
                visit.memory = memory
                visit.page_end += self.tier.block_tokens
                self._refresh_memory()

    def next_step(self) -> float:
        if not self.active:
            return inf
        rate = self.rates[len(self.active)]
        return min(v.setup_left or (v.target - v.decoded) / rate for v in self.active.values())

    def advance(self, dt: float) -> None:
        self.pressure.add(dt, *self.state(), self.kv_blocked)
        rate = self.rates[len(self.active)]
        for visit in self.active.values():
            if visit.setup_left > 0:
                self.prefill_seconds += dt
                if visit.evicted:
                    self.recompute_prefill_seconds += dt
                visit.setup_left = max(0.0, visit.setup_left - dt)
            else:
                left = visit.target - visit.decoded
                decoded = visit.target if dt >= left / rate else min(visit.target, visit.decoded + dt * rate)
                if visit.decoded < visit.retained:
                    old, new = visit.decoded, min(decoded, visit.retained)
                    self.recomputed_tokens += floor(new) - floor(old)
                    self.recompute_decode_seconds += (new - old) / rate
                visit.decoded = decoded

    def report(self, elapsed: float) -> dict:
        return {
            **self.pressure.report(elapsed),
            "capacity_mib": self.tier.capacity,
            "kv_mib_seconds": self.pressure.kv_fraction_seconds * self.tier.capacity,
            "cold_prefills": self.cold_prefills,
            "prefill_seconds": self.prefill_seconds,
            "preemptions": self.preemptions,
            "resumptions": self.resumptions,
            "recomputed_tokens": self.recomputed_tokens,
            "recompute_decode_seconds": self.recompute_decode_seconds,
            "recompute_prefill_seconds": self.recompute_prefill_seconds,
        }


def _tokens(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _flag(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def replay(
    events: Sequence[tuple[float, Row]], model: ReplayModel, policy: str,
) -> tuple[list[dict], dict]:
    """Run a policy that sees only the tier counts and KV fractions."""
    return run(events, model.tiers, lambda a: model.choose(policy, a.domain, a.question, a.state))


def run(
    events: Sequence[tuple[float, Row]], tiers: tuple[Tier, Tier], dispatch: Callable[[Arrival], tuple[str, int]],
) -> tuple[list[dict], dict]:
    """Return one result per arrival (chronological, with input order at ties).

    Resolve both tiers' completions (and enqueue cold referrals) before page
    growth, admissions, and external arrivals at the same time. Admission is
    FCFS per tier, uses only prompt memory, and obeys the sequence limit.
    A selected cap identifies a recorded potential outcome; it is never a
    reservation or a replacement for its observed generated length. Correctness
    and gate referral signals are used only at the end of the relevant visit.
    ``completed`` is a clock time. Pressure includes the full drain from time 0.
    """
    for at, _ in events:
        if type(at) not in (int, float) or not isfinite(at) or at < 0:
            raise ValueError("arrival times must be finite and nonnegative")
    timeline = sorted(events, key=lambda event: event[0])
    gate = _Pool(tiers[0], "gate")
    expert = _Pool(tiers[1], "specialist")
    results: dict[int, dict] = {}
    now = 0.0
    arrival = 0
    both_queued = both_full = both_pressured = 0.0

    def submit_expert(request: _Request) -> None:
        expert.submit(request, request.row["specialist"][str(request.cap)])

    def settle() -> None:
        while True:
            gate_done, expert_done = gate.completions(), expert.completions()
            for tier, visits in enumerate((gate_done, expert_done)):
                for visit in visits:
                    request, outcome = visit.request, visit.outcome
                    if tier == 0 and request.mode == "R" and _flag(outcome["unresolved"], "gate unresolved"):
                        submit_expert(request)
                        continue
                    results[request.index] = {
                        "id": request.row["id"],
                        "arrival": request.arrival,
                        "delay": now - request.arrival,
                        "mode": request.mode,
                        "cap": request.cap,
                        "correct": _flag(outcome["correct"], "correct"),
                        "referred": tier == 1 and request.mode == "R",
                        "completed": now,
                    }
            gate.grow()
            expert.grow()
            gate_admitted, expert_admitted = gate.admit(), expert.admit()
            if not gate_admitted and not expert_admitted:
                return

    while arrival < len(timeline) or gate.active or expert.active or gate.waiting or expert.waiting:
        at = timeline[arrival][0] if arrival < len(timeline) else inf
        until_arrival = at - now
        dt = min(until_arrival, gate.next_step(), expert.next_step())
        external = dt == until_arrival
        if not isfinite(dt) or dt < 0 or (dt == 0 and not external):
            raise RuntimeError("replay cannot advance with unfinished visits")
        if dt > 0:
            _, g_wait, g_kv = gate.state()
            _, e_wait, e_kv = expert.state()
            g_full, e_full = g_kv >= NEAR_FULL, e_kv >= NEAR_FULL
            both_queued += dt * (g_wait > 0 and e_wait > 0)
            both_full += dt * (g_full and e_full)
            both_pressured += dt * ((g_wait > 0 or g_full) and (e_wait > 0 or e_full))
            gate.advance(dt)
            expert.advance(dt)
        now = at if external else now + dt
        settle()
        if external:
            _, row = timeline[arrival]
            mode, cap = dispatch(Arrival(arrival, now, row["domain"], row["question"],
                                         (gate.state(), expert.state()), (gate.visits(), expert.visits())))
            if type(cap) is not int or not (
                (mode == "G" and cap == 0) or (mode in ("R", "S") and cap >= 0 and str(cap) in row["specialist"])
            ):
                raise ValueError(f"invalid decision: {(mode, cap)!r}")
            request = _Request(arrival, now, row, mode, cap)
            if mode == "S":
                submit_expert(request)
            else:
                gate.submit(request, row["gate"])
            settle()
            arrival += 1

    return [results[i] for i in range(len(timeline))], {
        "elapsed_seconds": now,
        "tiers": {pool.name: pool.report(now) for pool in (gate, expert)},
        "simultaneous": {
            key: {"seconds": value, "fraction": value / (now or 1.0)}
            for key, value in (("both_queued", both_queued), ("both_kv_ge_90", both_full), ("both_pressured", both_pressured))
        },
    }
