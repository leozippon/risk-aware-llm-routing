"""Multi-replica paged continuous-batching discrete-event simulator and statistical arrival tools.

Simulates N >= 1 homogeneous GPU replicas per tier with:
- 16-token KV page allocation, newest-resident eviction on page-growth conflicts, admission hold
  until completion, and token-proportional prefill rebuild of retained output prefixes;
- Serial GPU prefill stall interference (pausing co-resident decode streams during prefill);
- Batch-dependent per-stream decode rate r_j(running);
- Variable gate and specialist reasoning caps, endogenous confidence-threshold referral, and
  immediate `decline` / fallback value v_0;
- Stationary Poisson and non-stationary piecewise-rate / burst arrival generators, plus
  batch-means confidence intervals and tail-latency (P95, P99, CVaR95, TTFT, TPOT, goodput) metrics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
import random
from statistics import fmean, stdev
from time import perf_counter
from typing import Any

from scipy.stats import t as student_t

from .analysis import is_unresolved
from .benchmark import Question
from .physics import GATE, SPECIALIST, TIERS, TierPhysics
from .policy import ClusterSnapshot, Decision, OpenVisit, RoutingPolicy

NEAR_FULL = 0.9


class KVCapacityError(ValueError):
    """A single sequence's prompt or decode page exceeds an empty replica's KV pool."""


@dataclass(frozen=True)
class SimulatedRequest:
    """Complete per-arrival trajectory and outcome from a simulated cluster run."""

    index: int
    id: str
    cls: str
    arrival: float
    completed: float
    delay: float
    ttft: float | None
    decision: Decision
    referred: bool
    declined: bool
    quality: float
    net_value: float
    tpot: float | None = 0.0
    decoded_tokens: int = 0
    decision_microseconds: float = 0.0


@dataclass
class _ActiveRequest:
    index: int
    arrival: float
    row: Mapping[str, Any]
    cls: str
    decision: Decision
    decision_us: float
    first_prefill_done: float | None = None
    first_decode_started: float | None = None
    total_decoded_tokens: int = 0


@dataclass
class _Visit:
    request: _ActiveRequest
    outcome: Mapping[str, Any]
    prompt: int
    tokens: int
    prefill_left: float = 0.0
    decoded: float = 0.0
    retained: int = 0
    page_end: int = 0
    memory: float = 0.0
    evicted: bool = False
    prefill_completed_recorded: bool = False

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
        scale = elapsed if elapsed > 0 else 1.0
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
class _ReplicaPool:
    tier: TierPhysics
    replica_id: int
    serial_prefill_stall: bool = True
    speed_scale: float = 1.0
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
    recompute_prefill_seconds: float = 0.0
    cold_prefills: int = 0
    prefill_seconds: float = 0.0
    decoded_tokens_total: float = 0.0

    def __post_init__(self) -> None:
        self.rates = (
            0.0,
            *(self.tier.rate(b, speed_scale=self.speed_scale) for b in range(1, self.tier.max_num_seqs + 1)),
        )

    def state(self) -> tuple[int, int, float]:
        return len(self.active), len(self.waiting), min(self.used / self.tier.capacity_mib, 1.0)

    def open_visits(self) -> list[OpenVisit]:
        return [
            *(
                OpenVisit(v.request.index, True, math.floor(v.decoded), math.floor(v.decoded))
                for v in self.active.values()
            ),
            *(OpenVisit(v.request.index, False, v.retained, 0) for _, v in self.waiting),
        ]

    def _fits(self, memory: float) -> bool:
        return memory <= self.tier.capacity_mib * (1.0 + 1e-12)

    def _reserve(self, visit: _Visit, generated: int) -> float:
        memory = self.tier.reserved_mib(visit.prompt, generated)
        if not self._fits(memory):
            raise KVCapacityError(
                f"{self.tier.name}[{self.replica_id}] request {visit.request.row['id']!r} needs {memory:.6g} MiB "
                f"at {visit.prompt} prompt + {generated} generated tokens; pool is {self.tier.capacity_mib:.6g} MiB"
            )
        return memory

    def can_admit_immediately(self, prompt_tokens: int) -> bool:
        if self.hold_admissions or self.waiting or len(self.active) >= self.tier.max_num_seqs:
            return False
        m0 = self.tier.reserved_mib(prompt_tokens, 0)
        return self._fits(self.used + m0)

    def submit(self, request: _ActiveRequest, outcome: Mapping[str, Any]) -> None:
        prompt = _int_tokens(outcome["prompt_tokens"], "prompt_tokens")
        tokens = _int_tokens(outcome.get("completion_tokens", outcome.get("tokens")), "completion_tokens")
        visit = _Visit(request, outcome, prompt, tokens)
        visit.memory = self._reserve(visit, 0)
        heappush(self.waiting, (self.next_ticket, visit))
        self.next_ticket += 1

    def _refresh_memory(self) -> None:
        self.used = math.fsum(v.memory for v in self.active.values())

    def admit(self) -> bool:
        self.kv_blocked = False
        if self.hold_admissions or not self.waiting or len(self.active) == self.tier.max_num_seqs:
            return False
        ticket, visit = self.waiting[0]
        if not self._fits(self.used + visit.memory):
            self.kv_blocked = True
            return False
        heappop(self.waiting)
        prefill_toks = visit.prompt + visit.retained
        visit.prefill_left = self.tier.prefill_seconds(prefill_toks) / self.speed_scale
        visit.decoded = float(visit.retained)
        rem = (-visit.prompt - visit.retained) % self.tier.block_tokens
        visit.page_end = visit.retained + rem
        self.active[ticket] = visit
        self._refresh_memory()
        if visit.evicted:
            self.resumptions += 1
            self.recomputed_tokens += visit.retained
        else:
            self.cold_prefills += 1
        return True

    def completions(self, now: float) -> list[_Visit]:
        for v in self.active.values():
            if v.prefill_left == 0.0 and not v.prefill_completed_recorded:
                v.prefill_completed_recorded = True
                if v.request.first_prefill_done is None:
                    v.request.first_prefill_done = now
                if v.request.first_decode_started is None:
                    v.request.first_decode_started = now

        done = [ticket for ticket, v in self.active.items() if v.prefill_left == 0.0 and v.decoded == v.tokens]
        if not done:
            return []
        visits = [self.active.pop(ticket) for ticket in done]
        for v in visits:
            v.request.total_decoded_tokens += v.tokens
        self._refresh_memory()
        self.hold_admissions = False
        return visits

    def grow(self) -> None:
        due = [ticket for ticket, v in self.active.items() if v.prefill_left == 0.0 and v.decoded == v.page_end]
        for ticket in due:
            if (visit := self.active.get(ticket)) is None:
                continue
            if visit.decoded >= visit.tokens:
                continue
            memory = self._reserve(visit, visit.page_end + 1)
            while not self._fits(self.used - visit.memory + memory):
                victim_ticket, victim = self.active.popitem()
                self.preemptions += 1
                self.hold_admissions = True
                victim.evicted = True
                victim.retained = math.floor(victim.decoded)
                victim.memory = self._reserve(victim, victim.retained)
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
            return math.inf
        if self.serial_prefill_stall:
            for v in self.active.values():
                if v.prefill_left > 0.0:
                    return v.prefill_left
        rate = self.rates[len(self.active)]
        return min(
            v.prefill_left if v.prefill_left > 0.0 else (v.target - v.decoded) / rate
            for v in self.active.values()
        )

    def advance(self, dt: float, now_after: float) -> None:
        self.pressure.add(dt, *self.state(), self.kv_blocked)
        if not self.active:
            return
        if self.serial_prefill_stall:
            prefilling = next((v for v in self.active.values() if v.prefill_left > 0.0), None)
            if prefilling is not None:
                self.prefill_seconds += dt
                if prefilling.evicted:
                    self.recompute_prefill_seconds += dt
                prefilling.prefill_left = max(0.0, prefilling.prefill_left - dt)
                if prefilling.prefill_left == 0.0 and not prefilling.prefill_completed_recorded:
                    prefilling.prefill_completed_recorded = True
                    if prefilling.request.first_prefill_done is None:
                        prefilling.request.first_prefill_done = now_after
                    if prefilling.request.first_decode_started is None:
                        prefilling.request.first_decode_started = now_after
                return

        rate = self.rates[len(self.active)]
        for visit in self.active.values():
            if visit.prefill_left > 0.0:
                self.prefill_seconds += dt
                if visit.evicted:
                    self.recompute_prefill_seconds += dt
                visit.prefill_left = max(0.0, visit.prefill_left - dt)
                if visit.prefill_left == 0.0 and not visit.prefill_completed_recorded:
                    visit.prefill_completed_recorded = True
                    if visit.request.first_prefill_done is None:
                        visit.request.first_prefill_done = now_after
                    if visit.request.first_decode_started is None:
                        visit.request.first_decode_started = now_after
            else:
                if not visit.prefill_completed_recorded:
                    visit.prefill_completed_recorded = True
                    if visit.request.first_prefill_done is None:
                        visit.request.first_prefill_done = now_after - dt
                    if visit.request.first_decode_started is None:
                        visit.request.first_decode_started = now_after - dt
                before = visit.decoded
                left = visit.target - visit.decoded
                visit.decoded = float(visit.target) if dt >= left / rate else min(float(visit.target), visit.decoded + dt * rate)
                self.decoded_tokens_total += max(0.0, visit.decoded - before)


def _int_tokens(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _lookup_outcome(row: Mapping[str, Any], tier_idx: int, cap: int) -> Mapping[str, Any]:
    key = str(cap)
    branch = row["gate"] if tier_idx == GATE else row["specialist"]
    if not isinstance(branch, Mapping):
        raise ValueError(f"row {row.get('id')!r} missing {TIERS[tier_idx]} mapping")
    if "prompt_tokens" in branch:
        # Legacy single-arm dict (e.g. gate at cap 0).
        if tier_idx == GATE and cap == int(branch.get("cap", 0)):
            return branch
        raise ValueError(f"row {row.get('id')!r} has single {TIERS[tier_idx]} outcome, not cap {cap}")
    if key not in branch:
        raise ValueError(f"row {row.get('id')!r} has no {TIERS[tier_idx]} outcome at cap {cap}")
    return branch[key]


def _prompt_pair(row: Mapping[str, Any]) -> tuple[int, int] | None:
    if isinstance(row.get("prompt_tokens"), (tuple, list)) and len(row["prompt_tokens"]) == 2:
        return int(row["prompt_tokens"][0]), int(row["prompt_tokens"][1])
    try:
        g_branch = row["gate"]
        s_branch = row["specialist"]
        g_obs = g_branch if "prompt_tokens" in g_branch else next(iter(g_branch.values()))
        s_obs = s_branch if "prompt_tokens" in s_branch else next(iter(s_branch.values()))
        return int(g_obs["prompt_tokens"]), int(s_obs["prompt_tokens"])
    except (KeyError, StopIteration, TypeError, ValueError):
        return None


def _aggregate_tier_report(pools: Sequence[_ReplicaPool], elapsed: float) -> dict:
    n_rep = len(pools)
    rep_reports = [p.pressure.report(elapsed) for p in pools]
    cap_tot = n_rep * pools[0].tier.capacity_mib
    kv_sec_tot = math.fsum(p.pressure.kv_fraction_seconds * p.tier.capacity_mib for p in pools)
    scale = elapsed if elapsed > 0 else 1.0
    return {
        "replicas": n_rep,
        "capacity_mib_per_replica": pools[0].tier.capacity_mib,
        "capacity_mib_total": cap_tot,
        "max_num_seqs_per_replica": pools[0].tier.max_num_seqs,
        "max_num_seqs_total": n_rep * pools[0].tier.max_num_seqs,
        "mean_running": math.fsum(r["mean_running"] for r in rep_reports),
        "mean_waiting": math.fsum(r["mean_waiting"] for r in rep_reports),
        "mean_kv_fraction": kv_sec_tot / (cap_tot * scale),
        "max_running": max(r["max_running"] for r in rep_reports),
        "max_waiting": max(r["max_waiting"] for r in rep_reports),
        "max_kv_fraction": max(r["max_kv_fraction"] for r in rep_reports),
        "queued_fraction": fmean(r["queued_fraction"] for r in rep_reports),
        "kv_ge_90_fraction": fmean(r["kv_ge_90_fraction"] for r in rep_reports),
        "kv_mib_seconds": kv_sec_tot,
        "cold_prefills": sum(p.cold_prefills for p in pools),
        "prefill_seconds": math.fsum(p.prefill_seconds for p in pools),
        "preemptions": sum(p.preemptions for p in pools),
        "resumptions": sum(p.resumptions for p in pools),
        "recomputed_tokens": sum(p.recomputed_tokens for p in pools),
        "recompute_prefill_seconds": math.fsum(p.recompute_prefill_seconds for p in pools),
        "decoded_tokens_total": math.fsum(p.decoded_tokens_total for p in pools),
    }


def simulate_cluster(
    events: Sequence[tuple[float, Mapping[str, Any]]],
    tiers: tuple[TierPhysics, TierPhysics],
    policy: RoutingPolicy,
    *,
    replicas: int = 1,
    delay_cost: float = 0.0,
    fallback_value: float = 0.0,
    serial_prefill_stall: bool = True,
    speed_scales: tuple[float, float] = (1.0, 1.0),
    record_occupancy: bool = False,
) -> tuple[list[SimulatedRequest], dict]:
    """Run multi-replica paged continuous-batching simulation over an arrival trace."""
    if replicas < 1 or type(replicas) is not int:
        raise ValueError(f"replicas must be a positive integer, got {replicas!r}")
    if delay_cost < 0 or not math.isfinite(delay_cost):
        raise ValueError("delay_cost must be nonnegative and finite")
    if not math.isfinite(fallback_value):
        raise ValueError("fallback_value must be finite")
    for at, _ in events:
        if type(at) not in (int, float) or not math.isfinite(float(at)) or float(at) < 0:
            raise ValueError(f"arrival times must be finite and nonnegative, got {at!r}")

    indexed_timeline = sorted(enumerate(events), key=lambda item: (float(item[1][0]), item[0]))
    gate_pools = [
        _ReplicaPool(tiers[GATE], m, serial_prefill_stall=serial_prefill_stall, speed_scale=speed_scales[GATE])
        for m in range(replicas)
    ]
    spec_pools = [
        _ReplicaPool(
            tiers[SPECIALIST],
            m,
            serial_prefill_stall=serial_prefill_stall,
            speed_scale=speed_scales[SPECIALIST],
        )
        for m in range(replicas)
    ]
    all_pools = (gate_pools, spec_pools)

    results: dict[int, SimulatedRequest] = {}
    now = 0.0
    cursor = 0
    both_queued = both_full = both_pressured = 0.0
    occ_traces: tuple[list[tuple[float, int, float]], list[tuple[float, int, float]]] = (
        [(0.0, 0, 0.0)],
        [(0.0, 0, 0.0)],
    )

    def record_step() -> None:
        if not record_occupancy:
            return
        for j, pools in enumerate(all_pools):
            run_tot = sum(len(p.active) for p in pools)
            used_tot = math.fsum(p.used for p in pools)
            trace = occ_traces[j]
            if trace[-1][0] == now:
                trace[-1] = (now, run_tot, used_tot)
            else:
                trace.append((now, run_tot, used_tot))

    def dispatch_to_tier(tier_idx: int, req: _ActiveRequest, cap: int) -> None:
        outcome = _lookup_outcome(req.row, tier_idx, cap)
        prompt = _int_tokens(outcome["prompt_tokens"], "prompt_tokens")
        pools = all_pools[tier_idx]
        # Intra-tier load balancing across homogeneous replicas: prefer immediate admission, then least queued/used.
        best_pool = min(
            pools,
            key=lambda p: (
                0 if p.can_admit_immediately(prompt) else 1,
                len(p.waiting),
                len(p.active),
                p.used,
                p.replica_id,
            ),
        )
        best_pool.submit(req, outcome)

    include_open = bool(getattr(policy, "needs_open_visits", False))
    gate_cap_tot = replicas * tiers[GATE].capacity_mib
    spec_cap_tot = replicas * tiers[SPECIALIST].capacity_mib
    cap_tots = (gate_cap_tot, spec_cap_tot)

    def cluster_snapshot(at_time: float) -> ClusterSnapshot:
        states = []
        tok_totals = []
        open_v: list[tuple[OpenVisit, ...]] = [(), ()]
        for j in (GATE, SPECIALIST):
            pools = all_pools[j]
            run_tot = sum(len(p.active) for p in pools)
            wait_tot = sum(len(p.waiting) for p in pools)
            kv_frac = min(1.0, math.fsum(p.used for p in pools) / cap_tots[j])
            states.append((run_tot, wait_tot, kv_frac))
            tok_totals.append(math.fsum(p.decoded_tokens_total for p in pools))
            if include_open:
                open_v[j] = tuple(v for p in pools for v in p.open_visits())
        return ClusterSnapshot(
            time=at_time,
            tier_states=(states[0], states[1]),
            decoded_tokens_total=(tok_totals[0], tok_totals[1]),
            open_visits=(open_v[0], open_v[1]),
        )

    def finish_request(req: _ActiveRequest, outcome: Mapping[str, Any], *, referred: bool) -> None:
        qual = float(bool(outcome["correct"]))
        delay = now - req.arrival
        ttft = (req.first_prefill_done - req.arrival) if req.first_prefill_done is not None else delay
        decode_span = (
            max(0.0, now - req.first_decode_started) if req.first_decode_started is not None else 0.0
        )
        tpot = decode_span / req.total_decoded_tokens if req.total_decoded_tokens > 0 else 0.0
        results[req.index] = SimulatedRequest(
            index=req.index,
            id=str(req.row["id"]),
            cls=req.cls,
            arrival=req.arrival,
            completed=now,
            delay=delay,
            ttft=ttft,
            decision=req.decision,
            referred=referred,
            declined=False,
            quality=qual,
            net_value=(qual - fallback_value) - delay_cost * delay,
            tpot=tpot,
            decoded_tokens=req.total_decoded_tokens,
            decision_microseconds=req.decision_us,
        )

    def settle() -> None:
        while True:
            gate_done = [v for p in gate_pools for v in p.completions(now)]
            spec_done = [v for p in spec_pools for v in p.completions(now)]
            for visit in gate_done:
                req, outcome = visit.request, visit.outcome
                if req.decision.kind == "cascade" and is_unresolved(outcome, req.decision.referral_threshold):
                    assert req.decision.specialist_cap is not None
                    dispatch_to_tier(SPECIALIST, req, req.decision.specialist_cap)
                else:
                    finish_request(req, outcome, referred=False)
            for visit in spec_done:
                req, outcome = visit.request, visit.outcome
                finish_request(req, outcome, referred=req.decision.kind == "cascade")

            for pools in all_pools:
                for p in pools:
                    p.grow()
            admitted_any = False
            for pools in all_pools:
                for p in pools:
                    if p.admit():
                        admitted_any = True
            if not admitted_any:
                record_step()
                return

    def has_work() -> bool:
        return any(p.active or p.waiting for pools in all_pools for p in pools)

    while cursor < len(indexed_timeline) or has_work():
        at = float(indexed_timeline[cursor][1][0]) if cursor < len(indexed_timeline) else math.inf
        until_arrival = at - now
        next_internal = min(p.next_step() for pools in all_pools for p in pools)
        dt = min(until_arrival, next_internal)
        external = dt == until_arrival
        if not math.isfinite(dt) or dt < 0 or (dt == 0 and not external):
            raise RuntimeError("simulation clock stalled with unfinished visits")
        if dt > 0:
            g_wait = sum(len(p.waiting) for p in gate_pools)
            e_wait = sum(len(p.waiting) for p in spec_pools)
            g_full = (math.fsum(p.used for p in gate_pools) / gate_cap_tot) >= NEAR_FULL
            e_full = (math.fsum(p.used for p in spec_pools) / spec_cap_tot) >= NEAR_FULL
            both_queued += dt * (g_wait > 0 and e_wait > 0)
            both_full += dt * (g_full and e_full)
            both_pressured += dt * ((g_wait > 0 or g_full) and (e_wait > 0 or e_full))
            target_now = at if external else now + dt
            for pools in all_pools:
                for p in pools:
                    p.advance(dt, target_now)
        now = at if external else now + dt
        settle()
        if external:
            orig_idx, (_, row) = indexed_timeline[cursor]
            q_obj = Question(
                id=str(row["id"]),
                domain=str(row["domain"]),
                question=str(row.get("question", row["id"])),
                prompt_tokens=_prompt_pair(row),
            )
            snap = cluster_snapshot(now)
            t0 = perf_counter()
            decision = policy.decide(q_obj, snap)
            decision_us = (perf_counter() - t0) * 1e6
            req_cls = str(row.get("cls", row["domain"]))

            if decision.kind == "decline":
                results[orig_idx] = SimulatedRequest(
                    index=orig_idx,
                    id=str(row["id"]),
                    cls=req_cls,
                    arrival=now,
                    completed=now,
                    delay=0.0,
                    ttft=0.0,
                    decision=decision,
                    referred=False,
                    declined=True,
                    quality=fallback_value,
                    net_value=0.0,
                    tpot=0.0,
                    decoded_tokens=0,
                    decision_microseconds=decision_us,
                )
            else:
                active_req = _ActiveRequest(orig_idx, now, row, req_cls, decision, decision_us)
                if decision.kind == "direct" and decision.specialist_cap is not None:
                    dispatch_to_tier(SPECIALIST, active_req, decision.specialist_cap)
                else:
                    assert decision.gate_cap is not None
                    dispatch_to_tier(GATE, active_req, decision.gate_cap)
                settle()
            cursor += 1

    ordered_results = [results[i] for i in range(len(events))]
    gate_report = _aggregate_tier_report(gate_pools, now)
    spec_report = _aggregate_tier_report(spec_pools, now)
    if record_occupancy:
        gate_report["occupancy_timeline"] = occ_traces[GATE]
        spec_report["occupancy_timeline"] = occ_traces[SPECIALIST]
    telemetry = {
        "elapsed_seconds": now,
        "replicas": replicas,
        "tiers": {
            "gate": gate_report,
            "specialist": spec_report,
        },
        "simultaneous": {
            key: {"seconds": val, "fraction": val / (now if now > 0 else 1.0)}
            for key, val in (
                ("both_queued", both_queued),
                ("both_kv_ge_90", both_full),
                ("both_pressured", both_pressured),
            )
        },
    }
    return ordered_results, telemetry


# --- Arrival Process Generators & Statistical Summaries ---


def poisson_events(
    rows: Sequence[Mapping[str, Any]],
    rate: float,
    count: int,
    seed: int,
) -> list[tuple[float, Mapping[str, Any]]]:
    """Stationary Poisson arrival stream with separate CRN streams for interarrival gaps and questions."""
    if type(rate) not in (int, float) or not math.isfinite(float(rate)) or float(rate) <= 0:
        raise ValueError(f"arrival rate must be positive and finite, got {rate!r}")
    if not rows or count < 1:
        raise ValueError("poisson_events requires nonempty rows and positive count")
    arrivals = random.Random(f"arrivals:{seed}")
    marks = random.Random(f"questions:{seed}")
    now = 0.0
    events: list[tuple[float, Mapping[str, Any]]] = []
    for _ in range(count):
        now += arrivals.expovariate(float(rate))
        events.append((now, marks.choice(rows)))
    return events


def nonstationary_events(
    rows: Sequence[Mapping[str, Any]],
    schedule: Sequence[tuple[float, float]],
    seed: int,
) -> list[tuple[float, Mapping[str, Any]]]:
    """Piecewise-constant non-stationary / bursty Poisson arrival stream.

    `schedule` is a sequence of `(duration_seconds, rate_per_second)` stages. Uses
    exact memoryless jump-across-stage thinning/rescaling so rate jumps take effect
    instantaneously at every stage boundary.
    """
    if not rows or not schedule:
        raise ValueError("nonstationary_events requires nonempty rows and schedule")
    for dur, r in schedule:
        if not math.isfinite(dur) or dur <= 0 or not math.isfinite(r) or r < 0:
            raise ValueError(f"invalid schedule stage (duration={dur!r}, rate={r!r})")

    arrivals = random.Random(f"nonstationary-arrivals:{seed}")
    marks = random.Random(f"nonstationary-questions:{seed}")
    events: list[tuple[float, Mapping[str, Any]]] = []
    stage_start = 0.0
    for duration, rate in schedule:
        stage_end = stage_start + float(duration)
        if rate > 0:
            t = stage_start
            while True:
                t += arrivals.expovariate(float(rate))
                if t >= stage_end:
                    break
                events.append((t, marks.choice(rows)))
        stage_start = stage_end
    return events


def _quantile(sorted_vals: Sequence[float], prob: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * prob
    lo, hi = math.floor(idx), math.ceil(idx)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def _cvar(sorted_vals: Sequence[float], alpha: float = 0.95) -> float:
    """Empirical Conditional Value-at-Risk (mean of the upper (1 - alpha) tail)."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    cutoff = alpha * n
    k = int(math.floor(cutoff))
    tail_mass = n - cutoff
    if tail_mass <= 0:
        return float(sorted_vals[-1])
    frac = (k + 1 - cutoff) * sorted_vals[min(k, n - 1)]
    rest = math.fsum(sorted_vals[k + 1 :])
    return (frac + rest) / tail_mass


def batch_means_ci(values: Sequence[float], blocks: int = 20) -> dict:
    """95% Student-t batch-means confidence interval over contiguous arrival blocks."""
    n = len(values)
    if n == 0:
        raise ValueError("batch_means_ci requires nonempty values")
    m = min(blocks, n)
    if m < 2:
        val = float(values[0])
        return {"mean": val, "se": 0.0, "low": val, "high": val, "blocks": 1, "n": n}
    block_means: list[float] = []
    for b in range(m):
        lo = (b * n) // m
        hi = ((b + 1) * n) // m
        block_means.append(fmean(values[lo:hi]))
    est = fmean(block_means)
    se = stdev(block_means) / math.sqrt(m)
    crit = float(student_t.ppf(0.975, df=m - 1))
    half = crit * se
    return {"mean": est, "se": se, "low": est - half, "high": est + half, "blocks": m, "n": n}


def summarize_simulation(
    results: Sequence[SimulatedRequest],
    telemetry: Mapping[str, Any],
    *,
    sla_seconds: float = 10.0,
    blocks: int = 20,
    warmup_fraction: float = 0.0,
    fluid_bound_per_replica: float | None = None,
) -> dict:
    """Compute comprehensive OR welfare, tail latency, TTFT/TPOT, and goodput summaries."""
    if not results:
        raise ValueError("summarize_simulation requires nonempty results")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")

    start_idx = int(len(results) * warmup_fraction)
    window_reqs = results[start_idx:]
    n = len(window_reqs)
    t_start = results[start_idx - 1].arrival if start_idx > 0 else 0.0
    t_last_arr = window_reqs[-1].arrival
    elapsed_drain = max(r.completed for r in window_reqs) - t_start
    arrival_span = max(t_last_arr - t_start, 1e-6) * (n / max(1, n - 1))

    served = [r for r in window_reqs if not r.declined]
    delays_all = sorted(r.delay for r in window_reqs)
    delays_served = sorted(r.delay for r in served)
    ttfts_served = sorted(r.ttft for r in served if r.ttft is not None)
    tpots_served = sorted(r.tpot for r in served if r.decoded_tokens > 0 and r.tpot is not None)
    decision_us = sorted(r.decision_microseconds for r in window_reqs)

    total_net = math.fsum(r.net_value for r in window_reqs)
    welfare_rate_arrival = total_net / arrival_span
    welfare_rate_drain = total_net / (elapsed_drain if elapsed_drain > 0 else 1.0)
    replicas = int(telemetry.get("replicas", 1))

    on_time_correct = sum((not r.declined) and (r.quality >= 1.0 - 1e-9) and (r.delay <= sla_seconds) for r in window_reqs)
    preemptions = sum(int(telemetry["tiers"][t]["preemptions"]) for t in TIERS if "tiers" in telemetry and t in telemetry["tiers"])

    out: dict[str, Any] = {
        "n": n,
        "served_n": len(served),
        "declined_n": n - len(served),
        "decline_share": (n - len(served)) / n,
        "referral_share": sum(r.referred for r in window_reqs) / n,
        "cascade_assigned_share": sum(r.decision.kind == "cascade" for r in window_reqs) / n,
        "direct_gate_share": sum(r.decision.kind == "direct" and r.decision.gate_cap is not None for r in window_reqs) / n,
        "direct_specialist_share": sum(
            r.decision.kind == "direct" and r.decision.specialist_cap is not None for r in window_reqs
        )
        / n,
        "replicas": replicas,
        "elapsed_seconds": elapsed_drain,
        "arrival_window_seconds": arrival_span,
        "mean_quality": fmean(r.quality for r in window_reqs),
        "served_accuracy": fmean(r.quality for r in served) if served else None,
        "mean_net_value": fmean(r.net_value for r in window_reqs),
        "net_value_ci95": batch_means_ci([r.net_value for r in window_reqs], blocks=blocks),
        "quality_ci95": batch_means_ci([r.quality for r in window_reqs], blocks=blocks),
        "cluster_welfare_per_second": welfare_rate_arrival,
        "per_replica_welfare_per_second": welfare_rate_arrival / replicas,
        "cluster_welfare_per_drain_second": welfare_rate_drain,
        "mean_delay_seconds": fmean(delays_all),
        "p95_delay_seconds": _quantile(delays_all, 0.95),
        "p99_delay_seconds": _quantile(delays_all, 0.99),
        "cvar95_delay_seconds": _cvar(delays_all, 0.95),
        "served_mean_delay_seconds": fmean(delays_served) if delays_served else 0.0,
        "served_p95_delay_seconds": _quantile(delays_served, 0.95),
        "served_p99_delay_seconds": _quantile(delays_served, 0.99),
        "served_cvar95_delay_seconds": _cvar(delays_served, 0.95),
        "mean_ttft_seconds": fmean(ttfts_served) if ttfts_served else None,
        "p95_ttft_seconds": _quantile(ttfts_served, 0.95) if ttfts_served else None,
        "mean_tpot_seconds": fmean(tpots_served) if tpots_served else None,
        "p95_tpot_seconds": _quantile(tpots_served, 0.95) if tpots_served else None,
        "mean_decision_microseconds": fmean(decision_us),
        "p99_decision_microseconds": _quantile(decision_us, 0.99),
        "sla_seconds": sla_seconds,
        "on_time_correct": on_time_correct,
        "slo_goodput": on_time_correct / (elapsed_drain if elapsed_drain > 0 else 1.0),
        "preemptions_total": preemptions,
    }
    if fluid_bound_per_replica is not None:
        cluster_bound = replicas * fluid_bound_per_replica
        gap = cluster_bound - welfare_rate_arrival
        out["fluid_cluster_bound"] = cluster_bound
        out["optimality_gap"] = gap
        out["scaled_gap_over_sqrt_n"] = gap / math.sqrt(replicas)
    return out
