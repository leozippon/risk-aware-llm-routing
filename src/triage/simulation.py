"""Stage 0 replay of one FCFS server per tier.

Rows are joint potential outcomes: every visit draws its result and cold service
elapsed time from the same question row. The event clock knows the active job's
completion time; policy state does not. There are no partial generation traces
in these rows, so estimated wait uses predicted service minus elapsed service
(floored at zero), and KV load is the active job's reservation, not observed
cache occupancy. Waiting jobs use no GPU KV. This model does not extrapolate to
continuous batching, allocator overhead, or service under co-located requests.
"""

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import random
from typing import Any, Protocol

from .control import CAPS, GATE_CAP
from .inference import FINAL_TOKENS, protocol_manifest

SPECIALIST_DELIMITER_TOKENS = protocol_manifest()["specialist_reasoning_end_overhead"]

Row = Mapping[str, Any]


class ReplayModel(Protocol):
    @property
    def gamma(self) -> tuple[float, float]: ...

    @property
    def capacity(self) -> tuple[float, float]: ...

    def choose(
        self, policy: str, question: str, waits: tuple[float, float],
        counts: tuple[int, int], loads: tuple[float, float],
    ) -> tuple[str, int]: ...

    def expected_seconds(self, tier: int, question: str, cap: int) -> float: ...


class KVCapacityError(ValueError):
    """A selected visit cannot fit even with an empty tier."""


@dataclass(frozen=True)
class RequestResult:
    id: str | int
    arrival_time: float
    completion_time: float
    mode: str
    cap: int
    correct: bool
    referred: bool

    @property
    def latency(self) -> float:
        return self.completion_time - self.arrival_time


@dataclass(frozen=True)
class _Request:
    index: int
    arrival: float
    row: Row
    mode: str
    cap: int


@dataclass(frozen=True)
class _Visit:
    request: _Request
    outcome: Mapping[str, Any]
    predicted: float
    reserved: float
    output_limit: int


@dataclass(frozen=True)
class _Active:
    visit: _Visit
    started: float
    finishes: float


@dataclass
class _Tier:
    waiting: deque[_Visit] = field(default_factory=deque)
    queued_work: float = 0.0
    active: _Active | None = None

    def wait(self, now: float) -> float:
        residual = 0.0 if self.active is None else max(
            0.0, self.active.visit.predicted - (now - self.active.started)
        )
        return self.queued_work + residual

    def start(self, now: float) -> None:
        if self.active is None and self.waiting:
            visit = self.waiting.popleft()
            self.queued_work = max(0.0, self.queued_work - visit.predicted) if self.waiting else 0.0
            seconds = _number(visit.outcome["seconds"], "service seconds", positive=True)
            self.active = _Active(visit, now, now + seconds)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or (
        value <= 0 if positive else value < 0
    ):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _tokens(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _flag(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def replay(events: Iterable[tuple[float, Row]], model: ReplayModel, policy: str) -> list[RequestResult]:
    """Run to completion and return one result per event, in input order.

    Completions precede arrivals at a tie; simultaneous arrivals keep input
    order. A referral joins the back of the specialist queue at gate completion
    and has the specialist's full cold timing from the joint outcome row.
    ``prompt_tokens`` must describe the known cold prompt at each tier. The
    specialist reservation includes the collection protocol's answer and delimiter budget.
    Counts include the active request, and loads are fractions of tier capacity.
    ``cap`` is the selected specialist depth for both R and S, even if an R
    request resolves locally; G has cap 128. Impossible admissions raise an
    error, without using realized length to waive the reservation.
    """
    capacity = tuple(_number(value, "KV capacity (MiB)", positive=True) for value in model.capacity)
    gamma = tuple(_number(value, "KV MiB/token", positive=True) for value in model.gamma)
    timeline = sorted(
        (_number(at, "arrival time"), index, row) for index, (at, row) in enumerate(events)
    )
    tiers = (_Tier(), _Tier())
    results: dict[int, RequestResult] = {}

    def submit(request: _Request, tier: int, now: float) -> None:
        if tier == 0:
            cap = output_limit = GATE_CAP
            outcome = request.row["gate"]
        else:
            cap = request.cap
            output_limit = cap + FINAL_TOKENS + SPECIALIST_DELIMITER_TOKENS
            outcome = request.row["specialist"][str(cap)]
        if outcome.get("timing_mode", request.row.get("timing_mode", "isolated")) != "isolated":
            raise ValueError("replay requires isolated cold service times")
        prompt = _tokens(outcome["prompt_tokens"], "cold prompt length")
        reserved = (prompt + output_limit) * gamma[tier]
        if reserved > capacity[tier]:
            raise KVCapacityError(
                f"request {request.row['id']!r}: tier {tier} needs {reserved:.6g} MiB for "
                f"{prompt} prompt + {output_limit} output tokens; capacity is {capacity[tier]:.6g} MiB"
            )
        predicted = _number(
            model.expected_seconds(tier, request.row["question"], cap),
            "predicted service seconds", positive=True,
        )
        server = tiers[tier]
        server.waiting.append(_Visit(request, outcome, predicted, reserved, output_limit))
        server.queued_work += predicted
        server.start(now)

    def advance(until: float) -> None:
        while True:
            completions = [
                (server.active.finishes, tier, server.active)
                for tier, server in enumerate(tiers) if server.active is not None
            ]
            if not completions:
                return
            now, tier, active = min(completions)
            if now > until:
                return
            visit = active.visit
            request = visit.request
            if _tokens(visit.outcome["tokens"], "output length") > visit.output_limit:
                raise ValueError(
                    f"request {request.row['id']!r}: tier {tier} output exceeds its "
                    f"{visit.output_limit}-token reservation"
                )
            server = tiers[tier]
            server.active = None
            server.start(now)
            if tier == 0 and request.mode == "R" and _flag(visit.outcome["unresolved"], "gate unresolved"):
                submit(request, 1, now)
            else:
                results[request.index] = RequestResult(
                    request.row["id"], request.arrival, now, request.mode, request.cap,
                    _flag(visit.outcome["correct"], "correct"), tier == 1 and request.mode == "R",
                )

    for at, index, row in timeline:
        advance(at)
        gate, specialist = tiers
        waits = (gate.wait(at), specialist.wait(at))
        counts = (
            len(gate.waiting) + int(gate.active is not None),
            len(specialist.waiting) + int(specialist.active is not None),
        )
        loads = (
            0.0 if gate.active is None else gate.active.visit.reserved / capacity[0],
            0.0 if specialist.active is None else specialist.active.visit.reserved / capacity[1],
        )
        mode, cap = model.choose(policy, row["question"], waits, counts, loads)
        if not (
            type(cap) is int and ((mode == "G" and cap == GATE_CAP) or (mode in ("R", "S") and cap in CAPS))
        ):
            raise ValueError(f"invalid decision: {(mode, cap)!r}")
        submit(_Request(index, at, row, mode, cap), int(mode == "S"), at)
    advance(math.inf)
    return [results[index] for index in range(len(timeline))]


def poisson_events(rows: Sequence[Row], rate: float, count: int, seed: int) -> list[tuple[float, Row]]:
    """Draw independent Poisson times and whole questions with replacement.

    Distinct streams for marks and times keep the sampled question sequence
    fixed when the same seed is used at another arrival rate.
    """
    rate = _number(rate, "arrival rate", positive=True)
    if not rows or count < 1:
        raise ValueError("Poisson replay needs rows and a positive request count")
    arrivals = random.Random(f"arrivals:{seed}")
    marks = random.Random(f"questions:{seed}")
    now = 0.0
    events = []
    for _ in range(count):
        now += arrivals.expovariate(rate)
        events.append((now, marks.choice(rows)))
    return events
