"""Unified live hardware validation harnesses for V1 (capacity & T5 variance), V2 (plateau invariance), and V3 (two-tier policy benchmark)."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import fmean
from time import monotonic, perf_counter
from typing import Any, NamedTuple, Protocol

from .analysis import is_unresolved
from .benchmark import Question, grade_answer
from .physics import GATE, MIB, SPECIALIST, TIERS, TierPhysics, VisitMoments, summarize_scheduler_events
from .policy import ClusterSnapshot, Decision, RoutingPolicy, StaticRandomizedPolicy
from .serving import MetricsSample, healthy, scrape_metrics
from .simulation import NEAR_FULL, SimulatedRequest, batch_means_ci, simulate_cluster, summarize_simulation

CAPACITY_TOLERANCE = 0.15
V1_MEAN_TOLERANCE = 0.10
V1_VARIANCE_TOLERANCE = 0.30


class LiveClient(Protocol):
    def generate(self, question: str, domain: str, cap: int = 0) -> dict: ...


@dataclass(frozen=True)
class TimedMetrics:
    started: float
    ended: float
    tiers: tuple[MetricsSample, MetricsSample]

    @property
    def state(self) -> tuple[tuple[int, int, float], tuple[int, int, float]]:
        return self.tiers[0].state, self.tiers[1].state

    @property
    def decoded_tokens(self) -> tuple[float | None, float | None]:
        return self.tiers[0].generation_tokens_total, self.tiers[1].generation_tokens_total

    def record(self, origin: float) -> dict:
        return {
            "t": max(0.0, self.ended - origin),
            "scrape_started": max(0.0, self.started - origin),
            "scrape_seconds": self.ended - self.started,
            "state": self.state,
            "preemptions": [m.preemptions for m in self.tiers],
            "generation_tokens_total": list(self.decoded_tokens),
        }


@contextmanager
def _worker_pool(workers: int, name: str):
    pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix=name)
    try:
        yield pool
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


async def _sleep_until(target: float) -> None:
    while (left := target - monotonic()) > 0:
        await asyncio.sleep(left)


def _visit_call(client: LiveClient, question: Question, cap: int) -> tuple[float, float, dict]:
    began = monotonic()
    output = client.generate(question.question, question.domain, cap)
    return began, monotonic(), output


def summarize_live_pressure(samples: Sequence[Mapping[str, Any]], elapsed: float, *, drained: bool = True) -> dict:
    """Compute time-weighted gauge averages and counter deltas over [0, elapsed]."""
    if not samples or samples[0]["t"] != 0 or elapsed <= 0:
        raise ValueError("summarize_live_pressure requires baseline at t=0 and positive elapsed duration")
    widths = [max(0.0, min(right["t"], elapsed) - left["t"]) for left, right in zip(samples, samples[1:])]
    covered = math.fsum(widths)

    def frac(val: float) -> float | None:
        return val / covered if covered > 0 else None

    involved = [s for s in samples if s["scrape_started"] <= elapsed]
    tiers_out: dict[str, Any] = {}
    for i, tier in enumerate(TIERS):
        history = [row["state"][i] for row in involved]
        counts = [row["preemptions"][i] for row in samples]
        if any(a > b for a, b in zip(counts, counts[1:])):
            raise ValueError(f"{tier} preemption counter decreased during policy window")
        tiers_out[tier] = {
            "max_running": max(s[0] for s in history),
            "max_waiting": max(s[1] for s in history),
            "max_kv_fraction": max(s[2] for s in history),
            "preemptions": counts[-1] - counts[0],
            "mean_running": frac(math.fsum(dt * s[0] for dt, s in zip(widths, history))),
            "mean_waiting": frac(math.fsum(dt * s[1] for dt, s in zip(widths, history))),
            "mean_kv_fraction": frac(math.fsum(dt * s[2] for dt, s in zip(widths, history))),
        }
        for key, pred in (
            ("queued", lambda s: s[1] > 0),
            ("kv_ge_90", lambda s: s[2] >= NEAR_FULL),
            ("queued_and_kv_ge_90", lambda s: s[1] > 0 and s[2] >= NEAR_FULL),
        ):
            sec = math.fsum(dt for dt, st in zip(widths, history) if pred(st))
            tiers_out[tier][f"{key}_seconds"] = sec
            tiers_out[tier][f"{key}_fraction"] = frac(sec)

    joint: dict[str, Any] = {}
    for key, check in (
        ("both_running", lambda s: s[0] > 0),
        ("both_queued", lambda s: s[1] > 0),
        ("both_kv_ge_90", lambda s: s[2] >= NEAR_FULL),
        ("both_pressured", lambda s: s[1] > 0 or s[2] >= NEAR_FULL),
    ):
        sec = math.fsum(dt for dt, row in zip(widths, samples) if all(check(st) for st in row["state"]))
        joint[key] = {"seconds": sec, "fraction": frac(sec)}

    return {
        "elapsed_seconds": elapsed,
        "covered_seconds": covered,
        "tiers": tiers_out,
        "simultaneous": joint,
        "samples": len(samples),
        "max_sample_gap_seconds": max(widths, default=0.0),
        "max_scrape_seconds": max(s["scrape_seconds"] for s in samples),
        "drained": drained,
    }


async def run_open_loop_policy(
    events: Sequence[tuple[float, Question]],
    policy: RoutingPolicy,
    clients: tuple[LiveClient, LiveClient],
    ports: tuple[int, int],
    *,
    timeout: float,
    interval: float = 0.1,
    drain_timeout: float = 30.0,
    max_concurrent_workers: int = 128,
    check_servers: Callable[[], None] | None = None,
    scheduler_events: tuple[Path | None, Path | None] | None = None,
    scrape_fn: Callable[[int], MetricsSample] = scrape_metrics,
    healthy_fn: Callable[[int], bool] = healthy,
) -> dict:
    """Execute one open-loop live multi-tier routing trace with /metrics feedback and decline support."""
    if not events or any(not math.isfinite(t) or t <= 0 for t in (timeout, interval, drain_timeout)):
        raise ValueError("run_open_loop_policy requires nonempty events and positive finite timeouts")
    offsets = [float(at) for at, _ in events]
    if offsets != sorted(offsets) or any(not math.isfinite(at) or not 0 <= at < timeout for at in offsets):
        raise ValueError("events must be sorted nonnegative arrival offsets strictly before timeout")
    if len(set(ports)) != 2:
        raise ValueError("two distinct server ports are required")

    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    rows: list[dict[str, Any]] = [
        {"index": i, "id": q.id, "domain": q.domain, "arrival": float(at), "status": "not_dispatched", "hops": []}
        for i, (at, q) in enumerate(events)
    ]
    history: list[TimedMetrics] = []
    workers: list[Future] = []
    origin: float | None = None
    elapsed: float | None = None
    termination = "finished"
    error: str | None = None
    drain_error: str | None = None
    drained = False

    n_req_workers = min(max_concurrent_workers, max(1, len(events)))
    with _worker_pool(2, "metrics") as metrics_pool, _worker_pool(n_req_workers, "request") as req_pool:

        async def scrape() -> TimedMetrics:
            if check_servers is not None:
                check_servers()
            began = monotonic()
            g_sample, s_sample = await asyncio.gather(
                *(loop.run_in_executor(metrics_pool, scrape_fn, p) for p in ports)
            )
            ended = monotonic()
            tm = TimedMetrics(began, ended, (g_sample, s_sample))
            if origin is not None:
                policy.observe_telemetry(
                    ClusterSnapshot(
                        time=max(0.0, ended - origin),
                        tier_states=tm.state,
                        decoded_tokens_total=tm.decoded_tokens,
                    )
                )
            return tm

        async def wait_idle(*, final: bool) -> None:
            async with asyncio.timeout(drain_timeout):
                while any(not fut.done() for fut in workers):
                    if check_servers is not None:
                        check_servers()
                    await asyncio.sleep(interval)
                while True:
                    sample = await scrape()
                    if final:
                        history.append(sample)
                    if all(m.running == 0 and m.waiting == 0 and m.kv_fraction == 0 for m in sample.tiers):
                        if not final:
                            history.append(sample)
                        return
                    await asyncio.sleep(interval)

        async def poll() -> None:
            while not stopped.is_set():
                try:
                    await asyncio.wait_for(stopped.wait(), timeout=interval)
                except TimeoutError:
                    history.append(await scrape())

        async def run_arrival(row: dict[str, Any], question: Question, zero: float, cutoff: float) -> None:
            at = row["arrival"]
            planned = zero + at
            await _sleep_until(planned)
            decision_clock = monotonic()
            if decision_clock >= cutoff:
                return
            idx = bisect_right(history, planned, key=lambda s: s.ended) - 1
            assert idx >= 0
            snap_sample = history[idx]
            snap = ClusterSnapshot(
                time=at,
                tier_states=snap_sample.state,
                decoded_tokens_total=snap_sample.decoded_tokens,
            )
            row.update(
                decision_time=decision_clock - zero,
                dispatch_lag_seconds=decision_clock - planned,
                state=snap_sample.state,
                arrival_snapshot_age_seconds=planned - snap_sample.ended,
            )
            try:
                t0 = perf_counter()
                decision = policy.decide(question, snap)
                dec_us = (perf_counter() - t0) * 1e6
                row.update(
                    decision={
                        "kind": decision.kind,
                        "gate_cap": decision.gate_cap,
                        "specialist_cap": decision.specialist_cap,
                        "referral_threshold": decision.referral_threshold,
                    },
                    decision_microseconds=dec_us,
                )
                if decision.kind == "decline":
                    done_now = monotonic() - zero
                    row.update(
                        status="completed",
                        declined=True,
                        referred=False,
                        completed=done_now,
                        delay=0.0,
                        parse_status="declined",
                        answer=None,
                    )
                    return

                tier = SPECIALIST if (decision.kind == "direct" and decision.specialist_cap is not None) else GATE
                while (submitted := monotonic()) < cutoff:
                    cap = decision.specialist_cap if tier == SPECIALIST else decision.gate_cap
                    assert cap is not None
                    row.update(status="in_flight", pending_tier=TIERS[tier])
                    fut = req_pool.submit(_visit_call, clients[tier], question, cap)
                    workers.append(fut)
                    began, done, output = await asyncio.wrap_future(fut)
                    if done > cutoff:
                        return
                    hop = {
                        "tier": TIERS[tier],
                        "cap": cap,
                        "prompt_tokens": output["prompt_tokens"],
                        "completion_tokens": output.get("completion_tokens", output.get("tokens")),
                        "reasoning_tokens": output.get("reasoning_tokens", 0),
                        "answer_tokens": output.get("answer_tokens", 0),
                        "parse_status": output.get("parse_status", "valid" if output.get("format_valid") else "invalid"),
                        "seconds": output["seconds"],
                        "submitted": submitted - zero,
                        "started": began - zero,
                        "completed": done - zero,
                    }
                    if tier == GATE:
                        hop["low_decile_confidence"] = output.get("low_decile_confidence")
                        unresolved = is_unresolved(output, decision.referral_threshold)
                        hop["unresolved"] = unresolved
                    row["hops"].append(hop)
                    row.pop("pending_tier", None)

                    if tier == GATE and decision.kind == "cascade" and hop["unresolved"]:
                        tier = SPECIALIST
                        continue

                    row.update(
                        status="completed",
                        declined=False,
                        referred=(tier == SPECIALIST and decision.kind == "cascade"),
                        completed=done - zero,
                        delay=done - zero - at,
                        parse_status=hop["parse_status"],
                        answer=output.get("answer", output.get("text")),
                    )
                    return
            except Exception as exc:
                if (failed := monotonic()) < cutoff:
                    row.update(
                        status="failed",
                        failed_at=failed - zero,
                        error={"type": type(exc).__name__, "detail": str(exc)},
                    )
                    row.pop("pending_tier", None)

        async def launch_arrivals(zero: float, cutoff: float) -> None:
            try:
                async with asyncio.TaskGroup() as group:
                    for row, (_, question) in zip(rows, events, strict=True):
                        group.create_task(run_arrival(row, question, zero, cutoff))
            finally:
                stopped.set()

        try:
            await wait_idle(final=False)
            origin = monotonic()
            # Re-stamp baseline sample to t=0.
            history[-1] = TimedMetrics(history[-1].started, origin, history[-1].tiers)
            async with asyncio.timeout(timeout):
                async with asyncio.TaskGroup() as group:
                    group.create_task(poll())
                    group.create_task(launch_arrivals(origin, origin + timeout))
            terminals = [r.get("completed", r.get("failed_at")) for r in rows]
            if any(t is None for t in terminals):
                raise TimeoutError("arrivals did not finish inside policy window")
            elapsed = max((float(t) for t in terminals if t is not None), default=0.0)
        except TimeoutError as exc:
            termination = "timeout" if origin is not None else "baseline_unavailable"
            error = str(exc) or "policy deadline expired"
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)
        except asyncio.CancelledError:
            termination, error = "interrupted", "live policy run interrupted"
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)
        except Exception as exc:
            termination, error = "engine_or_metrics_error", str(exc)
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)

        if origin is not None and termination in ("finished", "timeout"):
            try:
                await wait_idle(final=True)
                if not all(await asyncio.gather(*(loop.run_in_executor(metrics_pool, healthy_fn, p) for p in ports))):
                    raise RuntimeError("servers failed health check after drain")
                if check_servers is not None:
                    check_servers()
                drained = True
            except Exception as exc:
                drain_error = str(exc)

    samples = [s.record(origin) for s in history] if origin is not None else []
    pressure = None
    if origin is not None and elapsed is not None and elapsed > 0:
        pressure = summarize_live_pressure(samples, elapsed, drained=drained)
        for i, tier in enumerate(TIERS):
            ev_path = scheduler_events[i] if scheduler_events is not None else None
            pressure["tiers"][tier]["scheduler_events"] = summarize_scheduler_events(
                ev_path, origin, origin + elapsed
            )

    return {
        "policy": policy.name,
        "requests": rows,
        "metrics": samples,
        "pressure": pressure,
        "elapsed_seconds": elapsed,
        "failures": sum(r["status"] == "failed" for r in rows),
        "censored": sum(r["status"] in ("not_dispatched", "in_flight") for r in rows),
        "termination": termination,
        "error": error,
        "drain_error": drain_error,
        "safe_to_continue": drained,
    }


def compare_live_and_simulated(
    measured: Mapping[str, Any],
    simulated_requests: Sequence[SimulatedRequest],
    simulated_telemetry: Mapping[str, Any],
    labels: Mapping[str, Mapping[str, Any]],
    judge_dir: Path | str,
    *,
    delay_cost: float = 0.0,
    fallback_value: float = 0.0,
    sla_seconds: float = 10.0,
    blocks: int = 20,
) -> dict:
    """Grade live completions offline and produce a paired live-vs-simulation fidelity report."""
    live_rows = measured["requests"]
    if len(live_rows) != len(simulated_requests):
        raise ValueError("live and simulated request traces have different lengths")

    grade_cache: dict[tuple[str, str, str | None], dict] = {}
    live_sim_objs: list[SimulatedRequest] = []
    paired_records: list[dict[str, Any]] = []

    for i, (obs, sim) in enumerate(zip(live_rows, simulated_requests, strict=True)):
        if (obs["index"], str(obs["id"])) != (sim.index, sim.id) or not math.isclose(obs["arrival"], sim.arrival, abs_tol=1e-9):
            raise ValueError(f"trace mismatch at index {i}: live={(obs['id'], obs['arrival'])}, sim={(sim.id, sim.arrival)}")

        if obs["status"] == "completed":
            if obs.get("declined"):
                qual = fallback_value
                net = 0.0
                grade_info = {"correct": False, "grade": "declined"}
            else:
                g_key = (str(obs["id"]), str(obs["parse_status"]), obs.get("answer"))
                if g_key not in grade_cache:
                    grade_cache[g_key] = grade_answer(
                        obs["domain"],
                        obs["parse_status"],
                        obs.get("answer"),
                        labels[str(obs["id"])],
                        judge_dir,
                    )
                grade_info = grade_cache[g_key]
                qual = float(bool(grade_info["correct"]))
                net = (qual - fallback_value) - delay_cost * float(obs["delay"])

            dec_dict = obs["decision"]
            dec_obj = Decision(
                kind=dec_dict["kind"],
                gate_cap=dec_dict["gate_cap"],
                specialist_cap=dec_dict["specialist_cap"],
                referral_threshold=dec_dict["referral_threshold"],
            )
            tot_toks = sum(int(h.get("completion_tokens", 0)) for h in obs.get("hops", ()))
            live_req = SimulatedRequest(
                index=i,
                id=str(obs["id"]),
                cls=sim.cls,
                arrival=float(obs["arrival"]),
                completed=float(obs["completed"]),
                delay=float(obs["delay"]),
                # Non-streaming requests expose only the final response time.
                ttft=None,
                tpot=None,
                decision=dec_obj,
                referred=bool(obs.get("referred", False)),
                declined=bool(obs.get("declined", False)),
                quality=qual,
                net_value=net,
                decoded_tokens=tot_toks,
                decision_microseconds=float(obs.get("decision_microseconds", 0.0)),
            )
            live_sim_objs.append(live_req)
            paired_records.append(
                {
                    "index": i,
                    "id": sim.id,
                    "live_delay": live_req.delay,
                    "sim_delay": sim.delay,
                    "delay_delta": live_req.delay - sim.delay,
                    "live_net_value": live_req.net_value,
                    "sim_net_value": sim.net_value,
                    "decision_disagreement": live_req.decision != sim.decision,
                    "referral_disagreement": live_req.referred != sim.referred,
                    "decline_disagreement": live_req.declined != sim.declined,
                    "grade": grade_info,
                }
            )

    live_summary = (
        summarize_simulation(
            live_sim_objs,
            {"replicas": 1, "tiers": (measured.get("pressure") or {}).get("tiers", {})},
            sla_seconds=sla_seconds,
            blocks=blocks,
        )
        if live_sim_objs
        else None
    )
    sim_summary = summarize_simulation(simulated_requests, simulated_telemetry, sla_seconds=sla_seconds, blocks=blocks)
    deltas = [r["delay_delta"] for r in paired_records]
    return {
        "observed": live_summary,
        "simulated": sim_summary,
        "live_pressure": measured.get("pressure"),
        "simulated_pressure": simulated_telemetry,
        "fidelity": {
            "matched_n": len(paired_records),
            "planned_n": len(simulated_requests),
            "mean_delay_delta_seconds": fmean(deltas) if deltas else None,
            "mean_abs_delay_delta_seconds": fmean(abs(d) for d in deltas) if deltas else None,
            "decision_disagreements": sum(r["decision_disagreement"] for r in paired_records),
            "referral_disagreements": sum(r["referral_disagreement"] for r in paired_records),
            "decline_disagreements": sum(r["decline_disagreement"] for r in paired_records),
        },
        "requests": paired_records,
    }


# --- V1: Closed-Loop Capacity & Open-Loop T5 Occupancy Mean/Variance Verification ---


class SchedulerStep(NamedTuple):
    t: float
    running: int
    waiting: int
    used: int
    preemptions: int
    denials: int
    computed: int
    decoding: int


def read_scheduler_steps(lines: Iterable[str]) -> list[SchedulerStep]:
    steps: list[SchedulerStep] = []
    for line in lines:
        if not line.endswith("\n"):
            break
        row = json.loads(line)
        if "seq" not in row:
            continue
        scheduled = [n for _, n, _ in row["seq"]]
        steps.append(
            SchedulerStep(
                float(row["t"]),
                int(row["running"]),
                int(row["waiting"]),
                int(row["used"]),
                int(row["preemptions"]),
                int(row["denials"]),
                sum(scheduled),
                scheduled.count(1),
            )
        )
    return steps


def predict_capacity(visits: Sequence[tuple[int, int]], gamma: float, slots: int, pool_mib: float) -> dict:
    """Closed-loop concurrency prediction n* = min(B, M/f) with relative sampling standard error."""
    if len(visits) < 2:
        raise ValueError("predict_capacity requires at least 2 visit pairs")
    n = len(visits)
    tokens = sum(z for _, z in visits)
    if tokens <= 0:
        raise ValueError("total output tokens must be positive")
    areas = [gamma * (p * z + 0.5 * z * z) for p, z in visits]
    footprint = math.fsum(areas) / tokens
    deviation = math.sqrt(
        math.fsum((a - footprint * z) ** 2 for a, (_, z) in zip(areas, visits, strict=True)) / (n - 1) / n
    )
    limit = pool_mib / footprint
    return {
        "n_star": min(slots, limit),
        "binding": "memory" if limit < slots else "slots",
        "memory_limit": limit,
        "near_crossover": abs(limit / slots - 1.0) <= CAPACITY_TOLERANCE,
        "footprint_mib": footprint,
        "footprint_relative_error": deviation * n / tokens / footprint,
        "pool_per_slot_mib": pool_mib / slots,
        "length_ratio": sum(z * z for _, z in visits) / tokens,
        "crossover_length_ratio": 2.0 * (pool_mib / slots / gamma - sum(p * z for p, z in visits) / tokens),
    }


def steady_window(
    steps: Sequence[SchedulerStep],
    finished: Sequence[float],
    last_submission: float,
    slots: int,
    needed: int,
) -> tuple[float, float]:
    full = next((step for step in steps if step.running == slots or step.denials), None)
    if full is None:
        raise ValueError("neither slots nor KV memory ever saturated")
    later = sorted(t for t in finished if t > full.t)
    start = later[full.running - 1] if len(later) >= full.running else math.inf
    visits = sum(start < t <= last_submission for t in later)
    if visits < needed:
        raise ValueError(f"steady window holds {visits} completed visits; {needed} required")
    return start, last_submission


def judge_capacity_cell(cell: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    close = abs(summary["ratio_to_prediction"] - 1.0) <= CAPACITY_TOLERANCE
    return "supported" if close and (cell["near_crossover"] or summary["binding"] == cell["binding"]) else "refuted"


def run_v1_occupancy_variance(
    occupancy_timeline: Sequence[tuple[float, int, float]],
    *,
    arrival_rate: float,
    tier: TierPhysics,
    prompts: Sequence[int],
    outputs: Sequence[int],
    observed_decode_rate: float,
    warmup_seconds: float,
    end_seconds: float | None = None,
) -> dict:
    """Evaluate T5 infinite-server KV occupancy mean (lambda F) and variance (lambda F_2) on a timeline.

    `occupancy_timeline` is a sorted sequence of `(t_seconds, running_count, kv_used_mib)` left-held
    steps from either an `AllocatorObserverScheduler` trace, `/metrics` polling, or `simulate_cluster`.
    Compares true higher-moment prediction (E[Z^2], E[Z^3]) against the mean-length baseline (E[Z]^2, E[Z]^3).
    """
    if len(occupancy_timeline) < 2:
        raise ValueError("occupancy_timeline requires at least two (time, running, kv_mib) points")
    if arrival_rate <= 0 or observed_decode_rate <= 0:
        raise ValueError("arrival_rate and observed_decode_rate must be positive")

    t_stop = occupancy_timeline[-1][0] if end_seconds is None else float(end_seconds)
    if t_stop <= warmup_seconds:
        raise ValueError("measurement window [warmup_seconds, end_seconds] is empty")

    segments: list[tuple[float, int, float]] = []
    for (t0, run0, kv0), (t1, _, _) in zip(occupancy_timeline, occupancy_timeline[1:]):
        lo = max(float(t0), float(warmup_seconds))
        hi = min(float(t1), t_stop)
        if hi > lo:
            segments.append((hi - lo, int(run0), float(kv0)))
    total_sec = math.fsum(dt for dt, _, _ in segments)
    if total_sec <= 0:
        raise ValueError("zero positive exposure in [warmup_seconds, end_seconds]")

    emp_mean_n = math.fsum(dt * n for dt, n, _ in segments) / total_sec
    emp_mean_k = math.fsum(dt * kv for dt, _, kv in segments) / total_sec
    emp_var_k = math.fsum(dt * (kv - emp_mean_k) ** 2 for dt, _, kv in segments) / total_sec
    frac_at_slot_limit = math.fsum(dt for dt, n, _ in segments if n >= tier.max_num_seqs) / total_sec

    vm = VisitMoments.from_observations(tier, prompts, outputs)
    s_pred, f_pred, f2_pred = vm.footprints(observed_decode_rate, stall_concurrency=1.0)
    pred_mean_n = arrival_rate * s_pred
    pred_mean_k = arrival_rate * f_pred
    pred_var_k = arrival_rate * f2_pred

    # Mean-length baseline replaces random Z_m by constant round(E[Z]) and p_m by round(E[p]).
    mean_p = round(fmean(prompts))
    mean_z = round(fmean(outputs))
    vm_mean_only = VisitMoments.from_observations(tier, [mean_p], [mean_z])
    _, f_mean_only, f2_mean_only = vm_mean_only.footprints(observed_decode_rate, stall_concurrency=1.0)
    mean_only_mean_k = arrival_rate * f_mean_only
    mean_only_var_k = arrival_rate * f2_mean_only

    mean_err = abs(emp_mean_k / pred_mean_k - 1.0) if pred_mean_k > 0 else 0.0
    var_err = abs(emp_var_k / pred_var_k - 1.0) if pred_var_k > 0 else 0.0
    beats_mean_only = abs(emp_var_k - pred_var_k) < abs(emp_var_k - mean_only_var_k)
    passed = (mean_err <= V1_MEAN_TOLERANCE) and (var_err <= V1_VARIANCE_TOLERANCE) and beats_mean_only

    return {
        "window_seconds": total_sec,
        "arrival_rate": arrival_rate,
        "observed_decode_rate": observed_decode_rate,
        "slot_limit_fraction": frac_at_slot_limit,
        "empirical": {"mean_running": emp_mean_n, "mean_kv_mib": emp_mean_k, "var_kv_mib2": emp_var_k},
        "predicted_t5": {"mean_running": pred_mean_n, "mean_kv_mib": pred_mean_k, "var_kv_mib2": pred_var_k},
        "predicted_mean_length_only": {"mean_kv_mib": mean_only_mean_k, "var_kv_mib2": mean_only_var_k},
        "relative_error": {"mean_kv": mean_err, "var_kv": var_err},
        "closer_than_mean_only": beats_mean_only,
        "verdict": "supported" if passed else "refuted",
    }


# --- V2: Plateau Cap Pinning & Rescoring Invariance Check ---


def run_v2_plateau_check(
    runs_by_load_and_plan: Mapping[float, Mapping[str, Sequence[SimulatedRequest]]],
    *,
    registered_plan: str,
    plateau_loads: tuple[float, float],
    rescorings: Sequence[Mapping[str, float]],
    zero_credit_shallower_plan: str | None = None,
    rate_agreement_tolerance: float = 0.15,
    blocks: int = 10,
) -> dict:
    """Evaluate V2 plateau optimality, load-invariance of specialist rate/mix, and rescoring invariance.

    `runs_by_load_and_plan[load][plan_name]` holds completed `SimulatedRequest` lists (with common
    arrival sequences across candidate plans). Each rescoring entry specifies `{"delay_cost": c, "gate_credit": v}`.
    """
    l1, l2 = plateau_loads
    for ld in (l1, l2):
        if ld not in runs_by_load_and_plan or registered_plan not in runs_by_load_and_plan[ld]:
            raise ValueError(f"missing plateau load {ld} or registered plan {registered_plan!r}")

    def rescore_req(r: SimulatedRequest, c: float, credit: float) -> float:
        if r.declined:
            return 0.0  # Measured net of alternative credit.
        return (r.quality - credit) - c * r.delay

    def plan_welfare(reqs: Sequence[SimulatedRequest], c: float, credit: float) -> list[float]:
        return [rescore_req(r, c, credit) for r in reqs]

    def served_rate(reqs: Sequence[SimulatedRequest]) -> float:
        span = max(reqs[-1].arrival - reqs[0].arrival, 1e-6) * (len(reqs) / max(1, len(reqs) - 1))
        return sum(not r.declined for r in reqs) / span

    r1 = served_rate(runs_by_load_and_plan[l1][registered_plan])
    r2 = served_rate(runs_by_load_and_plan[l2][registered_plan])
    rate_shift = abs(r1 - r2) / max(r1, r2, 1e-9)

    rescoring_verdicts: list[dict[str, Any]] = []
    invariance_ok = True
    neighbor_beat_registered = False

    for setting in rescorings:
        c = float(setting["delay_cost"])
        credit = float(setting["gate_credit"])
        winners: dict[float, str] = {}
        for ld in (l1, l2):
            plans = runs_by_load_and_plan[ld]
            means = {name: fmean(plan_welfare(reqs, c, credit)) for name, reqs in plans.items()}
            winners[ld] = max(means, key=means.__getitem__)
            reg_vals = plan_welfare(plans[registered_plan], c, credit)
            for name, reqs in plans.items():
                if name == registered_plan:
                    continue
                diffs = [x - y for x, y in zip(plan_welfare(reqs, c, credit), reg_vals, strict=True)]
                ci = batch_means_ci(diffs, blocks=blocks)
                if credit > 0 and ci["low"] > 0:
                    neighbor_beat_registered = True
        if credit > 0:
            same = winners[l1] == winners[l2] == registered_plan
            invariance_ok = invariance_ok and same
        elif zero_credit_shallower_plan is not None:
            same = winners[l1] == zero_credit_shallower_plan and winners[l2] == zero_credit_shallower_plan
            invariance_ok = invariance_ok and same
        rescoring_verdicts.append({"delay_cost": c, "gate_credit": credit, "winners": winners})

    passed = (rate_shift <= rate_agreement_tolerance) and invariance_ok and (not neighbor_beat_registered)
    return {
        "registered_plan": registered_plan,
        "plateau_loads": [l1, l2],
        "specialist_served_rates": {str(l1): r1, str(l2): r2},
        "relative_rate_shift": rate_shift,
        "rescorings": rescoring_verdicts,
        "neighbor_beat_registered_ci95": neighbor_beat_registered,
        "verdict": "supported" if passed else "refuted",
    }
