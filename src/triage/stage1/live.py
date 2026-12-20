"""Stage 1: open-loop HTTP measurements, then private scoring and paired replay."""

from __future__ import annotations

import argparse
import asyncio
from bisect import bisect_right
from contextlib import asynccontextmanager, contextmanager
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import fmean
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, Protocol

from ..control import DELAY_COEFFICIENT
from ..gateway import HOST, _check_port, _clean_up
from . import inference, simulation
from .live_observer import EVENTS_ENV, summarize_events
from .panel import DOMAINS


TIERS = inference.TIERS
SEED = 1
REQUESTS = 64
PORTS = (8021, 8022)
RATE_NAMES = ("light", "expert", "dual")
METRICS = (
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
)
QUEUE_HISTOGRAM = "vllm:request_queue_time_seconds"
QUEUE_SUM, QUEUE_COUNT = QUEUE_HISTOGRAM + "_sum", QUEUE_HISTOGRAM + "_count"
_METRIC_NAMES = frozenset((*METRICS, QUEUE_SUM, QUEUE_COUNT))
MAX_STARTUP_SECONDS = 900
State = simulation.State


class Client(Protocol):
    def generate(self, question: str, depth: int = 0, *, domain: str) -> dict: ...


class Control(Protocol):
    def choose(self, policy: str, domain: str, question: str, state: State) -> tuple[str, int]: ...


@dataclass(frozen=True)
class Question:
    id: str
    domain: str
    question: str


@dataclass(frozen=True)
class Metrics:
    running: int
    waiting: int
    kv: float
    preemptions: int
    queue: tuple[str | None, int, float] | None = None  # Histogram labels, count, sum seconds.

    @property
    def state(self) -> tuple[int, int, float]:
        return self.running, self.waiting, self.kv


@dataclass(frozen=True)
class Sample:
    started: float
    ended: float
    metrics: tuple[Metrics, Metrics]

    @property
    def state(self) -> State:
        return self.metrics[0].state, self.metrics[1].state

    def record(self, origin: float) -> dict:
        return dict(t=max(0.0, self.ended - origin), scrape_started=max(0.0, self.started - origin),
                    scrape_seconds=self.ended - self.started, state=self.state,
                    preemptions=[m.preemptions for m in self.metrics])


def parse_metrics(text: str) -> Metrics:
    """The four routing/pressure metrics are mandatory; queue timings are optional."""
    found = {}
    histogram: dict[str, tuple[str | None, float] | None] = {}
    for line in text.splitlines():
        match_name = re.match(r"^[^\s{]+", line)
        if match_name is None or (name := match_name[0]) not in _METRIC_NAMES:
            continue
        match = re.fullmatch(r'[^\s{]+(\{[^}]*\})?\s+(\S+)(?:\s+\d+)?', line)
        if name in (QUEUE_SUM, QUEUE_COUNT):
            try:
                value = float(match[2]) if match is not None else math.nan
            except ValueError:
                value = math.nan
            histogram[name] = ((match[1], value) if match is not None and name not in histogram
                               and math.isfinite(value) and value >= 0 else None)
            continue
        if match is None or name in found:
            raise ValueError(f"malformed or multiple scheduler series: {name}")
        value = float(match[2])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid scheduler sample: {name}")
        found[name] = value
    try:
        running, waiting, kv, preemptions = (found[name] for name in METRICS)
    except KeyError as exc:
        raise ValueError(f"required vLLM scheduler metric missing: {exc.args[0]}") from exc
    if running > inference.MAX_NUM_SEQS or kv > 1 or not all(v.is_integer() for v in (running, waiting, preemptions)):
        raise ValueError("vLLM scheduler metrics exceed calibrated limits or have noninteger counts")
    total, count = histogram.get(QUEUE_SUM), histogram.get(QUEUE_COUNT)
    queue = None
    if total is not None and count is not None and total[0] == count[0] and count[1].is_integer():
        queue = (total[0], int(count[1]), total[1])
    return Metrics(int(running), int(waiting), kv, int(preemptions), queue)


def _queue_time(points: Sequence[Metrics], completed_hops: int, *, drained: bool) -> dict:
    """vLLM V1 observes initial QUEUED → first SCHEDULED on finished output."""
    missing = dict(status="missing", n=None, sum_seconds=None, mean_seconds=None)
    if not drained:
        return dict(missing, reason="no verified empty drain")
    series = [m.queue for m in points if m.queue is not None]
    if len(points) < 2 or len(series) != len(points):
        return dict(missing, reason="missing, invalid or ambiguous queue histogram series")
    if any(a[0] != b[0] or a[1] > b[1] or a[2] > b[2] for a, b in zip(series, series[1:])):
        return dict(missing, reason="queue histogram changed series or reset")
    n = series[-1][1] - series[0][1]
    seconds = series[-1][2] - series[0][2]
    # The frontend publishes the histogram, not the client. At minimum every
    # completed HTTP hop must be represented; failed/censored hops may also count.
    if n < completed_hops or (n == 0 and seconds != 0):
        return dict(missing, reason="queue histogram did not account for completed hops or its deltas disagree")
    return dict(status="observed", n=n, sum_seconds=seconds if n else None,
                mean_seconds=seconds / n if n else None)


def _metrics(port: int) -> Metrics:
    conn = http.client.HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{HOST}:{port}/metrics returned {response.status}")
            body = response.read(2**21 + 1)
            if len(body) > 2**21:
                raise RuntimeError("oversized scheduler metrics response")
            return parse_metrics(body.decode())
    finally:
        conn.close()


def pressure(samples: Sequence[dict], elapsed: float, *, drained: bool = True) -> dict:
    """Left-hold sampled gauges over the measured window, plus final counter deltas."""
    if not samples or samples[0]["t"] != 0 or elapsed <= 0:
        raise ValueError("pressure needs a baseline and positive elapsed time")
    widths = [max(0.0, min(right["t"], elapsed) - left["t"]) for left, right in zip(samples, samples[1:])]
    covered = math.fsum(widths)

    def fraction(value: float) -> float | None:
        return value / covered if covered else None

    # A scrape that straddles completion can still observe a peak. It has
    # no left-hold exposure beyond the measured window.
    involved = [sample for sample in samples if sample["scrape_started"] <= elapsed]
    tiers = {}
    for i, tier in enumerate(TIERS):
        history = [row["state"][i] for row in involved]
        counts = [row["preemptions"][i] for row in samples]
        if any(a > b for a, b in zip(counts, counts[1:])):
            raise ValueError(f"{tier} preemption counter reset during policy")
        tiers[tier] = {
            "max_running": max(s[0] for s in history), "max_waiting": max(s[1] for s in history),
            "max_kv_fraction": max(s[2] for s in history), "preemptions": counts[-1] - counts[0],
            "mean_running": fraction(math.fsum(dt * s[0] for dt, s in zip(widths, history))),
            "mean_waiting": fraction(math.fsum(dt * s[1] for dt, s in zip(widths, history))),
            "mean_kv_fraction": fraction(math.fsum(dt * s[2] for dt, s in zip(widths, history))),
        }
        for key, test in (
            ("queued", lambda s: s[1] > 0), ("kv_ge_90", lambda s: s[2] >= simulation.NEAR_FULL),
            ("queued_and_kv_ge_90", lambda s: s[1] > 0 and s[2] >= simulation.NEAR_FULL),
        ):
            seconds = math.fsum(dt for dt, state in zip(widths, history) if test(state))
            tiers[tier][f"{key}_seconds"] = seconds
            tiers[tier][f"{key}_fraction"] = fraction(seconds)
    joint = {}
    for key, check in (
        ("both_running", lambda s: s[0] > 0), ("both_queued", lambda s: s[1] > 0),
        ("both_kv_ge_90", lambda s: s[2] >= simulation.NEAR_FULL),
        ("both_pressured", lambda s: s[1] > 0 or s[2] >= simulation.NEAR_FULL),
    ):
        seconds = math.fsum(dt for dt, row in zip(widths, samples) if all(check(s) for s in row["state"]))
        joint[key] = {"seconds": seconds, "fraction": fraction(seconds)}
    return dict(elapsed_seconds=elapsed, covered_seconds=covered, tiers=tiers, simultaneous=joint, samples=len(samples),
                max_sample_gap_seconds=max(widths, default=0.0), max_scrape_seconds=max(s["scrape_seconds"] for s in samples),
                preemption_counter_scope="through verified drain" if drained else "through last successful scrape only",
                coverage="fractions use the covered window of sampled /metrics gauges, with left hold")


def _error_detail(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_error_detail(child) for child in exc.exceptions)
    return str(exc) or type(exc).__name__


def _visit(client: Client, question: Question, depth: int) -> tuple[float, float, dict]:
    began = monotonic()
    value = client.generate(question.question, depth, domain=question.domain)
    return began, monotonic(), value


@contextmanager
def _workers(workers: int, name: str):
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
    try:
        yield pool
    finally:
        # Do not block cancellation on an HTTP worker. The supervisor closes the
        # owned vLLM processes; the transport also has its own I/O watchdog.
        pool.shutdown(wait=False, cancel_futures=True)


async def _wait_for_arrival(at: float) -> None:
    while (left := at - monotonic()) > 0:
        await asyncio.sleep(left)


async def measure(
    events: Sequence[tuple[float, Question]], model: Control, policy: str,
    clients: tuple[Client, Client], ports: tuple[int, int], *, timeout: float, interval: float = 0.1,
    check_servers: Callable[[], None] | None = None, drain_timeout: float = 10.0,
    scheduler_events: tuple[Path, Path] | None = None,
) -> dict:
    """Only public inputs are accepted here; scoring and empirical replay are separate."""
    if not events or any(not math.isfinite(t) or t <= 0 for t in (timeout, interval, drain_timeout)):
        raise ValueError("a bounded policy trace and positive finite metrics interval are required")
    offsets = [at for at, _ in events]
    if offsets != sorted(offsets) or any(not math.isfinite(at) or not 0 <= at < timeout for at in offsets):
        raise ValueError("keep the entire sorted, unscaled arrival trace inside the timeout")
    if len(events) > REQUESTS or len(set(ports)) != 2:
        raise ValueError("expected at most 64 arrivals and two separate server ports")

    loop = asyncio.get_running_loop()
    stopped = asyncio.Event()
    rows: list[dict[str, Any]] = [dict(index=i, id=q.id, domain=q.domain, arrival=at, status="not_dispatched", hops=[])
                                  for i, (at, q) in enumerate(events)]
    history: list[Sample] = []
    workers: list[Future] = []
    origin = None
    elapsed = None
    termination = "finished"
    error = None
    drain_error = None
    drained = False
    with _workers(2, "metrics") as metrics_workers, _workers(len(events), "request") as request_workers:
        async def scrape() -> Sample:
            if check_servers is not None:
                check_servers()
            began = monotonic()
            gate, specialist = await asyncio.gather(*(loop.run_in_executor(metrics_workers, _metrics, p) for p in ports))
            return Sample(began, monotonic(), (gate, specialist))

        async def wait_idle(*, final: bool) -> None:
            async with asyncio.timeout(drain_timeout):
                # An asyncio cancellation does not cancel a running HTTP thread.
                # First settle those transports, then demand fresh empty engines.
                while any(not future.done() for future in workers):
                    if check_servers is not None:
                        check_servers()
                    await asyncio.sleep(interval)
                while True:
                    sample = await scrape()
                    if final:
                        history.append(sample)
                    if all(m.running == m.waiting == m.kv == 0 for m in sample.metrics):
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

        async def run_arrival(row: dict, question: Question, zero: float, cutoff: float) -> None:
            at = row["arrival"]
            planned = zero + at
            await _wait_for_arrival(planned)
            decision = monotonic()
            if decision >= cutoff:
                return
            # The controller can only see observations already available at the
            # planned arrival, even when this task wakes after newer scrapes.
            index = bisect_right(history, planned, key=lambda sample: sample.ended) - 1
            assert index >= 0  # The idle baseline is collected before time zero.
            snapshot = history[index]
            row.update(decision=decision-zero, dispatch_lag_seconds=decision-planned,
                       state=snapshot.state, arrival_snapshot_age_seconds=planned-snapshot.ended,
                       arrival_snapshot_ended=snapshot.ended-zero)
            try:
                if planned - snapshot.started > max(1.0, 3 * interval):
                    raise RuntimeError("scheduler snapshot is stale at arrival")
                mode, cap = model.choose(policy, question.domain, question.question, snapshot.state)
                if type(cap) is not int or not ((mode == "G" and cap == 0) or (mode in ("S", "R") and cap in inference.DEPTHS)):
                    raise ValueError(f"invalid control decision: {(mode, cap)!r}")
                row.update(mode=mode, cap=cap)
                tier = int(mode == "S")
                while (submitted := monotonic()) < cutoff:
                    row.update(status="unresolved", pending_tier=TIERS[tier])
                    future = request_workers.submit(_visit, clients[tier], question, cap if tier else 0)
                    workers.append(future)
                    began, done, output = await asyncio.wrap_future(future)
                    if done > cutoff:
                        return
                    hop = {key: output[key] for key in ("prompt_tokens", "tokens", "reasoning_tokens", "final_tokens",
                                                         "status", "final_budget_reached", "seconds")}
                    hop.update(tier=TIERS[tier], submitted=submitted-zero, started=began-zero, completed=done-zero,
                               thread_dispatch_seconds=began-submitted,
                               client_overhead_seconds=max(0.0, done-began-output["seconds"]))
                    row["hops"].append(hop)
                    row.pop("pending_tier")
                    if tier == 0:
                        if type(output["unresolved"]) is not bool:
                            raise ValueError("gate did not return a boolean referral signal")
                        hop["unresolved"] = output["unresolved"]
                        if mode == "R" and output["unresolved"]:
                            tier = 1
                            row["pending_tier"] = TIERS[tier]
                            continue
                    row.update(status="completed", completed=done-zero, delay=done-zero-at,
                               referred=tier == 1 and mode == "R", candidate=output["text"], format_valid=output["format_valid"])
                    return
            except Exception as exc:
                if (failed := monotonic()) < cutoff:
                    row.update(status="failed", failed_at=failed-zero,
                               error={"type": type(exc).__name__, "detail": str(exc)})
                    row.pop("pending_tier", None)

        async def arrivals(zero: float, cutoff: float) -> None:
            try:
                async with asyncio.TaskGroup() as group:
                    for row, (_, question) in zip(rows, events, strict=True):
                        group.create_task(run_arrival(row, question, zero, cutoff))
            finally:
                stopped.set()

        try:
            await wait_idle(final=False)
            origin = monotonic()
            async with asyncio.timeout(timeout):
                async with asyncio.TaskGroup() as group:
                    group.create_task(poll())
                    group.create_task(arrivals(origin, origin + timeout))
            terminals = [row.get("completed", row.get("failed_at")) for row in rows]
            if any(t is None for t in terminals):
                raise TimeoutError("arrivals did not settle inside the policy window")
            elapsed = max(t for t in terminals if t is not None)
        except TimeoutError as exc:
            termination = "timeout" if origin is not None else "baseline_unavailable"
            error = str(exc) or "policy deadline expired"
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)
        except asyncio.CancelledError:
            termination, error = "interrupted", "capture interrupted"
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)
        except Exception as exc:
            termination, error = "engine_or_metrics_error", _error_detail(exc)
            if origin is not None:
                elapsed = min(timeout, monotonic() - origin)

        if origin is not None and termination in ("finished", "timeout"):
            try:
                await wait_idle(final=True)
                if not all(await asyncio.gather(*(loop.run_in_executor(metrics_workers, _healthy, p) for p in ports))):
                    raise RuntimeError("both engines must report healthy after an empty drain")
                if check_servers is not None:
                    check_servers()
                drained = True
            except asyncio.CancelledError:
                termination, error = "interrupted", "capture interrupted during drain verification"
            except Exception as exc:
                drain_error = _error_detail(exc)

    samples = [sample.record(origin) for sample in history] if origin is not None else []
    summary = None
    if origin is not None and elapsed is not None and elapsed > 0:
        try:
            summary = pressure(samples, elapsed, drained=drained)
        except ValueError as exc:
            drained, termination, error = False, "engine_or_metrics_error", str(exc)
        else:
            summary["admission_queue_scope"] = (
                f"{QUEUE_HISTOGRAM} _sum/_count deltas from idle baseline through verified drain; "
                "initial engine queue to first scheduling for frontend-observed finished visits only"
            )
            summary["scheduler_events_scope"] = (
                "same-host monotonic clock, policy origin through completion or cutoff; allocation denials count "
                "attempts; preemption blocking ends at rescheduling (not recomputation or GPU time); "
                "unresumed includes aborts and resumes beyond the window"
            )
            for i, tier in enumerate(TIERS):
                result = summary["tiers"][tier]
                completed_hops = sum(hop["tier"] == tier for row in rows for hop in row["hops"])
                result["admission_queue"] = _queue_time([s.metrics[i] for s in history], completed_hops, drained=drained)
                result["scheduler_events"] = summarize_events(scheduler_events[i] if scheduler_events else None,
                                                               origin, origin + elapsed)
    return dict(requests=rows, metrics=samples, pressure=summary, elapsed_seconds=elapsed,
                failures=sum(row["status"] == "failed" for row in rows),
                censored=sum(row["status"] in ("not_dispatched", "unresolved") for row in rows),
                termination=termination, error=error, drain_error=drain_error, safe_to_continue=drained)


def _score(row: Mapping, label: Mapping, runtime: Path, cache: dict) -> dict:
    final = row["candidate"]
    if type(row["format_valid"]) is not bool or not isinstance(final, str):
        raise ValueError("invalid final decoding record")
    from .scoring import grade

    key = row["id"], final
    if key not in cache:
        cache[key] = grade(row["domain"], final, label, runtime)
    return cache[key]


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    point = (len(ordered) - 1) * probability
    lo, hi = math.floor(point), math.ceil(point)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (point - lo)


def _summary(rows: list[dict], elapsed: float | None, *, drained: bool = True) -> dict:
    delivered = [r for r in rows if r.get("status", "completed") == "completed"]
    delays = [r["delay"] for r in delivered]
    quality = 100 * fmean(r["correct"] for r in delivered) if delivered else None
    cost = DELAY_COEFFICIENT * fmean(d**2 for d in delays) if delays else None
    failed = sum(r.get("status") == "failed" for r in rows)
    censored = len(rows) - len(delivered) - failed
    on_time = sum(r["correct"] and r["delay"] <= 10 for r in delivered)
    return {
        "n": len(rows), "completed_n": len(delivered), "failed_n": failed, "censored_n": censored,
        "failure_rate": failed / len(rows), "not_completed_rate": (failed + censored) / len(rows),
        "elapsed_seconds": elapsed,
        "drain_seconds": elapsed - rows[-1]["arrival"] if elapsed is not None and drained and not censored else None,
        "mean_delay_seconds": fmean(delays) if delays else None,
        "p95_seconds": _percentile(delays, .95) if delays else None,
        "p99_seconds": _percentile(delays, .99) if delays else None,
        "quality_points": quality, "mean_delay_cost": cost,
        "mean_net_points": quality - cost if quality is not None and cost is not None else None,
        "on_time_correct": on_time, "goodput": on_time / elapsed if elapsed else None,
        "denominators": {"failure_rate": "known failures / all planned arrivals; censored separate",
                         "goodput": "on-time correct / full observed window in seconds (through drain or cutoff)",
                         "quality_cost_and_tails": "completed deliveries only; conditional under missing deliveries"},
        "mode_counts": {mode: sum(r.get("mode") == mode for r in rows) for mode in ("G", "R", "S")},
        "chosen_depth_counts": {str(cap): sum(r.get("mode") in ("R", "S") and r["cap"] == cap for r in rows)
                                for cap in inference.DEPTHS},
        "used_depth_counts": {str(cap): sum((r["mode"] == "S" or r["referred"]) and r["cap"] == cap for r in delivered)
                              for cap in inference.DEPTHS},
        "referred": sum(r["referred"] for r in delivered),
    }


def compare(measured: dict, replayed: list[dict], simulated_pressure: dict, labels: Mapping, runtime: Path, cache: dict) -> dict:
    """Join by trace index, ID and arrival; tolerate policy and referral disagreements."""
    observed, paired, matched = [], [], []
    disagreement = ("mode_disagreement", "cap_disagreement", "referral_disagreement", "path_disagreement")
    for i, (actual, simulated) in enumerate(zip(measured["requests"], replayed, strict=True)):
        if (actual["index"], actual["id"], actual["arrival"]) != (i, simulated["id"], simulated["arrival"]):
            raise ValueError("live and replay traces are not identical")
        row = {key: value for key, value in actual.items() if key != "candidate"}
        pair = dict(index=i, id=row["id"], observed=row, simulated=simulated,
                    delay_delta_seconds=None, **dict.fromkeys(disagreement))
        if row["status"] == "completed":
            score = _score(actual, labels[actual["id"]], runtime, cache)
            row.update(correct=score["correct"], scoring=score)
            pair.update(delay_delta_seconds=row["delay"] - simulated["delay"],
                        mode_disagreement=row["mode"] != simulated["mode"], cap_disagreement=row["cap"] != simulated["cap"],
                        referral_disagreement=row["referred"] != simulated["referred"],
                        path_disagreement=(row["mode"] == "S") != (simulated["mode"] == "S") or row["referred"] != simulated["referred"])
            matched.append(pair)
        observed.append(row)
        paired.append(pair)
    elapsed = measured["elapsed_seconds"]
    lags = [r["dispatch_lag_seconds"] for r in observed if "dispatch_lag_seconds" in r]
    hops = [hop for r in observed for hop in r["hops"]]
    first_starts = [r["hops"][0]["started"] for r in observed if r["hops"]]
    domains = {}
    for domain in DOMAINS:
        subset = [(a, b) for a, b in zip(observed, replayed, strict=True) if a["domain"] == domain]
        domains[domain] = {"n": len(subset), "completed_n": sum(a["status"] == "completed" for a, _ in subset),
                           "live_correct": sum(a.get("correct") is True for a, _ in subset),
                           "replay_correct": sum(b["correct"] for _, b in subset)}
    sim_elapsed = max(r["completed"] for r in replayed)
    return dict(observed=_summary(observed, elapsed, drained=measured["safe_to_continue"]),
                simulated=_summary(replayed, sim_elapsed), requests=paired, by_domain=domains,
                termination=measured["termination"], error=measured["error"], drain_error=measured["drain_error"],
                safe_to_continue=measured["safe_to_continue"],
                live_pressure=measured["pressure"], replay_pressure=simulated_pressure,
                fidelity={"n": len(matched), "planned_n": len(paired), "excluded_n": len(paired) - len(matched),
                          "denominator": "matched live deliveries only; failed and censored pairs are undefined",
                          "mean_delay_delta_seconds": fmean(r["delay_delta_seconds"] for r in matched) if matched else None,
                          "mean_abs_delay_delta_seconds": fmean(abs(r["delay_delta_seconds"]) for r in matched) if matched else None,
                          **{key: sum(r[key] for r in matched) if matched else None for key in disagreement}},
                dispatch={"n": len(lags), "mean_lag_seconds": fmean(lags) if lags else None,
                          "p95_lag_seconds": _percentile(lags, .95) if lags else None, "max_lag_seconds": max(lags, default=None),
                          "max_worker_wait_seconds": max((hop["thread_dispatch_seconds"] for hop in hops), default=None),
                          "max_client_overhead_seconds": max((hop["client_overhead_seconds"] for hop in hops), default=None),
                          "max_arrival_snapshot_age_seconds": max((r["arrival_snapshot_age_seconds"] for r in observed
                                                                    if "arrival_snapshot_age_seconds" in r), default=None),
                          "completed_first_hops_n": len(first_starts),
                          "first_visit_worker_inputs_per_second": len(first_starts)/max(first_starts) if first_starts else None,
                          "prompt_tokens_per_elapsed_second": sum(hop["prompt_tokens"] for hop in hops)/elapsed if elapsed else None})


def _write(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")


def _private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError("refusing a private directory symlink")
    path = path.resolve(strict=True)
    root = Path(__file__).resolve().parents[3]
    info = path.stat()
    if path.is_relative_to(root) or not path.is_dir() or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError("private Stage 1 directories must be owned, mode 0700 and outside the checkout")
    return path


def _blob(path: Path) -> bytes:
    if not path.is_file() or path.is_symlink() or path.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise ValueError(f"missing private Stage 1 file: {path.name}")
    return path.read_bytes()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _decode(raw: bytes):
    try:
        return json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid private Stage 1 JSON") from exc


def _public_questions(raw: bytes) -> list[dict]:
    from .panel import COUNTS, normalize_question

    questions = []
    ids, normalized = set(), set()
    counts = dict.fromkeys(DOMAINS, 0)
    for line in raw.splitlines():
        row = _decode(line)
        if (not isinstance(row, dict) or row.keys() != {"id", "split", "domain", "question"}
                or row["split"] != "test" or row["domain"] not in counts
                or any(not isinstance(row[key], str) or not row[key].strip() for key in ("id", "question"))):
            raise ValueError("live requires the held-out questions-only file (id, split, domain, question)")
        key = normalize_question(row["question"])
        if row["id"] in ids or key in normalized:
            raise ValueError("duplicate held-out ID or normalized question")
        ids.add(row["id"])
        normalized.add(key)
        counts[row["domain"]] += 1
        questions.append(row)
    if any(count != COUNTS["test"] for count in counts.values()):
        raise ValueError("held-out panel counts do not match the frozen protocol")
    return questions


def _engine_command(settings: Mapping, tier: str, weights: Path, port: int) -> list[str]:
    physical = settings["engine_args"]
    return [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights),
            "--host", HOST, "--port", str(port), "--served-model-name", inference.served_name(tier), *physical,
            "--safetensors-load-strategy", "prefetch", "--scheduler-cls", "triage.stage1.live_observer.ObservedScheduler",
            "--enable-prompt-tokens-details", "--logprobs-mode", "raw_logprobs", "--logits-processors", inference.PROCESSOR,
            "--reasoning-parser", "qwen3", "--reasoning-config", json.dumps(inference.REASONING_CONFIG)]


def _devices(count: int) -> tuple[list[str], object]:
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count)))).split(",")
    if len(devices) != count or len(set(devices)) != count or any(
        not re.fullmatch(r"(?:0|[1-9][0-9]*|GPU-[0-9a-fA-F-]{36})", device) for device in devices
    ):
        raise ValueError(f"expected exactly {count} distinct allocated device selectors, not MIG")
    # Exit the check process before starting any engine (no resident CUDA context).
    raw = subprocess.check_output([sys.executable, "-c", '''
import json
import sys
import torch
count = int(sys.argv[1])
if torch.cuda.device_count() != count:
    raise SystemExit(f'expected {count} visible allocated NVIDIA devices')
found = []
for i in range(count):
    with torch.cuda.device(i):
        p = torch.cuda.get_device_properties(i)
        if 'A100' not in p.name or p.total_memory < 75*2**30 or not torch.cuda.is_bf16_supported():
            raise SystemExit(f'expected {count} BF16-capable A100-80GB devices')
        found.append(dict(ordinal=i, name=p.name, memory_bytes=p.total_memory, uuid=str(p.uuid)))
if len({device['uuid'] for device in found}) != count:
    raise SystemExit(f'expected {count} physical NVIDIA device UUIDs')
print(json.dumps(found))
''', str(count)], timeout=30)
    return devices, _decode(raw)


def _healthy(port: int) -> bool:
    conn = http.client.HTTPConnection(HOST, port, timeout=0.5)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def _check_servers(children: Sequence[subprocess.Popen]) -> None:
    for tier, child in zip(TIERS, children):
        if (status := os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)) is not None:
            raise RuntimeError(f"{tier} vLLM exited ({status.si_status}); see private server log")


@asynccontextmanager
async def _servers(out, report, weights, startup_timeout):
    installed = version("vllm")
    if installed.partition("+")[0] != inference.VLLM_VERSION or report["vllm_version"] != installed:
        raise ValueError("live requires the same vLLM 0.22 build as the measured physics")
    for port in PORTS:
        _check_port(port)
    settings = tuple(inference.physics_tier(report, inference.model_manifest(path), tier)
                     for tier, path in zip(TIERS, weights, strict=True))
    commands = [_engine_command(engine, tier, path, port)
                for engine, tier, path, port in zip(settings, TIERS, weights, PORTS, strict=True)]
    devices, gpu_properties = _devices(len(TIERS))
    clients = tuple(inference.Generator(f"http://{HOST}:{port}", path, tier, inference.QwenPrompt.load(path),
                                         max_model_len=engine["max_model_len"])
                    for engine, tier, path, port in zip(settings, TIERS, weights, PORTS, strict=True))
    children: list[subprocess.Popen] = []
    with TemporaryDirectory(dir="/tmp", prefix="stage1-live-scheduler-") as scratch:
        events = tuple(Path(scratch) / f"{tier}.jsonl" for tier in TIERS)
        try:
            for tier, device, args, path in zip(TIERS, devices, commands, events, strict=True):
                # Preserve the calibrated serving flags and bind one launch to each device.
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "VLLM_USE_V2_MODEL_RUNNER": "0",
                       "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(startup_timeout)),
                       EVENTS_ENV: str(path), "VLLM_HOST_IP": HOST,
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                with (out / f"{tier}.log").open("x") as log:
                    children.append(subprocess.Popen(args, cwd=out, env=env, start_new_session=True,
                                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
            async with asyncio.timeout(startup_timeout):
                while True:
                    _check_servers(children)
                    if all(await asyncio.gather(*(asyncio.to_thread(_healthy, port) for port in PORTS))):
                        break
                    await asyncio.sleep(0.4)
                observed_pools = {}
                for tier, path in zip(TIERS, events, strict=True):
                    with path.open("rb") as file:
                        observed = _decode(file.readline())
                    observed_pools[tier] = observed
                    if observed != report["tiers"][tier]["pool"]:
                        raise ValueError(f"{tier}: live allocator block pool differs from calibration")
                checks = await asyncio.gather(*(asyncio.to_thread(client.check_server) for client in clients))
                probes = await asyncio.gather(*(asyncio.to_thread(client.probe) for client in clients))
            _write(out / "serving.json", dict(hardware=gpu_properties, cuda_selectors=devices, vllm=installed,
                   served_versions=dict(zip(TIERS, checks, strict=True)),
                   commands=dict(zip(TIERS, commands, strict=True)), pools=observed_pools,
                   synthetic_probes=dict(zip(TIERS, probes, strict=True))))
            yield (clients[0], clients[1]), children, (events[0], events[1])
        finally:
            # PIDs stayed unreaped; signal only the two owned sessions, even on launch failure.
            _clean_up(children)


def _frozen_plan(dev: Path, physics_path: Path, freeze: Path):
    """Verify the Stage 1 evaluate freeze without opening any test answers."""
    from .control import POLICIES, fit

    raw = _blob(freeze / "load-manifest.json")
    digest = _sha(raw)
    manifest = _decode(raw)
    design = manifest["design"]
    repo = Path(__file__).resolve().parents[3]
    if (_blob(freeze / "load-manifest.sha256").decode().strip() != digest
            or manifest["schema"] != 1 or manifest["study"] != "stage1-shared-pool"
            or design["collection_protocol"] != inference.protocol_manifest()
            or tuple(design["policies"]) != POLICIES or SEED not in design["seeds"]
            or design["sampler_python"] != list(sys.version_info[:2])
            or _sha(_blob(freeze / "structural.json")) != manifest["structural_sha256"]):
        raise ValueError("frozen policy, protocol, sampler, or structural checksum mismatch")
    sources = manifest["sources_sha256"]
    if not {"src/triage/simulation.py", "src/triage/stage1/control.py", "src/triage/stage1/inference.py",
            "src/triage/stage1/simulation.py"} <= sources.keys():
        raise ValueError("freeze lacks sampler, control, inference or replay source hashes")
    for filename, expected in sources.items():
        path = (repo / filename).resolve(strict=True)
        if not path.is_relative_to(repo) or _sha(path.read_bytes()) != expected:
            raise ValueError(f"frozen Stage 1 source differs: {filename}")
    dev_raw, physics_raw = _blob(dev), _blob(physics_path)
    if manifest["inputs_sha256"] != {"dev_scored": _sha(dev_raw), "physics": _sha(physics_raw)}:
        raise ValueError("frozen development or physics input checksum mismatch")
    splits: dict[str, list[dict]] = {"train": [], "calibration": []}
    for line in dev_raw.splitlines():
        row = _decode(line)
        splits[row["split"]].append(row)  # Reject test rows rather than silently filtering them.
    report = _decode(physics_raw)
    model = fit(splits["train"], splits["calibration"], report)
    if model.loads() != manifest["loads"] or set(manifest["loads"]["live_rates"]) != set(RATE_NAMES):
        raise ValueError("calibration refit does not match the frozen arrival rates")
    return model, report, manifest, digest, splits


def _require_disjoint(public: list[dict], splits: dict[str, list[dict]]) -> None:
    from .panel import normalize_question

    dev_ids = {row["id"] for rows in splits.values() for row in rows}
    dev_questions = {normalize_question(row["question"]) for rows in splits.values() for row in rows}
    if any(row["id"] in dev_ids or normalize_question(row["question"]) in dev_questions for row in public):
        raise ValueError("held-out questions overlap the development panel")


def _replay_rows(raw: bytes, public: list[dict]) -> dict[str, dict]:
    expected = {row["id"]: row for row in public}
    test = {}
    required = {str(depth) for depth in inference.DEPTHS}
    for line in raw.splitlines():
        row = _decode(line)
        key = row["id"]
        if (key in test or key not in expected or any(row[field] != value for field, value in expected[key].items())
                or set(row["specialist"]) != required or type(row["gate"]["unresolved"]) is not bool):
            raise ValueError("held-out replay does not match the exact questions-only panel and depth menu")
        for outcome in (row["gate"], *row["specialist"].values()):
            if type(outcome["correct"]) is not bool or any(type(outcome[k]) is not int or outcome[k] < 0
                                                            for k in ("prompt_tokens", "tokens")):
                raise ValueError("held-out replay requires completed scoring and valid token counts")
        test[key] = row
    if test.keys() != expected.keys():
        raise ValueError("held-out replay is incomplete")
    return test


def _checked_score_marker(path: Path, *, freeze: str, panel: str, questions: str, wasi: str) -> dict:
    scores = _decode(_blob(path))
    inputs = scores["inputs_sha256"]
    if (type(scores["schema"]) is not int or scores["schema"] != 1 or scores["phase"] != "test"
            or inputs["policy_header_sha256"] != freeze or inputs["wasi_inventory"] != wasi
            or inputs["panel_manifest"] != panel or inputs["panel_questions"]["test"] != questions):
        raise ValueError("held-out scoring marker does not match the freeze, questions-only panel and WASI runtime")
    return scores


async def _capture_policies(out: Path, trace, model, policies, clients, ports, *, timeout: float,
                            check_servers: Callable[[], None] | None = None,
                            scheduler_events: tuple[Path, Path] | None = None) -> dict:
    capture = {policy: {"status": "not_run"} for policy in policies}
    for policy in policies:
        result = await measure(trace, model, policy, clients, ports, timeout=timeout, check_servers=check_servers,
                               scheduler_events=scheduler_events)
        _write(out / f"{policy}.private-measurement.json", result)
        capture[policy] = {"status": "measured", **{key: result[key] for key in (
            "termination", "error", "drain_error", "safe_to_continue", "failures", "censored",
        )}}
        if not result["safe_to_continue"]:
            for later in capture.values():
                if later["status"] == "not_run":
                    later["reason"] = f"{policy} did not establish a healthy empty drain"
            break
    return capture


async def _capture(out: Path, physics_report, weights, public, trace, model, policies, *, startup: float, timeout: float) -> dict:
    task = asyncio.current_task()
    assert task is not None
    loop = asyncio.get_running_loop()
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    for sig in signals:
        loop.add_signal_handler(sig, task.cancel)
    try:
        async with _servers(out, physics_report, weights, startup) as (clients, children, scheduler_events):
            # Check the measured context with the exact protocol builder before any timed requests.
            for row in public:
                for tier, client in zip(TIERS, clients, strict=True):
                    depths = (0,) if tier == "gate" else (0, inference.DEPTHS[-1])
                    for depth in depths:
                        body = inference._request(client.prompt, row["question"], row["domain"], tier, depth,
                                                  max_model_len=client.max_model_len)
                        if len(body["prompt"]) > physics_report["max_prompt_tokens"]:
                            raise ValueError(f"{tier} cold prompt exceeds the calibrated prompt bound")

            return await _capture_policies(out, trace, model, policies, clients, PORTS, timeout=timeout,
                                           check_servers=lambda: _check_servers(children),
                                           scheduler_events=scheduler_events)
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", choices=RATE_NAMES, help="run one frozen load, all six policies")
    parser.add_argument("input_dir", type=Path, help="private directory with dev.scored.jsonl, physics.json and test.scored.jsonl")
    parser.add_argument("--frozen-dir", type=Path, required=True, help="artifact directory from stage1-evaluate freeze")
    parser.add_argument("--panel-dir", type=Path, help="private panel directory; default ROUTING_STAGE1_ROOT/panel")
    parser.add_argument("--judge-runtime", type=Path, help="verified WASI runtime; default ROUTING_STAGE1_ROOT/judge")
    parser.add_argument("--dev", type=Path, help="override INPUT_DIR/dev.scored.jsonl")
    parser.add_argument("--physics", type=Path, help="override INPUT_DIR/physics.json")
    parser.add_argument("--heldout", type=Path, help="override INPUT_DIR/test.scored.jsonl (only opened after live drain)")
    for tier in TIERS:
        parser.add_argument(f"--{tier}-weights", type=Path, help="explicit path to the matching calibrated snapshot")
    parser.add_argument("--startup-timeout", type=float, default=MAX_STARTUP_SECONDS,
                        help=f"seconds for both engines and synthetic probes (max/default: {MAX_STARTUP_SECONDS})")
    parser.add_argument("--policy-timeout", type=float, default=1800, help="seconds per policy including all arrivals and drain")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        _run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"stage1-live: {exc}\n")


def _run(args) -> None:
    from ..simulation import poisson_events
    from .control import POLICIES

    if not (0 < args.startup_timeout <= MAX_STARTUP_SECONDS):
        raise ValueError(f"startup timeout must be positive and at most {MAX_STARTUP_SECONDS} seconds")
    if not math.isfinite(args.policy_timeout) or args.policy_timeout <= 0:
        raise ValueError("policy timeout must be positive and finite")
    root = Path(os.environ["ROUTING_STAGE1_ROOT"]).resolve(strict=True)
    dest = _private_dir(Path(os.environ["ROUTING_RUN_DIR"]))
    if dest.name != "artifacts" or dest.parent.parent != root / "runs" or dest.parent / "checkout" != Path(__file__).resolve().parents[3]:
        raise ValueError("expected a private Stage 1 Zenith custom-entry run directory")
    input_dir, freeze = _private_dir(args.input_dir), _private_dir(args.frozen_dir)
    panel = _private_dir(args.panel_dir or root / "panel")
    runtime = _private_dir(args.judge_runtime or root / "judge")
    if any((dest / name).exists() or (dest / name).is_symlink() for name in ("serving.json", "aggregate.json", "live-plan.json")):
        raise ValueError("refusing to replace earlier Stage 1 live artifacts")
    model, report, manifest, digest, splits = _frozen_plan(args.dev or input_dir / "dev.scored.jsonl",
                                                           args.physics or input_dir / "physics.json", freeze)
    rate = manifest["loads"]["live_rates"][args.rate]
    if type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("frozen live rate must be positive and finite")
    panel_manifest_raw = _blob(panel / "manifest.json")
    panel_manifest = _decode(panel_manifest_raw)
    prompt_raw = _blob(panel / "test.questions.jsonl")
    if _sha(prompt_raw) != panel_manifest["files"]["test.questions.jsonl"]["sha256"]:
        raise ValueError("questions-only panel checksum mismatch")
    public = _public_questions(prompt_raw)
    _require_disjoint(public, splits)
    trace = [(at, Question(row["id"], row["domain"], row["question"]))
             for at, row in poisson_events(public, rate, REQUESTS, SEED)]
    if trace[-1][0] >= args.policy_timeout:
        raise ValueError("the last scheduled arrival is outside the policy timeout; do not compress the trace")
    weights = tuple((getattr(args, f"{tier}_weights") or Path(report["tiers"][tier]["weights"])).resolve(strict=True) for tier in TIERS)
    if len(set(weights)) != 2:
        raise ValueError("gate and specialist must be separate calibrated snapshots")
    test_path = args.heldout or input_dir / "test.scored.jsonl"
    score_marker = test_path.with_name("test.scoring.json")
    if not test_path.is_file() or not score_marker.is_file():
        raise ValueError("the held-out scored export and test.scoring.json must exist before live")
    # Verify the staged WASI runtime with the trusted setup script and its public
    # synthetic smoke only. Neither the test cases nor the replay are opened here.
    judge_setup = Path(__file__).resolve().parents[3] / "scripts/stage1-judge-setup.py"
    subprocess.run([sys.executable, str(judge_setup), "--runtime-dir", str(runtime), "--verify-only"],
                   stdin=subprocess.DEVNULL, check=True, timeout=120)
    runtime_hash = _sha(_blob(runtime / "SHA256SUMS"))
    scores = _checked_score_marker(score_marker, freeze=digest, panel=_sha(panel_manifest_raw),
                                   questions=_sha(prompt_raw), wasi=runtime_hash)
    run = dict(load=args.rate, rate_per_second=rate, requests_per_policy=REQUESTS, seed=SEED, policies=POLICIES,
               hardware="A100-80GB-2", load_manifest_sha256=digest, questions_sha256=_sha(prompt_raw),
               wasi_inventory_sha256=runtime_hash,
               trace_sha256=_sha(json.dumps([(at, q.id) for at, q in trace]).encode()),
               tail_limit="64 arrivals per policy and one seed; finite-trace tails are descriptive",
               clock="open loop from zero, cold independent visits; drain ends before scoring")
    _write(dest / "live-plan.json", run)
    capture = asyncio.run(_capture(dest, report, weights, public, trace, model, POLICIES,
                                   startup=args.startup_timeout, timeout=args.policy_timeout))
    _write(dest / "capture.json", capture)

    # GPUs have been stopped. The timed path never receives private references or counterfactuals.
    label_raw = _blob(panel / "test.labels.json")
    if _sha(label_raw) != panel_manifest["files"]["test.labels.json"]["sha256"]:
        raise ValueError("hidden label checksum mismatch")
    labels = _decode(label_raw)
    test_raw = _blob(test_path)
    if (scores["outputs_sha256"]["test.scored.jsonl"] != _sha(test_raw)
            or scores["inputs_sha256"]["panel_labels"]["test"] != _sha(label_raw)):
        raise ValueError("held-out scored body or label checksum differs from the scoring marker")
    test = _replay_rows(test_raw, public)
    replay_events = [(at, test[q.id]) for at, q in trace]
    aggregate = {}
    score_cache: dict = {}
    for policy in POLICIES:
        if capture[policy]["status"] == "not_run":
            aggregate[policy] = capture[policy]
            continue
        measured = _decode(_blob(dest / f"{policy}.private-measurement.json"))
        simulated, sim_pressure = simulation.replay(replay_events, model, policy)
        paired = compare(measured, simulated, sim_pressure, labels, runtime, score_cache)
        _write(dest / f"{policy}.private-paired.json", paired)
        aggregate[policy] = {key: value for key, value in paired.items() if key != "requests"}
    unsafe = any(not policy.get("safe_to_continue") for policy in capture.values())
    partial = unsafe or any(policy.get("censored") for policy in capture.values())
    status = "incomplete" if partial else "finished_with_failures" if any(p["failures"] for p in capture.values()) else "finished"
    _write(dest / "aggregate.json", {"run": run, "status": status, "heldout_scored_sha256": _sha(test_raw), "policies": aggregate})
    if unsafe:
        raise RuntimeError("capture stopped without a verified drain; see private capture.json and aggregate.json")
    print(f"stage1-live: {status}; see private aggregate.json")


if __name__ == "__main__":
    main()
