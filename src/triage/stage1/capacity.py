"""Stage 1: closed-loop test of which resource limits specialist concurrency.

A running visit holds one of B sequence slots and KV memory that grows with its
tokens. With p prompt and Z output tokens, a constant decode rate and negligible
setup, its footprint averaged over its slot time is

    f = gamma E[p Z + Z^2/2] / E[Z]    (MiB; the rate cancels)

and the claim for a saturated server with M MiB is n* = min(B, M/f). Memory binds
when f > M/B, that is when E[Z^2]/E[Z] > 2 (M/B/gamma - E[p Z]/E[Z]).

The plan is written before any server starts, from unscored development token counts
and the measured KV slope. The scheduler trace of physics.py supplies every engine
quantity. docs/study-protocol-stage1.md states the window and the decision rule.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, wait
from contextlib import contextmanager
import gzip
from importlib.metadata import version
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple, TextIO

from ..gateway import HOST, _check_port, _clean_up
from . import inference, live
from .panel import COUNTS, DOMAINS
from .physics import MIB


TIER = "specialist"
PORT = live.PORTS[1]
SETTINGS = ((8, 1.0), (8, 0.5), (16, 1.0), (32, 1.0))  # Slots, multiple of the measured pool.
SEED = 1
TOLERANCE = 0.15  # Accepted relative error of mean running.
SAMPLING_ERROR = 0.05  # Largest accepted relative standard error of f in a window.
CELL_SECONDS = 5400  # A hang guard, not a target. The longest planned cell is under an hour.
VISIT_FIELDS = ("prompt_tokens", "tokens", "reasoning_tokens", "final_tokens", "status")


class Step(NamedTuple):
    """Engine state after one scheduling decision, held until the next one."""

    t: float
    running: int
    waiting: int
    used: int  # KV blocks.
    preemptions: int
    denials: int
    computed: int  # Scheduled tokens, recomputed ones included.
    decoding: int  # Streams scheduled for one token; each returns a new output token.


class Server(NamedTuple):
    client: live.Client
    trace: TextIO
    check: Callable[[], None]


def predict(visits: Sequence[tuple[int, int]], gamma: float, slots: int, pool_mib: float) -> dict:
    """The claim for (prompt, output) token counts, with the sampling error of f."""
    n, tokens = len(visits), sum(z for _, z in visits)
    areas = [gamma * (p * z + z * z / 2) for p, z in visits]
    footprint = math.fsum(areas) / tokens
    deviation = math.sqrt(math.fsum((a - footprint * z)**2 for a, (_, z) in zip(areas, visits, strict=True)) / (n - 1) / n)
    limit = pool_mib / footprint
    return dict(
        n_star=min(slots, limit), binding="memory" if limit < slots else "slots", memory_limit=limit,
        near_crossover=abs(limit / slots - 1) <= TOLERANCE,
        footprint_mib=footprint, footprint_relative_error=deviation * n / tokens / footprint,
        pool_per_slot_mib=pool_mib / slots, length_ratio=sum(z * z for _, z in visits) / tokens,
        crossover_length_ratio=2 * (pool_mib / slots / gamma - sum(p * z for p, z in visits) / tokens),
    )


def make_plan(rows: Sequence[dict], measured: dict, inputs: dict) -> dict:
    """Fix pools, list passes and predictions for every cell before measurement."""
    pool = measured["pool"]
    longest = math.ceil(measured["max_model_len"] / measured["block_tokens"])
    cells = []
    for slots, ratio in SETTINGS:
        blocks = max(round(ratio * pool["allocatable_blocks"]), longest)  # vLLM refuses a smaller pool.
        for cap in inference.DEPTHS:
            visits = [(row["specialist"][str(cap)]["prompt_tokens"], row["specialist"][str(cap)]["tokens"]) for row in rows]
            claim = predict(visits, measured["gamma_mib_per_token"], slots, blocks * pool["bytes_per_block"] / MIB)
            needed = math.ceil(len(rows) * (claim["footprint_relative_error"] / SAMPLING_ERROR)**2)
            # The window loses at most B visits to ramp-up and the 2B still outstanding at the end.
            cells.append(dict(name=f"slots{slots}-blocks{blocks}-cap{cap}", slots=slots, blocks=blocks, cap=cap,
                              pool_ratio=blocks / pool["allocatable_blocks"], needed_visits=needed,
                              passes=math.ceil((3 * slots + needed) / len(rows)), **claim))
    return dict(study="stage1-capacity", inputs_sha256=inputs, seed=SEED, tolerance=TOLERANCE,
                sampling_error=SAMPLING_ERROR, cells=cells)


def question_sequence(rows: Sequence[dict], passes: int) -> list[live.Question]:
    """Reshuffle each pass with one seed, so every cell starts with the same order."""
    rng = random.Random(SEED)
    return [live.Question(row["id"], row["domain"], row["question"])
            for _ in range(passes) for row in rng.sample(rows, len(rows))]


def read_steps(trace: Iterable[str]) -> list[Step]:
    steps = []
    for line in trace:
        if not line.endswith("\n"):
            break  # The engine flushes whole steps only when idle; a stopped cell can end mid-line.
        row = json.loads(line)
        scheduled = [n for _, n, _ in row["seq"]]
        steps.append(Step(row["t"], row["running"], row["waiting"], row["used"], row["preemptions"], row["denials"],
                          sum(scheduled), scheduled.count(1)))
    return steps


def steady_window(steps: Sequence[Step], finished: Sequence[float], last_submission: float,
                  slots: int, needed: int) -> tuple[float, float]:
    """From one turnover after the first full slot set or allocation denial to the last submission."""
    full = next((step for step in steps if step.running == slots or step.denials), None)
    if full is None:
        raise ValueError("neither slots nor KV memory ever filled")
    later = sorted(t for t in finished if t > full.t)
    start = later[full.running - 1] if len(later) >= full.running else math.inf
    visits = sum(start < t <= last_submission for t in later)
    if visits < needed:
        raise ValueError(f"steady window holds {visits} completed visits; {needed} are needed")
    return start, last_submission


def summarize(cell: dict, visits: Sequence[dict], steps: Sequence[Step], gamma: float, block_mib: float) -> dict:
    """Measure the steady window; recomputation is reconciled over the whole drained cell."""
    if not steps or steps[-1].running or steps[-1].waiting or steps[-1].used:
        raise ValueError("scheduler trace does not end with an empty engine")
    preemptions = sum(step.preemptions for step in steps)
    # The last output token is never fed back. Anything above one pass over the rest was recomputed.
    once = sum(visit["prompt_tokens"] + visit["tokens"] - 1 for visit in visits)
    recomputed = sum(step.computed for step in steps) - once
    if recomputed < 0 or (recomputed and not preemptions):
        raise ValueError("scheduled tokens do not reconcile with completed visits and preemptions")
    finished = [visit["completed"] for visit in visits]
    start, end = steady_window(steps, finished, max(visit["started"] for visit in visits), cell["slots"], cell["needed_visits"])
    held = [(right.t - left.t, left) for left, right in zip(steps, steps[1:]) if start <= left.t < end]
    seconds = math.fsum(dt for dt, _ in held)

    def mean(value: Callable[[Step], float]) -> float:
        return math.fsum(dt * value(step) for dt, step in held) / seconds

    rates = {}
    for n in sorted({step.running for _, step in held if step.running}):
        level = [(dt, step) for dt, step in held if step.running == n]
        exposure = math.fsum(dt for dt, _ in level)
        rates[n] = dict(seconds=exposure, tokens_per_stream_second=sum(step.decoding for _, step in level) / exposure / n)
    completed = sum(start < t <= end for t in finished)
    running, full = mean(lambda step: step.running), mean(lambda step: step.running == cell["slots"])
    in_window = sum(step.preemptions for _, step in held)
    return dict(
        window=[start, end], window_seconds=seconds, window_visits=completed,
        mean_running=running, ratio_to_prediction=running / cell["n_star"],
        slots_full_fraction=full, binding="slots" if full >= .5 else "memory",
        mean_waiting=mean(lambda step: step.waiting), mean_kv_fraction=mean(lambda step: step.used) / cell["blocks"],
        mean_footprint_mib=mean(lambda step: step.used) * block_mib / running,
        visits_per_second=completed / seconds, useful_tokens_per_second=sum(step.decoding for _, step in held) / seconds,
        stream_rate_by_running=rates, preemptions=in_window, preemptions_per_visit=in_window / completed,
        allocation_denials=sum(step.denials for _, step in held),
        # With the lengths of this run, to separate length drift from the law itself. Not judged.
        n_star_realized=predict([(visit["prompt_tokens"], visit["tokens"]) for visit in visits], gamma,
                                cell["slots"], cell["blocks"] * block_mib)["n_star"],
        whole_cell=dict(visits=len(visits), seconds=max(finished) - min(visit["started"] for visit in visits),
                        preemptions=preemptions, recomputed_tokens=recomputed,
                        recomputed_tokens_per_visit=recomputed / len(visits), recomputed_per_needed_token=recomputed / once),
    )


def judge(cell: dict, summary: dict) -> str:
    """Near the crossover neither resource is predicted to dominate, so only concurrency is judged."""
    close = abs(summary["ratio_to_prediction"] - 1) <= TOLERANCE
    return "supported" if close and (cell["near_crossover"] or summary["binding"] == cell["binding"]) else "refuted"


def aggregate(plan: dict, records: dict[str, dict]) -> dict:
    cells = [dict(cell, status="not run", verdict="not tested", reason=None, summary=None) | {
        key: value for key, value in records.get(cell["name"], {}).items() if key not in ("visits", "steps")
    } for cell in plan["cells"]]
    verdicts = {cell["verdict"] for cell in cells}
    claim = "refuted" if "refuted" in verdicts else "supported" if verdicts == {"supported"} else "inconclusive"
    return dict(claim=claim, complete=all(cell["status"] == "complete" for cell in cells), cells=cells)


def closed_loop(client: live.Client, questions: Sequence[live.Question], cap: int, outstanding: int,
                futures: list[Future], check: Callable[[], None], *, timeout: float) -> None:
    """Keep ``outstanding`` visits submitted until the list runs out: each worker holds one."""
    with live._workers(outstanding, "visit") as pool:
        futures += [pool.submit(live._visit, client, question, cap) for question in questions]
        deadline, pending = monotonic() + timeout, set(futures)
        while pending:
            check()
            if monotonic() >= deadline:
                raise TimeoutError(f"cell did not finish in {timeout:g} seconds")
            pending = wait(pending, timeout=1).not_done


def _visit_row(question: live.Question, future: Future) -> dict:
    row = dict(id=question.id, domain=question.domain)
    if not future.done() or future.cancelled():
        return dict(row, state="unfinished")
    if (exc := future.exception()) is not None:
        return dict(row, state="failed", error=f"{type(exc).__name__}: {exc}")
    started, completed, output = future.result()
    return dict(row, state="completed", started=started, completed=completed, **{key: output[key] for key in VISIT_FIELDS})


def _idle(check: Callable[[], None], timeout: float = 10) -> int:
    """Wait for an empty engine and return its preemption counter."""
    deadline = monotonic() + timeout
    while True:
        check()
        sample = live._metrics(PORT)
        if sample.running == sample.waiting == sample.kv == 0:
            return sample.preemptions
        if monotonic() >= deadline:
            raise TimeoutError("engine did not drain")
        sleep(.1)


def run_cell(record: dict, cell: dict, questions: Sequence[live.Question], server: Server,
             gamma: float, block_mib: float, *, timeout: float = CELL_SECONDS) -> None:
    """Fill ``record`` in place, so the caller can save whatever a stopped cell reached."""
    record.update(status="partial", verdict="not tested", reason=None, summary=None)
    futures: list[Future] = []
    try:
        before = _idle(server.check)
        server.trace.read()  # Skip the startup probes, flushed when the engine went idle.
        closed_loop(server.client, questions, cell["cap"], 2 * cell["slots"], futures, server.check, timeout=timeout)
        record["preemption_counter"] = _idle(server.check) - before
    except BaseException as exc:  # SIGTERM arrives as SystemExit.
        record["reason"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record["visits"] = [_visit_row(question, future) for question, future in zip(questions, futures)]
        record["steps"] = read_steps(server.trace)
    if failed := sum(visit["state"] != "completed" for visit in record["visits"]):
        record["reason"] = f"{failed} visits failed"
        return
    record["status"] = "complete"
    try:
        record["summary"] = summarize(cell, record["visits"], record["steps"], gamma, block_mib)
    except ValueError as exc:
        record["reason"] = str(exc)
    else:
        record["verdict"] = judge(cell, record["summary"])


def serving_command(engine: dict, weights: Path, slots: int, kv_bytes: int) -> list[str]:
    """The live comparison's command with other limits and the per-step observer."""
    changed = {"--max-num-seqs": str(slots), "--kv-cache-memory-bytes": str(kv_bytes),
               "--scheduler-cls": "triage.stage1.physics.ObservedScheduler"}
    command = live._engine_command(engine, TIER, weights, PORT)
    return [changed.get(flag, value) for flag, value in zip(["", *command], command)]


@contextmanager
def _server(dest: Path, name: str, engine: dict, weights: Path, pool: dict, slots: int, blocks: int,
            device: str, startup_timeout: float):
    _check_port(PORT)
    command = serving_command(engine, weights, slots, (blocks + 1) * pool["bytes_per_block"])  # One null block.
    client = inference.Generator(f"http://{HOST}:{PORT}", weights, TIER, inference.QwenPrompt.load(weights),
                                 max_model_len=engine["max_model_len"])
    client._transport.timeout = CELL_SECONDS  # A visit can queue behind 2B others before its first byte.
    children: list[subprocess.Popen] = []

    def check() -> None:
        if (status := os.waitid(os.P_PID, children[0].pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)) is not None:
            raise RuntimeError(f"{TIER} vLLM exited ({status.si_status}); see private {name}.log")

    with TemporaryDirectory(dir="/tmp", prefix="stage1-capacity-") as scratch:
        path = Path(scratch) / "allocator.jsonl"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "VLLM_USE_V2_MODEL_RUNNER": "0",
               "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(startup_timeout)), "STAGE1_ALLOCATOR_TRACE": str(path),
               "VLLM_HOST_IP": HOST, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        try:
            with (dest / f"{name}.log").open("x") as log:
                children.append(subprocess.Popen(command, cwd=dest, env=env, start_new_session=True,
                                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
            deadline = monotonic() + startup_timeout
            while not live._healthy(PORT):
                check()
                if monotonic() >= deadline:
                    raise TimeoutError(f"{name} was not ready in {startup_timeout:g} seconds")
                sleep(.4)
            with path.open() as trace:
                geometry = json.loads(trace.readline())
                if (geometry["allocatable_blocks"] != blocks or geometry["bytes_per_block"] != pool["bytes_per_block"]
                        or geometry["groups"] != pool["groups"]):
                    raise ValueError(f"{name}: allocator pool differs from the plan")
                live._write(dest / f"{name}.serving.json", dict(command=command, pool=geometry,
                            served_version=client.check_server(), synthetic_probe=client.probe()))
                yield Server(client, trace, check)
        finally:
            _clean_up(children)


def _save(path: Path, value: object) -> None:
    """Replace atomically, so a killed job leaves only whole files."""
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    temporary.replace(path)


def development_rows(directory: Path, physics_sha256: str) -> tuple[list[dict], str]:
    """Read the unscored development export; it holds questions and token counts, no labels."""
    raw = live._blob(directory / "dev.responses.jsonl")
    manifest = live._decode(live._blob(directory / "dev.manifest.json"))
    if (manifest["phase"] != "dev" or manifest["scored"] is not False or manifest["response_sha256"] != live._sha(raw)
            or manifest["settings"]["physics_sha256"] != physics_sha256
            or manifest["settings"]["protocol"] != inference.protocol_manifest()):
        raise ValueError("development export does not match its manifest, this protocol or the physics report")
    rows = [live._decode(line) for line in raw.splitlines()]
    expected = {(split, domain): COUNTS[split] for split in ("train", "calibration") for domain in DOMAINS}
    if Counter((row["split"], row["domain"]) for row in rows) != expected or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("expected exactly the 96 training and calibration questions")
    return rows, live._sha(raw)


def resume_cells(prior: Path, dest: Path, plan: dict) -> dict[str, dict]:
    """Copy completed cells of an earlier run of the identical plan."""
    if live._blob(prior / "predictions.json") != (dest / "predictions.json").read_bytes():
        raise ValueError("the earlier run used a different plan")
    records = {}
    for cell in plan["cells"]:
        name = f"{cell['name']}.json.gz"
        if (prior / name).exists():
            record = live._decode(gzip.decompress(live._blob(prior / name)))  # gzip checks its own CRC.
            if record["status"] == "complete":
                shutil.copyfile(prior / name, dest / name)
                records[cell["name"]] = record
    return records


def _run(args) -> None:
    dest = live._private_dir(Path(os.environ["ROUTING_RUN_DIR"]))
    physics_raw = live._blob(args.physics)
    report = live._decode(physics_raw)
    measured = report["tiers"][TIER]
    weights = Path(measured["weights"]).resolve(strict=True)
    engine = inference.physics_tier(report, inference.model_manifest(weights), TIER)
    if version("vllm") != engine["vllm_version"]:
        raise ValueError("capacity requires the same vLLM build as the measured physics")
    rows, responses_sha256 = development_rows(live._private_dir(args.dev_dir), live._sha(physics_raw))
    plan = make_plan(rows, measured, dict(dev_responses=responses_sha256, physics=live._sha(physics_raw)))
    live._write(dest / "predictions.json", plan)
    records = resume_cells(live._private_dir(args.resume), dest, plan) if args.resume else {}
    _save(dest / "aggregate.json", aggregate(plan, records))
    (device,), hardware = live._devices(1)
    live._write(dest / "hardware.json", hardware)

    pool = measured["pool"]
    for (slots, blocks), group in groupby(plan["cells"], key=lambda cell: (cell["slots"], cell["blocks"])):
        pending = [cell for cell in group if cell["name"] not in records]
        if not pending:
            continue
        with _server(dest, f"slots{slots}-blocks{blocks}", engine, weights, pool, slots, blocks, device,
                     args.startup_timeout) as server:
            for cell in pending:
                record = records[cell["name"]] = {}
                try:
                    run_cell(record, cell, question_sequence(rows, cell["passes"]), server,
                             measured["gamma_mib_per_token"], pool["bytes_per_block"] / MIB)
                finally:
                    _save(dest / f"{cell['name']}.json.gz", record)
                    _save(dest / "aggregate.json", aggregate(plan, records))
                print(f"{cell['name']}: {record['status']}, {record['verdict']}", flush=True)
    result = aggregate(plan, records)
    print(f"stage1-capacity: claim {result['claim']}; complete {result['complete']}; see private aggregate.json")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dev_dir", type=Path, help="private artifacts of the development collection (unscored export is read)")
    parser.add_argument("physics", type=Path, help="measured physics.json used by that collection")
    parser.add_argument("--resume", type=Path, metavar="ARTIFACTS", help="reuse completed cells of an earlier identical plan")
    parser.add_argument("--startup-timeout", type=float, default=live.MAX_STARTUP_SECONDS, help="seconds per server start")
    args = parser.parse_args(argv)
    os.umask(0o077)

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        _run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"stage1-capacity: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
