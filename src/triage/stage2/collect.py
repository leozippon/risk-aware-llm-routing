"""Stage 2 collection: both tiers at every cap on one panel split, saved per cell and resumable.

A cell is one (tier, cap, domain). Each tier gets one vLLM server. All of its pending
visits share one queue, longest caps first, and a cell file is written as soon as
its last visit returns. --tier and --domain limit the cells a job decodes. --resume
copies the complete cells of earlier runs whose plan for that cell is the same, so
a pre-empted job loses only the cells in flight and a domain collected again
replaces only its own cells. Code answers are graded in the WASI judge while the
next tier decodes, and analysis.json follows once every cell is graded.
--grade-only serves nothing: it grades and analyzes the cells that its --resume
runs hold between them, which must be every cell of the plan. Only --heldout opens
the held-out split.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, as_completed
from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep

from ..gateway import HOST, _check_port, _clean_up
from ..stage1 import inference as stage1_inference
from ..stage1 import live
from . import analysis, answer, grading, inference, panel
from .grading import read_cell, write_cell

PORT = 8031
STARTUP_SECONDS = 900
JUDGE_SUBDIR = "judge-verified-v1"  # The WASI runtime staged for Stage 1 under the study root.


def cell_name(tier: str, cap: int, domain: str) -> str:
    return f"{tier}-cap{cap}-{domain}"


def all_cells() -> list[tuple[str, int, str]]:
    return [(tier, cap, domain) for tier in inference.TIERS for cap in inference.CAPS for domain in answer.DOMAINS]


def make_plan(split: str, questions: list[dict], hashes: dict, models: dict) -> dict:
    counts = {domain: sum(row["domain"] == domain for row in questions) for domain in answer.DOMAINS}
    return {"study": "stage2-collect", "split": split, "inputs_sha256": hashes, "questions_per_domain": counts,
            "protocol": inference.protocol_manifest(), "models": models,
            "cells": [cell_name(*cell) for cell in all_cells()]}


def cell_plan(plan: dict, tier: str, domain: str) -> dict:
    """The parts of a plan that determine one cell's visits.

    These are the inputs, the split and every shared setting, the tier's model, and
    of each per-domain protocol entry (prompt, answer format, window) only the
    cell's domain. A change to one domain's answer format leaves the other cells valid.
    """
    protocol = {key: value[domain] if isinstance(value, dict) and value.keys() == set(answer.DOMAINS) else value
                for key, value in plan["protocol"].items()}
    return {key: value for key, value in plan.items() if key != "cells"} | {
        "protocol": protocol, "questions_per_domain": plan["questions_per_domain"][domain],
        "models": plan["models"][tier]}


def resume_cells(prior: Path, dest: Path, questions: list[dict]) -> list[str]:
    """Copy whole cells, raw and graded, of an earlier run whose plan for that cell is the same.

    A cell collected under a different plan is never copied, only listed, so it is
    collected again or, with --grade-only, reported missing.
    """
    earlier, plan = (live._decode(live._blob(run / "plan.json")) for run in (prior, dest))
    expected = {domain: [row["id"] for row in questions if row["domain"] == domain] for domain in answer.DOMAINS}
    copied, stale = [], []
    for tier, cap, domain in all_cells():
        name = f"{cell_name(tier, cap, domain)}.jsonl.gz"
        if not (prior / "cells" / name).is_file():
            continue
        if cell_plan(earlier, tier, domain) != cell_plan(plan, tier, domain):
            stale.append(name.removesuffix(".jsonl.gz"))
            continue
        rows = read_cell(prior / "cells" / name)  # gzip checks its own CRC.
        if [row["id"] for row in rows] != expected[domain] or any((r["tier"], r["cap"]) != (tier, cap) for r in rows):
            raise ValueError(f"earlier cell {name} does not hold this plan's questions")
        if (dest / "cells" / name).exists():
            raise ValueError(f"cell {name} is in more than one earlier run")
        for kind in ("cells", "graded"):
            if (prior / kind / name).is_file():
                shutil.copyfile(prior / kind / name, dest / kind / name)
        copied.append(name.removesuffix(".jsonl.gz"))
    if stale:
        print(f"stage2-collect: left out the cells of {prior} collected under a different plan: {', '.join(stale)}",
              flush=True)
    return copied


def run_tier(client, questions: list[dict], cells: list[tuple[str, int, str]], dest: Path, workers: int) -> None:
    """Decode every visit of the given cells; write each cell when its last visit returns."""
    by_domain = {domain: [row for row in questions if row["domain"] == domain] for domain in answer.DOMAINS}
    order = sorted(cells, key=lambda cell: (-cell[1], answer.DOMAINS.index(cell[2])))  # Longest caps first.
    results: dict[tuple[str, int, str], dict[str, dict]] = {cell: {} for cell in order}

    def visit(row: dict, cap: int) -> dict:
        return client.generate(row["question"], row["domain"], cap)

    with live._workers(workers, "visit") as pool:
        futures: dict[Future, tuple[tuple[str, int, str], dict]] = {
            pool.submit(visit, row, cell[1]): (cell, row) for cell in order for row in by_domain[cell[2]]
        }
        for future in as_completed(futures):
            (tier, cap, domain), row = futures[future]
            done = results[tier, cap, domain]
            done[row["id"]] = {"id": row["id"], "domain": domain, "tier": tier, "cap": cap, **future.result()}
            if len(done) == len(by_domain[domain]):
                write_cell(dest / "cells" / f"{cell_name(tier, cap, domain)}.jsonl.gz",
                           [done[question["id"]] for question in by_domain[domain]])
                print(f"stage2-collect: {cell_name(tier, cap, domain)} complete", flush=True)


def serve_command(weights: Path, tier: str) -> list[str]:
    return [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights), "--host", HOST, "--port", str(PORT),
            "--served-model-name", inference.served_name(tier), *inference.engine_args(),
            "--safetensors-load-strategy", "prefetch"]


@contextmanager
def _server(dest: Path, tier: str, weights: Path, prompt: inference.Prompt, device: str, startup: float):
    _check_port(PORT)
    command = serve_command(weights, tier)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "VLLM_USE_V2_MODEL_RUNNER": "0",
           "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(startup)), "VLLM_HOST_IP": HOST,
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    children: list[subprocess.Popen] = []
    try:
        with (dest / f"{tier}.server.log").open("x") as log:
            children.append(subprocess.Popen(command, cwd=dest, env=env, start_new_session=True,
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT))
        deadline = monotonic() + startup
        while not live._healthy(PORT):
            if children[0].poll() is not None:
                raise RuntimeError(f"{tier} vLLM exited ({children[0].returncode}); see private {tier}.server.log")
            if monotonic() >= deadline:
                raise TimeoutError(f"{tier} vLLM was not ready in {startup:g} seconds")
            sleep(0.5)
        client = inference.Client(f"http://{HOST}:{PORT}", weights, tier, prompt)
        live._write(dest / f"{tier}.serving.json", {"command": command, "served_version": client.check_server(),
                                                    "probe": client.probe()})
        yield client
    finally:
        _clean_up(children)


def usable_cpus(cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """The affinity mask capped by the cgroup CPU quota (v2 cpu.max or v1 cfs files).

    A container can list every host CPU while its quota grants a few. Each code grade
    spends about 8 CPU-seconds compiling the WASI runtime, so one judge per listed CPU
    stretches every judge past its wall-clock watchdog and per-case limits.
    """
    cpus = len(os.sched_getaffinity(0))
    if (cgroup / "cpu.max").is_file():
        quota, period = (cgroup / "cpu.max").read_text().split()
    elif (cgroup / "cpu/cpu.cfs_quota_us").is_file():
        quota, period = ((cgroup / "cpu" / name).read_text().strip() for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us"))
    else:
        return cpus
    return cpus if quota in ("max", "-1") else max(1, min(cpus, int(quota) // int(period)))


def _judge_smoke(judge_dir: Path) -> None:
    cases = [{"input": "17 25\n", "output": "42\n"}]
    if not answer.grade("code", "valid", "print(sum(map(int, input().split())))", {"cases": cases}, judge_dir)["correct"]:
        raise RuntimeError("the WASI judge did not accept a correct program")


def _run(args) -> None:
    dest = live._private_dir(Path(os.environ["ROUTING_RUN_DIR"]))
    for kind in ("cells", "graded"):
        (dest / kind).mkdir(mode=0o700, exist_ok=True)
    questions, questions_sha = panel.load_questions(args.panel, heldout=args.heldout)
    labels, labels_sha = panel.load_labels(args.panel, heldout=args.heldout)
    priors = [live._private_dir(path) for path in args.resume]
    if args.grade_only:  # No weights here: the snapshots are those the earlier runs recorded.
        weights, models = {}, live._decode(live._blob(priors[0] / "plan.json"))["models"]
    else:
        weights = {tier: getattr(args, f"{tier}_weights").resolve(strict=True) for tier in inference.TIERS}
        models = {tier: stage1_inference.model_manifest(path) for tier, path in weights.items()}
        if any(model["family"] != "qwen3" for model in models.values()):
            raise ValueError("Stage 2 serves the dense Qwen3 pair")
    manifest_sha = live._sha(live._blob(args.panel / "manifest.json"))
    plan = make_plan("heldout" if args.heldout else "dev", questions,
                     {"panel_manifest": manifest_sha, "questions": questions_sha, "labels": labels_sha}, models)
    live._write(dest / "plan.json", plan)
    copied = [name for prior in priors for name in resume_cells(prior, dest, questions)]
    print(f"stage2-collect: resumed {len(copied)} complete cells", flush=True)
    missing = [name for name in plan["cells"] if name not in copied]
    if args.grade_only and missing:
        raise ValueError(f"--grade-only needs every cell; missing {', '.join(missing)}")
    _judge_smoke(args.judge_dir)
    cpus = usable_cpus()
    print(f"stage2-collect: grading on {cpus} CPUs", flush=True)

    # A tier's code is graded on half the CPUs while the next tier decodes; the rest is graded on all of them.
    with live._workers(1, "grade") as background:
        grading_done: Future | None = None
        tiers = [tier for tier in inference.TIERS if tier in args.tier]
        for index, tier in enumerate(tiers):
            pending = [cell for cell in all_cells() if cell[0] == tier and cell[2] in args.domain
                       and not (dest / "cells" / f"{cell_name(*cell)}.jsonl.gz").exists()]
            if not pending:
                continue
            prompt = inference.Prompt.load(weights[tier])
            for row in questions:  # Fail on any prompt over the limit before the server starts.
                for cap in (0, inference.CAPS[-1]):
                    inference.request(prompt, row["question"], row["domain"], tier, cap)
            (device,), hardware = live._devices(1)
            live._write(dest / f"{tier}.hardware.json", hardware)
            with _server(dest, tier, weights[tier], prompt, device, args.startup_timeout) as client:
                run_tier(client, questions, pending, dest, inference.MAX_NUM_SEQS)
            if grading_done is not None:
                grading_done.result()
                grading_done = None
            if index + 1 < len(tiers):
                grading_done = background.submit(grading.grade_cells, dest, labels, args.judge_dir, max(1, cpus // 2))
        if grading_done is not None:
            grading_done.result()
    grading.grade_cells(dest, labels, args.judge_dir, cpus)

    names = plan["cells"]
    if all((dest / "graded" / f"{name}.jsonl.gz").is_file() for name in names):
        rows = [row for name in names for row in read_cell(dest / "graded" / f"{name}.jsonl.gz")]
        report = analysis.report(rows)
        live._write(dest / "analysis.json", report)
        gate = report["gate_check"]
        print(f"stage2-collect: gate check {'passed' if gate['passed'] else 'failed'}; parse failures "
              f"{gate['parse_failure_rate']:.4f}; specialist gain 0 to 4096 {gate['gain']['mean']:+.4f} "
              f"[{gate['gain']['low']:+.4f}, {gate['gain']['high']:+.4f}]", flush=True)
    else:
        missing = sum(not (dest / "graded" / f"{name}.jsonl.gz").is_file() for name in names)
        print(f"stage2-collect: {missing} cells still missing; resume to finish before analysis", flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", required=True, type=Path, help="private Stage 2 panel directory (manifest.json, dev/)")
    for tier in inference.TIERS:
        parser.add_argument(f"--{tier}-weights", type=Path, help=f"local dense Qwen3 {tier} snapshot (not with --grade-only)")
    study = os.environ.get("ROUTING_STAGE1_ROOT")
    parser.add_argument("--judge-dir", type=Path, default=Path(study) / JUDGE_SUBDIR if study else None,
                        required=not study, help="verified WASI runtime (default: the study root's Stage 1 judge)")
    parser.add_argument("--tier", action="append", choices=inference.TIERS,
                        help="collect only this tier (repeatable; default both)")
    parser.add_argument("--domain", action="append", choices=answer.DOMAINS,
                        help="collect only this domain (repeatable; default all)")
    parser.add_argument("--heldout", action="store_true", help="open the held-out split instead of dev")
    parser.add_argument("--resume", type=Path, action="append", default=[], metavar="ARTIFACTS",
                        help="reuse complete cells of earlier runs whose plan for the cell is the same "
                             "(repeatable; each cell from one run)")
    parser.add_argument("--grade-only", action="store_true",
                        help="serve nothing: grade and analyze the cells of the --resume runs, which must hold every cell")
    parser.add_argument("--startup-timeout", type=float, default=STARTUP_SECONDS, help="seconds per server start")
    args = parser.parse_args(argv)
    weights = [getattr(args, f"{tier}_weights") for tier in inference.TIERS]
    if args.grade_only and (not args.resume or weights != [None] * len(weights)):
        parser.error("--grade-only takes --resume runs and no weights")
    if not args.grade_only and None in weights:
        parser.error("both weights are required unless --grade-only")
    args.tier = args.tier or list(inference.TIERS)
    args.domain = args.domain or list(answer.DOMAINS)
    os.umask(0o077)

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        _run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError,
            stage1_inference.ProtocolError) as exc:
        parser.exit(1, f"stage2-collect: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
