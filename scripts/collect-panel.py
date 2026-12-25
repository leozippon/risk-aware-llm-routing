#!/usr/bin/env python3
"""Resumable GPU panel cell collector and decoupled local CPU batch grader.

GPU collection (Zenith low-priority A100 — skips CPU WASI grading by default so GPUs never idle):
    scripts/zenith-job.sh start -- scripts/collect-panel.py \\
        --split heldout --tier specialist --prior-cells-dir /personal_fast_storage/routing/runs/.../artifacts

Local CPU grading + analysis (run locally after fetching raw cells):
    python3 scripts/collect-panel.py --grade-only --split dev \\
        --panel-dir ~/.local/state/routing/stage2/panel \\
        --judge-dir ~/.local/state/routing/stage1/judge \\
        --prior-cells-dir ~/.local/state/routing/stage2/dev-final \\
        --out-dir ~/.local/state/routing/panel-graded
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import analysis, benchmark, judge, physics, serving  # noqa: E402

PORT = 8031
MAX_NUM_SEQS = 64


def cell_name(tier: str, cap: int, domain: str) -> str:
    return f"{tier}-cap{cap}-{domain}"


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _unpack(result):
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], str):
        return result[0], result[1]
    return result, None


def _reuse_file(src: Path, dst: Path, mode: str) -> None:
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
        return
    shutil.copyfile(src, dst)


def _resume_prior_cells(
    prior_dirs: list[Path],
    dest: Path,
    questions: list[dict],
    caps: list[int],
    link_mode: str,
) -> set[str]:
    expected_ids = {
        dom: [q["id"] if isinstance(q, dict) else q.id for q in questions if (q["domain"] if isinstance(q, dict) else q.domain) == dom]
        for dom in benchmark.DOMAINS
    }
    resumed: set[str] = set()
    for prior in prior_dirs:
        if not prior.is_dir():
            raise FileNotFoundError(f"prior cells directory not found: {prior}")
        for tier in physics.TIERS:
            for cap in caps:
                for dom in benchmark.DOMAINS:
                    cname = cell_name(tier, cap, dom)
                    fname = f"{cname}.jsonl.gz"
                    src = prior / "cells" / fname
                    if not src.is_file():
                        continue
                    dst = dest / "cells" / fname
                    if dst.exists() or dst.is_symlink():
                        continue
                    rows = judge.read_cell(src)
                    if [r["id"] for r in rows] != expected_ids[dom]:
                        raise ValueError(f"prior cell {src} question IDs do not match current split")
                    _reuse_file(src, dst, link_mode)
                    src_graded = prior / "graded" / fname
                    dst_graded = dest / "graded" / fname
                    if src_graded.is_file() and not (dst_graded.exists() or dst_graded.is_symlink()):
                        _reuse_file(src_graded, dst_graded, link_mode)
                    resumed.add(cname)
    return resumed


@contextmanager
def _managed_vllm(dest: Path, tier: str, weights: Path, prompt: serving.Prompt, startup: float, workers: int):
    serving.check_port(PORT)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights),
        "--host", serving.HOST,
        "--port", str(PORT),
        "--served-model-name", f"panel-{tier}",
        "--dtype", "bfloat16",
        "--kv-cache-dtype", "auto",
        "--tensor-parallel-size", "1",
        "--max-model-len", "12288",
        "--max-num-seqs", str(workers),
        "--gpu-memory-utilization", "0.9",
        "--no-enable-prefix-caching",
        "--safetensors-load-strategy", "prefetch",
        "--disable-log-requests",
    ]
    env = {
        **os.environ,
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(startup)),
        "VLLM_HOST_IP": serving.HOST,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    log_path = dest / f"{tier}.server.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=dest, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    try:
        import urllib.request

        deadline = monotonic() + startup
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{tier} vLLM exited ({proc.returncode}); see {log_path}")
            try:
                with urllib.request.urlopen(f"http://{serving.HOST}:{PORT}/health", timeout=2) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                pass
            if monotonic() >= deadline:
                raise TimeoutError(f"{tier} vLLM did not become ready within {startup}s")
            sleep(0.5)
        client = serving.Client(f"http://{serving.HOST}:{PORT}", weights, tier, prompt)
        _write_json(dest / f"{tier}.serving.json", {"command": cmd, "tier": tier, "weights": str(weights)})
        yield client
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                sleep(3)
        proc.wait(timeout=15)


def _collect_tier(client: serving.Client, questions: list[dict], cells: list[tuple[str, int, str]], dest: Path, workers: int) -> None:
    by_dom = {
        dom: [q for q in questions if (q["domain"] if isinstance(q, dict) else q.domain) == dom]
        for dom in benchmark.DOMAINS
    }
    order = sorted(cells, key=lambda c: (-c[1], benchmark.DOMAINS.index(c[2])))
    results: dict[tuple[str, int, str], dict[str, dict]] = {cell: {} for cell in order}

    def run_visit(q, cap: int) -> dict:
        text = q["question"] if isinstance(q, dict) else q.question
        dom = q["domain"] if isinstance(q, dict) else q.domain
        return client.generate(text, dom, cap)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="visit") as pool:
        futs: dict[Future, tuple[tuple[str, int, str], object]] = {
            pool.submit(run_visit, q, cell[1]): (cell, q)
            for cell in order
            for q in by_dom[cell[2]]
        }
        for fut in as_completed(futs):
            (tier, cap, dom), q = futs[fut]
            qid = q["id"] if isinstance(q, dict) else q.id
            done = results[(tier, cap, dom)]
            done[qid] = {"id": qid, "domain": dom, "tier": tier, "cap": cap, **fut.result()}
            if len(done) == len(by_dom[dom]):
                ordered = [done[item["id"] if isinstance(item, dict) else item.id] for item in by_dom[dom]]
                cname = cell_name(tier, cap, dom)
                judge.write_cell(dest / "cells" / f"{cname}.jsonl.gz", ordered)
                print(f"collect-panel: {cname} complete ({len(ordered)} visits)", flush=True)


def _grade_cell_file(cell_path: Path, out_path: Path, labels: dict, judge_dir: Path) -> str:
    rows = judge.read_cell(cell_path)
    graded_rows = []
    for row in rows:
        label = labels[row["id"]]
        grade = benchmark.grade_answer(
            row["domain"],
            row.get("parse_status", "invalid"),
            row.get("answer"),
            label,
            judge_dir,
        )
        keep = {k: v for k, v in row.items() if k not in ("content", "answer", "output_token_ids")}
        graded_rows.append({**keep, **grade})
    judge.write_cell(out_path, graded_rows)
    return cell_path.name.removesuffix(".jsonl.gz")


def _grade_all(dest: Path, labels: dict, judge_dir: Path, cpus: int, expected_cells: list[str]) -> list[dict]:
    smoke = judge.score_code("print(sum(map(int, input().split())))", [{"input": "17 25\n", "output": "42\n"}], judge_dir)
    if not smoke.correct:
        raise RuntimeError(f"WASI judge smoke failed before grading: {smoke.diagnostic}")

    pending = [
        (dest / "cells" / f"{cname}.jsonl.gz", dest / "graded" / f"{cname}.jsonl.gz")
        for cname in expected_cells
        if (dest / "cells" / f"{cname}.jsonl.gz").is_file() and not (dest / "graded" / f"{cname}.jsonl.gz").is_file()
    ]
    if pending:
        print(f"collect-panel: grading {len(pending)} cell(s) on {cpus} CPUs...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, cpus), thread_name_prefix="grade") as pool:
            futs = [pool.submit(_grade_cell_file, src, dst, labels, judge_dir) for src, dst in pending]
            for fut in as_completed(futs):
                print(f"collect-panel: graded {fut.result()}", flush=True)

    all_rows: list[dict] = []
    for cname in expected_cells:
        gpath = dest / "graded" / f"{cname}.jsonl.gz"
        if gpath.is_file():
            all_rows.extend(judge.read_cell(gpath))
    return all_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=benchmark.SPLITS, default="dev")
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path(os.environ.get("ROUTING_PANEL_DIR", str(Path.home() / ".local/state/routing/stage2/panel"))),
    )
    parser.add_argument(
        "--judge-dir",
        type=Path,
        default=Path(os.environ.get("ROUTING_JUDGE_DIR", str(Path.home() / ".local/state/routing/stage1/judge"))),
    )
    parser.add_argument("--gate-weights", type=Path, default=Path(os.environ.get("ROUTING_GATE_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/gate")))
    parser.add_argument("--specialist-weights", type=Path, default=Path(os.environ.get("ROUTING_SPECIALIST_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/specialist")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("ROUTING_RUN_DIR", ".")))
    parser.add_argument("--tier", action="append", choices=physics.TIERS, help="tier(s) to collect (default: both)")
    parser.add_argument("--domain", action="append", choices=benchmark.DOMAINS, help="domain(s) to collect (default: all)")
    parser.add_argument("--caps", type=int, nargs="+", default=list(serving.CAPS))
    parser.add_argument("--workers", type=int, default=MAX_NUM_SEQS)
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--prior-cells-dir", action="append", default=[], type=Path, help="earlier artifact dir(s) to resume completed cells from")
    parser.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default="hardlink", help="how to reuse prior completed cells without GPFS duplication")
    parser.add_argument("--grade-only", action="store_true", help="CPU-only: skip GPU serving, grade resumed cells and write analysis.json")
    parser.add_argument("--grade-after", action="store_true", help="also run CPU grading after GPU collection (not recommended on GPU jobs)")
    parser.add_argument("--referral-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    args = parser.parse_args(argv)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _: (_ for _ in ()).throw(SystemExit(128 + s)))

    dest = args.out_dir.expanduser().resolve()
    (dest / "cells").mkdir(mode=0o700, parents=True, exist_ok=True)
    (dest / "graded").mkdir(mode=0o700, parents=True, exist_ok=True)

    panel_dir = args.panel_dir.expanduser().resolve()
    heldout = args.split == "heldout"
    questions, q_sha = _unpack(benchmark.load_questions(panel_dir, heldout=heldout))
    labels, l_sha = _unpack(benchmark.load_labels(panel_dir, heldout=heldout))
    manifest_path = panel_dir / "manifest.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None

    tiers = args.tier or list(physics.TIERS)
    domains = args.domain or list(benchmark.DOMAINS)
    expected_cells = [cell_name(t, c, d) for t in physics.TIERS for c in args.caps for d in benchmark.DOMAINS]

    plan = {
        "study": "routing-panel-collect",
        "split": args.split,
        "inputs_sha256": {"panel_manifest": manifest_sha, "questions": q_sha, "labels": l_sha},
        "caps": args.caps,
        "tiers": list(physics.TIERS),
        "domains": list(benchmark.DOMAINS),
        "questions_per_domain": {
            dom: sum((q["domain"] if isinstance(q, dict) else q.domain) == dom for q in questions)
            for dom in benchmark.DOMAINS
        },
        "cells": expected_cells,
    }
    _write_json(dest / "plan.json", plan)

    resumed = _resume_prior_cells(
        [p.expanduser().resolve() for p in args.prior_cells_dir], dest, questions, args.caps, args.link_mode
    )
    print(f"collect-panel: resumed {len(resumed)} completed cell(s) via {args.link_mode}", flush=True)

    if not args.grade_only:
        weights_map = {"gate": args.gate_weights.expanduser().resolve(), "specialist": args.specialist_weights.expanduser().resolve()}
        for tier in tiers:
            pending = [
                (tier, cap, dom)
                for cap in args.caps
                for dom in domains
                if not (dest / "cells" / f"{cell_name(tier, cap, dom)}.jsonl.gz").exists()
            ]
            if not pending:
                print(f"collect-panel: all requested {tier} cells already present", flush=True)
                continue
            prompt = serving.Prompt.load(weights_map[tier])
            with _managed_vllm(dest, tier, weights_map[tier], prompt, args.startup_timeout, args.workers) as client:
                _collect_tier(client, questions, pending, dest, args.workers)

    if args.grade_only or args.grade_after:
        missing_raw = [c for c in expected_cells if not (dest / "cells" / f"{c}.jsonl.gz").is_file()]
        if args.grade_only and missing_raw:
            raise SystemExit(f"collect-panel: --grade-only missing {len(missing_raw)} raw cell(s): {', '.join(missing_raw[:8])}")
        cpus = judge.usable_cpus()
        rows = _grade_all(dest, labels, args.judge_dir.expanduser().resolve(), cpus, expected_cells)
        if all((dest / "graded" / f"{c}.jsonl.gz").is_file() for c in expected_cells):
            q_map = {(q["id"] if isinstance(q, dict) else q.id): (q if isinstance(q, dict) else {"id": q.id, "domain": q.domain, "question": q.question}) for q in questions}
            summary = analysis.summarize_panel(
                rows,
                questions=q_map,
                referral_thresholds=tuple(args.referral_thresholds),
            )
            gate_fast = analysis.gate_check(rows, active_gate_caps=(0,))
            gate_all = analysis.gate_check(rows, active_gate_caps=None)
            summary["gate_check_fast_gate"] = gate_fast
            summary["gate_check_unrestricted"] = gate_all
            _write_json(dest / "analysis.json", summary)
            print(
                f"collect-panel: wrote analysis.json | fast-gate parse_fail={gate_fast.get('parse_failure_rate', float('nan')):.4f} "
                f"(passed={gate_fast.get('passed')}) | unrestricted parse_fail={gate_all.get('parse_failure_rate', float('nan')):.4f}",
                flush=True,
            )
    else:
        done_raw = sum((dest / "cells" / f"{c}.jsonl.gz").is_file() for c in expected_cells)
        print(f"collect-panel: GPU collection finished ({done_raw}/{len(expected_cells)} raw cells present). Grade locally with --grade-only.", flush=True)


if __name__ == "__main__":
    main()
