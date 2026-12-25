#!/usr/bin/env python3
"""V1 hardware/simulator verifier: closed-loop saturation capacity and open-loop T5 variance.

Closed-loop check verifies n* = min(B, u M / f) using exact E[Z^2] space-time footprints
against naive E[Z] mean-length planning. Open-loop Poisson check verifies T5 mean KV
occupancy (lambda * F, driven by E[Z^2]) and occupancy variance (lambda * F_2, driven by E[Z^3]).

Examples:
    # Offline simulator validation (CPU)
    python3 scripts/verify-capacity.py --backend sim --mode both \\
        --panel-run ~/.local/state/routing/stage2/dev-final \\
        --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \\
        --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \\
        --out /tmp/v1-sim.json

    # Live A100 hardware open-loop T5 variance run (Zenith 1xA100 low_priority)
    scripts/zenith-job.sh start -- scripts/verify-capacity.py --backend live --mode open-loop \\
        --panel-run /personal_fast_storage/routing-stage1/runs/.../artifacts \\
        --physics /personal_fast_storage/routing-stage1/runs/.../artifacts/physics.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import benchmark, judge, live, physics, policy, serving, simulation  # noqa: E402

DEFAULT_SETTINGS = ((8, 1.0), (8, 0.5), (16, 1.0), (32, 1.0))
DEFAULT_CAPS = (0, 512, 2048, 4096)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_graded_rows(panel_run: Path, tier: str, caps: list[int]) -> dict[int, list[dict]]:
    graded_dir = panel_run / "graded"
    raw_dir = panel_run / "cells"
    src_dir = graded_dir if graded_dir.is_dir() else raw_dir
    if not src_dir.is_dir():
        raise FileNotFoundError(f"neither graded/ nor cells/ found under {panel_run}")
    by_cap: dict[int, list[dict]] = {cap: [] for cap in caps}
    for cap in caps:
        for dom in benchmark.DOMAINS:
            cpath = src_dir / f"{tier}-cap{cap}-{dom}.jsonl.gz"
            if cpath.is_file():
                by_cap[cap].extend(judge.read_cell(cpath))
    return by_cap


def _closed_loop_predictions(
    tier_phys: physics.TierPhysics,
    rows_by_cap: dict[int, list[dict]],
    settings: list[tuple[int, float]],
) -> list[dict]:
    records = []
    for slots, pool_frac in settings:
        pool_mib = tier_phys.capacity_mib * pool_frac
        eff_pool_mib = pool_mib * tier_phys.memory_factor
        rate_b = tier_phys.rate(slots)
        for cap, rows in sorted(rows_by_cap.items()):
            if not rows:
                continue
            prompts = [int(r["prompt_tokens"]) for r in rows]
            outputs = [int(r.get("completion_tokens", r.get("tokens", 0))) for r in rows]
            vm = physics.VisitMoments.from_observations(tier_phys, prompts, outputs)
            s_val, f_val, f2_val = vm.footprints(rate_b, stall_concurrency=float(slots))
            mean_f_mib = f_val / max(s_val, 1e-12)
            # Naive mean-length memory footprint ignoring Var(Z) (E[Z]^2 instead of E[Z^2]).
            mean_p = float(np.mean(prompts))
            mean_z = float(np.mean(outputs))
            naive_f_mib = tier_phys.fixed_mib + tier_phys.gamma * (mean_p + 0.5 * mean_z)
            mem_limit = eff_pool_mib / max(mean_f_mib, 1e-12)
            naive_mem_limit = eff_pool_mib / max(naive_f_mib, 1e-12)
            records.append(
                {
                    "slots": slots,
                    "pool_fraction": pool_frac,
                    "pool_mib": pool_mib,
                    "effective_pool_mib": eff_pool_mib,
                    "cap": cap,
                    "n_obs": len(rows),
                    "S_seconds": s_val,
                    "F_mib_seconds": f_val,
                    "F2_mib2_seconds": f2_val,
                    "footprint_mib": mean_f_mib,
                    "naive_mean_length_footprint_mib": naive_f_mib,
                    "n_star_exact": min(float(slots), mem_limit),
                    "n_star_naive": min(float(slots), naive_mem_limit),
                    "binding_exact": "memory" if mem_limit < slots else "slots",
                    "binding_naive": "memory" if naive_mem_limit < slots else "slots",
                    "pool_per_slot_mib": eff_pool_mib / slots,
                }
            )
    return records


def _run_sim_open_loop_t5(
    gate_phys: physics.TierPhysics,
    spec_phys: physics.TierPhysics,
    rows_by_cap: dict[int, list[dict]],
    loads: list[float],
    count: int,
    seed: int,
) -> list[dict]:
    """Verify T5 occupancy mean (lambda * F) and variance (lambda * F2) in open-loop Poisson DES."""
    results = []
    # Unconstrained large pool so open-loop infinite-server T5 predictions can be checked cleanly.
    unconstrained_spec = physics.TierPhysics(
        name=spec_phys.name,
        gamma=spec_phys.gamma,
        capacity_mib=max(spec_phys.capacity_mib * 20.0, 1e6),
        setup_seconds=spec_phys.setup_seconds,
        prefill_rate=spec_phys.prefill_rate,
        fixed_mib=spec_phys.fixed_mib,
        block_tokens=spec_phys.block_tokens,
        max_num_seqs=max(spec_phys.max_num_seqs * 16, 256),
        rate_law=physics.StepLaw(step=1.0 / spec_phys.rate(1.0), slope=0.0),
        memory_factor=1.0,
    )
    tiers = (gate_phys, unconstrained_spec)
    for cap, rows in sorted(rows_by_cap.items()):
        if not rows:
            continue
        prompts = [int(r["prompt_tokens"]) for r in rows]
        outputs = [int(r.get("completion_tokens", r.get("tokens", 0))) for r in rows]
        vm = physics.VisitMoments.from_observations(unconstrained_spec, prompts, outputs)
        s_val, f_val, f2_val = vm.footprints(unconstrained_spec.rate(1.0), stall_concurrency=1.0)
        pol = policy.AlwaysSpecialistPolicy(cap=cap)
        for lam in loads:
            events = simulation.poisson_events(rows, lam, count, seed)
            reqs, stats = simulation.simulate_cluster(events, tiers, pol, replicas=1, serial_prefill_stall=False)
            pred_mean_kv = lam * f_val
            pred_var_kv = lam * f2_val
            emp_mean_kv = stats.get("specialist_mean_kv_mib", stats.get("mean_kv_mib"))
            emp_var_kv = stats.get("specialist_var_kv_mib", stats.get("var_kv_mib"))
            results.append(
                {
                    "cap": cap,
                    "arrival_rate": lam,
                    "requests": len(reqs),
                    "predicted_mean_kv_mib": pred_mean_kv,
                    "empirical_mean_kv_mib": emp_mean_kv,
                    "mean_rel_err": (abs(emp_mean_kv - pred_mean_kv) / pred_mean_kv) if (emp_mean_kv is not None and pred_mean_kv > 0) else None,
                    "predicted_var_kv_mib2": pred_var_kv,
                    "empirical_var_kv_mib2": emp_var_kv,
                    "var_rel_err": (abs(emp_var_kv - pred_var_kv) / pred_var_kv) if (emp_var_kv is not None and pred_var_kv > 0) else None,
                    "S_seconds": s_val,
                    "F_mib_seconds": f_val,
                    "F2_mib2_seconds": f2_val,
                    "sim_stats": stats,
                }
            )
    return results


def _render_markdown(report: dict) -> str:
    lines = ["# V1 Capacity & T5 Occupancy Variance Verification", ""]
    lines.append(f"- Backend: `{report['backend']}` | Mode: `{report['mode']}`")
    lines.append("")
    if report.get("closed_loop"):
        lines.append("## Closed-Loop Saturation Predictions (`n* = min(B, uM/f)`)")
        lines.append("")
        lines.append("| Slots | Pool Frac | Cap | Exact `f` (MiB) | Naive `f` (MiB) | `n*` Exact | `n*` Naive | Binding |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in report["closed_loop"]:
            lines.append(
                f"| {r['slots']} | {r['pool_fraction']:.2f} | {r['cap']} | {r['footprint_mib']:.2f} | "
                f"{r['naive_mean_length_footprint_mib']:.2f} | {r['n_star_exact']:.2f} | {r['n_star_naive']:.2f} | {r['binding_exact']} |"
            )
        lines.append("")
    if report.get("open_loop_t5"):
        lines.append("## Open-Loop Poisson T5 Occupancy Mean (`lambda*F`) & Variance (`lambda*F2`)")
        lines.append("")
        lines.append("| Cap | Rate `lambda` | Pred Mean KV | Emp Mean KV | Pred Var KV | Emp Var KV |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r in report["open_loop_t5"]:
            em = f"{r['empirical_mean_kv_mib']:.2f}" if r.get("empirical_mean_kv_mib") is not None else "n/a"
            ev = f"{r['empirical_var_kv_mib2']:.1f}" if r.get("empirical_var_kv_mib2") is not None else "n/a"
            lines.append(
                f"| {r['cap']} | {r['arrival_rate']:.4f} | {r['predicted_mean_kv_mib']:.2f} | {em} | "
                f"{r['predicted_var_kv_mib2']:.1f} | {ev} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("sim", "live"), default="sim")
    parser.add_argument("--mode", choices=("closed-loop", "open-loop", "both"), default="both")
    parser.add_argument("--panel-run", type=Path, required=True, help="directory holding graded/ (or cells/) JSONL.gz files")
    parser.add_argument("--physics", type=Path, required=True, help="physics.json from probe-physics.py")
    parser.add_argument("--capacity", type=Path, default=None, help="optional capacity aggregate.json for StepLaw and u")
    parser.add_argument("--tier", choices=physics.TIERS, default="specialist")
    parser.add_argument("--caps", type=int, nargs="+", default=list(DEFAULT_CAPS))
    parser.add_argument("--setting", action="append", nargs=2, metavar=("SLOTS", "POOL_FRAC"), help="closed-loop (slots, pool_fraction) pair")
    parser.add_argument("--loads", type=float, nargs="+", default=[0.05, 0.15, 0.30], help="open-loop Poisson arrival rates (req/s)")
    parser.add_argument("--requests", type=int, default=400, help="arrivals per open-loop T5 cell")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=Path(os.environ.get("ROUTING_SPECIALIST_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/specialist")))
    parser.add_argument("--panel-dir", type=Path, default=Path(os.environ.get("ROUTING_PANEL_DIR", str(Path.home() / ".local/state/routing/stage2/panel"))))
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--out", type=Path, default=None, help="JSON output path (default: $ROUTING_RUN_DIR/v1-capacity.json or stdout)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="optional Markdown summary table path")
    args = parser.parse_args(argv)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _: (_ for _ in ()).throw(SystemExit(128 + s)))

    probe = json.loads(args.physics.expanduser().resolve().read_text(encoding="utf-8"))
    cap_agg = json.loads(args.capacity.expanduser().resolve().read_text(encoding="utf-8")) if args.capacity else None

    gate_phys = physics.TierPhysics.from_probe(probe["tiers"]["gate"])
    spec_phys = physics.TierPhysics.from_probe(probe["tiers"]["specialist"], capacity_aggregate=cap_agg)
    target_phys = spec_phys if args.tier == "specialist" else gate_phys

    rows_by_cap = _load_graded_rows(args.panel_run.expanduser().resolve(), args.tier, args.caps)
    settings = [(int(s), float(p)) for s, p in args.setting] if args.setting else list(DEFAULT_SETTINGS)

    report: dict = {
        "study": "v1-capacity-and-t5",
        "backend": args.backend,
        "mode": args.mode,
        "tier": args.tier,
        "caps": args.caps,
    }

    if args.mode in ("closed-loop", "both"):
        report["closed_loop"] = _closed_loop_predictions(target_phys, rows_by_cap, settings)

    if args.mode in ("open-loop", "both"):
        if args.backend == "sim":
            report["open_loop_t5"] = _run_sim_open_loop_t5(gate_phys, spec_phys, rows_by_cap, args.loads, args.requests, args.seed)
        else:
            out_dir = Path(os.environ.get("ROUTING_RUN_DIR", ".")).expanduser().resolve()
            out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            weights = args.weights.expanduser().resolve()
            prompt = serving.Prompt.load(weights)
            q_loaded = benchmark.load_questions(args.panel_dir.expanduser().resolve(), heldout=False)
            questions = q_loaded[0] if isinstance(q_loaded, tuple) else q_loaded
            with serving.managed_servers(
                out_dir,
                {args.tier: weights},
                ports={args.tier: args.port},
                scheduler_cls="triage.physics.EventObserverScheduler",
            ) as clients:
                report["open_loop_t5"] = live.run_v1_occupancy_variance(
                    questions=questions,
                    client=clients[args.tier],
                    port=args.port,
                    tier_physics=target_phys,
                    caps=args.caps,
                    loads=args.loads,
                    requests=args.requests,
                    seed=args.seed,
                    timeout=args.timeout,
                    out_dir=out_dir,
                )

    out_path = args.out
    if out_path is None and os.environ.get("ROUTING_RUN_DIR"):
        out_path = Path(os.environ["ROUTING_RUN_DIR"]) / "v1-capacity.json"
    if out_path is not None:
        _write_json(out_path.expanduser().resolve(), report)
        print(f"verify-capacity: wrote {out_path.expanduser().resolve()}", flush=True)
    else:
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False, allow_nan=False)
        sys.stdout.write("\n")

    if args.markdown_out is not None:
        md = _render_markdown(report)
        md_path = args.markdown_out.expanduser().resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"verify-capacity: wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
