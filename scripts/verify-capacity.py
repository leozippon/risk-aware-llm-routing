#!/usr/bin/env python3
"""V1 hardware/simulator verifier: closed-loop saturation capacity and open-loop T5 variance.

Closed-loop check verifies n* = min(B, u M / f) using exact E[Z^2] space-time footprints
against naive E[Z] mean-length planning. Open-loop Poisson check verifies T5 mean KV
occupancy (lambda * F, driven by E[Z^2]) and occupancy variance (lambda * F_2, driven by E[Z^3])
via `triage.live.run_v1_occupancy_variance`.

Examples:
    # Offline simulator validation (CPU)
    python3 scripts/verify-capacity.py --backend sim --mode both \
        --panel-run ~/.local/state/routing/stage2/dev-final \
        --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
        --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
        --out /tmp/v1-sim.json --markdown-out /tmp/v1-sim.md

    # Live A100 hardware open-loop T5 variance run (Zenith 1xA100 low_priority)
    scripts/zenith-job.sh start -- scripts/verify-capacity.py --backend live --mode open-loop \
        --panel-run /personal_fast_storage/routing-stage1/runs/.../artifacts \
        --physics /personal_fast_storage/routing-stage1/runs/.../artifacts/physics.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import sys
from pathlib import Path
from statistics import fmean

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


def _wrap_single_tier_rows(rows: list[dict], cap: int) -> list[dict]:
    cap_key = str(cap)
    return [
        {
            "id": str(r["id"]),
            "domain": str(r["domain"]),
            "question": str(r.get("question", r["id"])),
            "gate": {cap_key: {**r, "correct": bool(r.get("correct", True))}},
            "specialist": {cap_key: {**r, "correct": bool(r.get("correct", True))}},
        }
        for r in rows
    ]


def _run_sim_open_loop_t5(
    gate_phys: physics.TierPhysics,
    target_phys: physics.TierPhysics,
    tier_name: str,
    rows_by_cap: dict[int, list[dict]],
    loads: list[float],
    count: int,
    seed: int,
) -> list[dict]:
    """Verify T5 occupancy mean (lambda * F) and variance (lambda * F_2) in open-loop Poisson DES."""
    results = []
    obs_rate = target_phys.rate(1.0)
    unconstrained = physics.TierPhysics(
        name=target_phys.name,
        gamma=target_phys.gamma,
        capacity_mib=max(target_phys.capacity_mib * 40.0, 1e6),
        setup_seconds=target_phys.setup_seconds,
        prefill_rate=target_phys.prefill_rate,
        fixed_mib=target_phys.fixed_mib,
        block_tokens=target_phys.block_tokens,
        max_num_seqs=max(target_phys.max_num_seqs * 32, 512),
        rate_law=physics.StepLaw(step=1.0 / obs_rate, slope=0.0),
        memory_factor=1.0,
    )
    tiers = (unconstrained, gate_phys) if tier_name == "gate" else (gate_phys, unconstrained)
    for cap, rows in sorted(rows_by_cap.items()):
        if not rows:
            continue
        pop_prompts = [int(r["prompt_tokens"]) for r in rows]
        pop_outputs = [int(r.get("completion_tokens", r.get("tokens", 0))) for r in rows]
        vm_pop = physics.VisitMoments.from_observations(unconstrained, pop_prompts, pop_outputs)
        s_val, f_val, f2_val = vm_pop.footprints(obs_rate, stall_concurrency=1.0)
        paired_rows = _wrap_single_tier_rows(rows, cap)
        pol: policy.RoutingPolicy = (
            policy.AlwaysGatePolicy(cap=cap) if tier_name == "gate" else policy.AlwaysSpecialistPolicy(cap=cap)
        )
        for lam in loads:
            events = simulation.poisson_events(paired_rows, lam, count, seed)
            reqs, stats = simulation.simulate_cluster(
                events,
                tiers,
                pol,
                replicas=1,
                serial_prefill_stall=False,
                record_occupancy=True,
            )
            timeline = stats["tiers"][tier_name]["occupancy_timeline"]
            end_sec = float(events[-1][0])
            warmup_sec = min(0.20 * end_sec, max(5.0 * s_val, 5.0))
            win_events = [row for ts, row in events if warmup_sec <= ts <= end_sec]
            if len(win_events) >= 10 and end_sec > warmup_sec:
                eff_lam = len(win_events) / (end_sec - warmup_sec)
                win_prompts = [int(r["specialist"][str(cap)]["prompt_tokens"]) for r in win_events]
                win_outputs = [
                    int(r["specialist"][str(cap)].get("completion_tokens", r["specialist"][str(cap)].get("tokens", 0)))
                    for r in win_events
                ]
            else:
                eff_lam = lam
                win_prompts, win_outputs = pop_prompts, pop_outputs

            v1 = live.run_v1_occupancy_variance(
                timeline,
                arrival_rate=eff_lam,
                tier=unconstrained,
                prompts=win_prompts,
                outputs=win_outputs,
                observed_decode_rate=obs_rate,
                warmup_seconds=warmup_sec,
                end_seconds=end_sec,
            )
            emp_mean_kv = v1["empirical"]["mean_kv_mib"]
            emp_var_kv = v1["empirical"]["var_kv_mib2"]
            pred_mean_kv = v1["predicted_t5"]["mean_kv_mib"]
            pred_var_kv = v1["predicted_t5"]["var_kv_mib2"]
            results.append(
                {
                    "cap": cap,
                    "offered_arrival_rate": lam,
                    "window_arrival_rate": eff_lam,
                    "requests": len(reqs),
                    "window_seconds": v1["window_seconds"],
                    "predicted_mean_kv_mib": pred_mean_kv,
                    "population_predicted_mean_kv_mib": lam * f_val,
                    "empirical_mean_kv_mib": emp_mean_kv,
                    "mean_rel_err": v1["relative_error"]["mean_kv"],
                    "predicted_var_kv_mib2": pred_var_kv,
                    "population_predicted_var_kv_mib2": lam * f2_val,
                    "mean_only_predicted_var_kv_mib2": v1["predicted_mean_length_only"]["var_kv_mib2"],
                    "empirical_var_kv_mib2": emp_var_kv,
                    "var_rel_err": v1["relative_error"]["var_kv"],
                    "closer_than_mean_only": v1["closer_than_mean_only"],
                    "verdict": v1["verdict"],
                    "S_seconds": s_val,
                    "F_mib_seconds": f_val,
                    "F2_mib2_seconds": f2_val,
                }
            )
    return results


def _run_live_open_loop_t5(
    questions: list[dict],
    target_phys: physics.TierPhysics,
    tier_name: str,
    weights: Path,
    port: int,
    caps: list[int],
    loads: list[float],
    count: int,
    seed: int,
    timeout: float,
    out_dir: Path,
) -> list[dict]:
    """Execute live single-GPU open-loop Poisson T5 occupancy mean and variance verification."""
    tier_idx = physics.GATE if tier_name == "gate" else physics.SPECIALIST
    dummy_port = port + 1 if port < 65530 else port - 1
    log_path = out_dir / f"{tier_name}.v1.server.log"
    log_path.unlink(missing_ok=True)
    events_path = out_dir / f"{tier_name}.v1.scheduler.jsonl"
    events_path.unlink(missing_ok=True)

    spec = {
        "tier": tier_name,
        "weights": weights,
        "port": port,
        "device": os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
        "log_path": log_path,
        "max_num_seqs": max(target_phys.max_num_seqs, 32),
        "kv_cache_bytes": round(target_phys.capacity_mib * physics.MIB),
        "scheduler_cls": "triage.physics.EventObserverScheduler",
        "extra_env": {
            physics.SCHEDULER_EVENTS_ENV: str(events_path),
            "PYTHONPATH": str(ROOT / "src"),
        },
    }

    q_objs = [
        q
        if isinstance(q, benchmark.Question)
        else benchmark.Question(id=str(q["id"]), domain=str(q["domain"]), question=str(q["question"]))
        for q in questions
    ]
    results = []
    with serving.managed_servers([spec]) as (clients_tup, check_alive):
        active_client = clients_tup[0]
        clients_pair = (active_client, active_client)
        ports_pair = (port, dummy_port) if tier_idx == physics.GATE else (dummy_port, port)

        def scrape_one(p: int) -> serving.MetricsSample:
            if p == port:
                return serving.scrape_metrics(port)
            return serving.MetricsSample(running=0, waiting=0, kv_fraction=0.0, preemptions=0, generation_tokens_total=0.0)

        def healthy_one(p: int) -> bool:
            return serving.healthy(port) if p == port else True

        for cap in caps:
            pol: policy.RoutingPolicy = (
                policy.AlwaysGatePolicy(cap=cap) if tier_idx == physics.GATE else policy.AlwaysSpecialistPolicy(cap=cap)
            )
            for lam in loads:
                rng_arr = random.Random(f"v1-arr:{cap}:{lam}:{seed}")
                rng_q = random.Random(f"v1-q:{cap}:{lam}:{seed}")
                now = 0.0
                live_events: list[tuple[float, benchmark.Question]] = []
                for _ in range(count):
                    now += rng_arr.expovariate(lam)
                    live_events.append((now, rng_q.choice(q_objs)))
                cell_timeout = max(timeout, now + 600.0)
                measured = asyncio.run(
                    live.run_open_loop_policy(
                        live_events,
                        pol,
                        clients_pair,
                        ports_pair,
                        timeout=cell_timeout,
                        interval=0.05,
                        check_servers=check_alive,
                        scrape_fn=scrape_one,
                        healthy_fn=healthy_one,
                    )
                )
                timeline = [
                    (
                        float(s["t"]),
                        int(s["state"][tier_idx][0]),
                        float(s["state"][tier_idx][2]) * target_phys.capacity_mib,
                    )
                    for s in measured["metrics"]
                ]
                end_sec = float(live_events[-1][0])
                completed = [
                    r for r in measured["requests"] if r.get("status") == "completed" and r.get("hops")
                ]
                prompts = [int(r["hops"][-1]["prompt_tokens"]) for r in completed]
                outputs = [int(r["hops"][-1]["completion_tokens"]) for r in completed]
                stream_rates = [
                    int(r["hops"][-1]["completion_tokens"])
                    / max(1e-3, float(r["hops"][-1]["seconds"]) - target_phys.prefill_seconds(int(r["hops"][-1]["prompt_tokens"])))
                    for r in completed
                    if int(r["hops"][-1]["completion_tokens"]) > 0
                ]
                obs_rate = fmean(stream_rates) if stream_rates else target_phys.rate(1.0)
                warmup_sec = min(0.20 * end_sec, 30.0)
                win_reqs = [r for r in completed if warmup_sec <= float(r["arrival"]) <= end_sec]
                eff_lam = len(win_reqs) / max(1e-3, end_sec - warmup_sec) if len(win_reqs) >= 5 else lam
                v1 = live.run_v1_occupancy_variance(
                    timeline,
                    arrival_rate=eff_lam,
                    tier=target_phys,
                    prompts=prompts,
                    outputs=outputs,
                    observed_decode_rate=obs_rate,
                    warmup_seconds=warmup_sec,
                    end_seconds=end_sec,
                )
                results.append(
                    {
                        "cap": cap,
                        "offered_arrival_rate": lam,
                        "window_arrival_rate": eff_lam,
                        "requests": len(completed),
                        "window_seconds": v1["window_seconds"],
                        "observed_decode_rate": obs_rate,
                        "predicted_mean_kv_mib": v1["predicted_t5"]["mean_kv_mib"],
                        "empirical_mean_kv_mib": v1["empirical"]["mean_kv_mib"],
                        "mean_rel_err": v1["relative_error"]["mean_kv"],
                        "predicted_var_kv_mib2": v1["predicted_t5"]["var_kv_mib2"],
                        "mean_only_predicted_var_kv_mib2": v1["predicted_mean_length_only"]["var_kv_mib2"],
                        "empirical_var_kv_mib2": v1["empirical"]["var_kv_mib2"],
                        "var_rel_err": v1["relative_error"]["var_kv"],
                        "closer_than_mean_only": v1["closer_than_mean_only"],
                        "verdict": v1["verdict"],
                    }
                )
    return results


def _render_markdown(report: dict) -> str:
    lines = ["# V1 Capacity and T5 Occupancy Variance Verification", ""]
    lines.append(f"- Backend: `{report['backend']}` | Mode: `{report['mode']}` | Tier: `{report['tier']}`")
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
        lines.append("## Open-Loop Poisson T5 Occupancy Mean (`lambda*F`) and Variance (`lambda*F2`)")
        lines.append("")
        lines.append(
            "| Cap | Rate | Pred Mean KV | Emp Mean KV | Mean Err | Pred Var (`E[Z^3]`) | Naive Var (`E[Z]^3`) | Emp Var KV | Var Err | Verdict |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in report["open_loop_t5"]:
            em = f"{r['empirical_mean_kv_mib']:.2f}" if r.get("empirical_mean_kv_mib") is not None else "n/a"
            ev = f"{r['empirical_var_kv_mib2']:.1f}" if r.get("empirical_var_kv_mib2") is not None else "n/a"
            nv = f"{r['mean_only_predicted_var_kv_mib2']:.1f}" if r.get("mean_only_predicted_var_kv_mib2") is not None else "n/a"
            me = f"{100.0 * r['mean_rel_err']:.1f}%" if r.get("mean_rel_err") is not None else "n/a"
            ve = f"{100.0 * r['var_rel_err']:.1f}%" if r.get("var_rel_err") is not None else "n/a"
            rate_val = r.get("window_arrival_rate", r.get("offered_arrival_rate", 0.0))
            lines.append(
                f"| {r['cap']} | {rate_val:.4f} | {r['predicted_mean_kv_mib']:.2f} | {em} | {me} | "
                f"{r['predicted_var_kv_mib2']:.1f} | {nv} | {ev} | {ve} | `{r.get('verdict', 'n/a')}` |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("sim", "live"), default="sim")
    parser.add_argument("--mode", choices=("closed-loop", "open-loop", "both"), default="both")
    parser.add_argument("--panel-run", type=Path, default=None, help="directory holding graded/ (or cells/) JSONL.gz files")
    parser.add_argument("--physics", type=Path, required=True, help="physics.json from probe-physics.py")
    parser.add_argument("--capacity", type=Path, default=None, help="optional capacity aggregate.json for StepLaw and u")
    parser.add_argument("--tier", choices=physics.TIERS, default="specialist")
    parser.add_argument("--caps", type=int, nargs="+", default=list(DEFAULT_CAPS))
    parser.add_argument("--setting", action="append", nargs=2, metavar=("SLOTS", "POOL_FRAC"), help="closed-loop (slots, pool_fraction) pair")
    parser.add_argument("--loads", type=float, nargs="+", default=[0.05, 0.15, 0.30], help="open-loop Poisson arrival rates (req/s)")
    parser.add_argument("--requests", type=int, default=2000, help="arrivals per open-loop T5 cell")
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

    gate_phys, spec_phys = physics.tiers_from_probe(probe, capacity_aggregate=cap_agg)
    target_phys = spec_phys if args.tier == "specialist" else gate_phys
    settings = [(int(s), float(p)) for s, p in args.setting] if args.setting else list(DEFAULT_SETTINGS)

    report: dict = {
        "study": "v1-capacity-and-t5",
        "backend": args.backend,
        "mode": args.mode,
        "tier": args.tier,
        "caps": args.caps,
    }

    rows_by_cap: dict[int, list[dict]] = {}
    if args.mode in ("closed-loop", "both") or args.backend == "sim":
        if args.panel_run is None:
            parser.error("--panel-run is required for closed-loop predictions and --backend sim")
        rows_by_cap = _load_graded_rows(args.panel_run.expanduser().resolve(), args.tier, args.caps)

    if args.mode in ("closed-loop", "both"):
        report["closed_loop"] = _closed_loop_predictions(target_phys, rows_by_cap, settings)

    if args.mode in ("open-loop", "both"):
        if args.backend == "sim":
            report["open_loop_t5"] = _run_sim_open_loop_t5(
                gate_phys, target_phys, args.tier, rows_by_cap, args.loads, args.requests, args.seed
            )
        else:
            out_dir = Path(os.environ.get("ROUTING_RUN_DIR", ".")).expanduser().resolve()
            out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            weights = args.weights.expanduser().resolve()
            q_loaded = benchmark.load_questions(args.panel_dir.expanduser().resolve(), heldout=False)
            questions = q_loaded[0] if isinstance(q_loaded, tuple) else q_loaded
            report["open_loop_t5"] = _run_live_open_loop_t5(
                questions=questions,
                target_phys=target_phys,
                tier_name=args.tier,
                weights=weights,
                port=args.port,
                caps=args.caps,
                loads=args.loads,
                count=args.requests,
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
