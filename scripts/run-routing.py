#!/usr/bin/env python3
"""Unified V2/V3 policy benchmark runner (`--mode sim|live`) with multi-replica & burst support.

Supports all contracted policies (`primal-dual`, `two-price`, `slot-only`, `static-randomized`,
`static-cascade`, `always-specialist`, `always-gate`, `jsq`, `least-kv`) plus the clairvoyant
T1 fluid upper bound, stationary loads and non-stationary burst schedules, and zero-ML prompt
partitions (`blind`, `geometry`, `domain`, `domain_length`).

Examples:
    # Local multi-replica DES benchmark (CPU)
    python3 scripts/run-routing.py --mode sim \\
        --panel-run ~/.local/state/routing/stage2/dev-final \\
        --panel-dir ~/.local/state/routing/stage2/panel \\
        --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \\
        --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \\
        --replicas 1 4 16 64 --loads 0.10 0.25 0.50 \\
        --out /tmp/v3-sim.json --markdown-out /tmp/v3-sim.md

    # Live 2xA100 Zenith benchmark (auto-allocates 2 GPUs via zenith-job.sh)
    scripts/zenith-job.sh start -- scripts/run-routing.py --mode live \\
        --panel-run /personal_fast_storage/routing-stage1/runs/.../artifacts \\
        --physics /personal_fast_storage/routing-stage1/runs/.../artifacts/physics.json \\
        --loads 0.20 0.45 --requests 256
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import analysis, benchmark, fluid, judge, live, physics, policy, serving, simulation  # noqa: E402

ALL_POLICIES = (
    "primal-dual",
    "two-price",
    "slot-only",
    "static-randomized",
    "static-cascade",
    "always-specialist",
    "always-gate",
    "jsq",
    "least-kv",
)


def _to_jsonable(obj):
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


class _TimedPolicy:
    """Transparent wrapper measuring O(1) decision latency in microseconds."""

    def __init__(self, inner: policy.RoutingPolicy):
        self._inner = inner
        self.name = inner.name
        self.decision_us: list[float] = []

    def decide(self, question: benchmark.Question, snapshot: policy.ClusterSnapshot) -> policy.Decision:
        t0 = perf_counter()
        dec = self._inner.decide(question, snapshot)
        self.decision_us.append((perf_counter() - t0) * 1e6)
        return dec

    def observe_telemetry(self, snapshot: policy.ClusterSnapshot) -> None:
        self._inner.observe_telemetry(snapshot)


def _parse_burst_schedule(raw: str) -> list[tuple[float, float]]:
    """Parse 'rate1:dur1,rate2:dur2,...' into [(rate_per_sec, duration_sec), ...]."""
    out: list[tuple[float, float]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        rate_s, dur_s = part.split(":")
        rate, dur = float(rate_s), float(dur_s)
        if rate <= 0 or dur <= 0:
            raise ValueError(f"burst schedule requires positive rate:duration pairs, got {part!r}")
        out.append((rate, dur))
    if not out:
        raise ValueError("empty burst schedule")
    return out


def _load_rows_and_questions(panel_run: Path, panel_dir: Path, split: str) -> tuple[list[dict], dict[str, dict]]:
    graded_dir = panel_run / "graded"
    if not graded_dir.is_dir():
        raise FileNotFoundError(f"missing graded/ directory under {panel_run}")
    rows = [row for path in sorted(graded_dir.glob("*.jsonl.gz")) for row in judge.read_cell(path)]
    if not rows:
        raise ValueError(f"no graded cells found under {graded_dir}")
    loaded = benchmark.load_questions(panel_dir, heldout=(split == "heldout"))
    qlist = loaded[0] if isinstance(loaded, tuple) else loaded
    qmap = {
        (q["id"] if isinstance(q, dict) else q.id): (
            q if isinstance(q, dict) else {"id": q.id, "domain": q.domain, "question": q.question}
        )
        for q in qlist
    }
    return rows, qmap


def _make_policy(
    name: str,
    inst: fluid.Instance,
    tiers: tuple[physics.TierPhysics, physics.TierPhysics],
    part_spec: benchmark.PartitionSpec,
    *,
    load: float,
    replicas: int,
    seed: int,
    z_margin: float,
    warm_start: bool,
) -> policy.RoutingPolicy:
    if name == "primal-dual":
        return policy.PrimalDualPolicy(
            inst,
            tiers,
            part_spec,
            replicas=replicas,
            z_risk=z_margin,
            warm_start_load=load if warm_start else None,
        )
    if name == "two-price":
        return policy.TwoPriceIndexPolicy(inst, tiers, part_spec, load=load, replicas=replicas, z=z_margin)
    if name == "slot-only":
        return policy.SlotPriceOnlyPolicy(inst, tiers, part_spec, load=load, replicas=replicas)
    if name == "static-randomized":
        return policy.StaticRandomizedPolicy(inst, part_spec, load=load, replicas=replicas, z=z_margin, seed=seed)
    if name == "static-cascade":
        return policy.StaticCascadePolicy(gate_cap=0, specialist_cap=4096, referral_threshold=0.5)
    if name == "always-specialist":
        return policy.AlwaysSpecialistPolicy(cap=4096)
    if name == "always-gate":
        return policy.AlwaysGatePolicy(cap=0)
    if name == "jsq":
        return policy.JoinShortestQueuePolicy(gate_cap=0, specialist_cap=4096)
    if name == "least-kv":
        return policy.LeastKVPolicy(gate_cap=0, specialist_cap=4096)
    raise ValueError(f"unknown policy: {name}")


def _cvar(values: np.ndarray, alpha: float = 0.95) -> float:
    if values.size == 0:
        return 0.0
    q = float(np.quantile(values, alpha))
    tail = values[values >= q]
    return float(np.mean(tail)) if tail.size else q


def _summarize_requests(
    reqs: list[simulation.SimulatedRequest],
    stats: dict,
    decision_us: list[float],
    *,
    slo_seconds: float,
    ci_blocks: int,
) -> dict:
    served = [r for r in reqs if not r.declined]
    delays = np.array([r.delay for r in served], dtype=float)
    ttfts = np.array([r.ttft for r in served], dtype=float)
    net_vals = [float(r.net_value) for r in reqs]
    accs = [float(r.quality) for r in reqs]
    goodput_flags = [1.0 if (not r.declined and r.delay <= slo_seconds and r.quality > 0.5) else 0.0 for r in reqs]
    dec_arr = np.array(decision_us, dtype=float) if decision_us else np.array([0.0])

    return {
        "requests": len(reqs),
        "served": len(served),
        "declined": len(reqs) - len(served),
        "decline_share": (len(reqs) - len(served)) / max(1, len(reqs)),
        "referred_share": sum(1 for r in served if r.referred) / max(1, len(reqs)),
        "welfare_mean": float(np.mean(net_vals)) if net_vals else 0.0,
        "welfare_ci": _to_jsonable(simulation.batch_means_ci(net_vals, blocks=min(ci_blocks, max(2, len(net_vals) // 4)))) if len(net_vals) >= 8 else None,
        "accuracy_mean": float(np.mean(accs)) if accs else 0.0,
        "delay_mean_s": float(np.mean(delays)) if delays.size else 0.0,
        "delay_p95_s": float(np.quantile(delays, 0.95)) if delays.size else 0.0,
        "delay_p99_s": float(np.quantile(delays, 0.99)) if delays.size else 0.0,
        "delay_cvar95_s": _cvar(delays, 0.95),
        "ttft_mean_s": float(np.mean(ttfts)) if ttfts.size else 0.0,
        "ttft_p95_s": float(np.quantile(ttfts, 0.95)) if ttfts.size else 0.0,
        "tpot_mean_s": stats.get("tpot_mean_s"),
        "kv_preemptions": stats.get("preemptions", stats.get("kv_preemptions", 0)),
        "slo_seconds": slo_seconds,
        "slo_goodput": float(np.mean(goodput_flags)) if goodput_flags else 0.0,
        "decision_latency_mean_us": float(np.mean(dec_arr)),
        "decision_latency_p99_us": float(np.quantile(dec_arr, 0.99)),
        "raw_stats": _to_jsonable(stats),
    }


def _render_markdown(report: dict) -> str:
    lines = [f"# V3 Routing Policy Benchmark (`mode={report['mode']}`)", ""]
    lines.append(
        f"- Split: `{report['split']}` | Partition: `{report['partition']}` | "
        f"Gate cap: `{report['gate_max_cap']}` | Delay cost `c={report['delay_cost']}` | SLO: `{report['slo_seconds']}s`"
    )
    lines.append("")
    lines.append(
        "| Regime | Replicas | Policy | Welfare | Fluid UB | Acc | Mean Lat (s) | P95 (s) | P99 (s) | CVaR95 (s) | Preempt | Decline | Goodput | Dec (us) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell in report["cells"]:
        ub = cell.get("clairvoyant_upper_bound")
        ub_s = f"{ub:.4f}" if isinstance(ub, (int, float)) else "n/a"
        for pname, m in cell["policies"].items():
            lines.append(
                f"| {cell['regime']} | {cell['replicas']} | `{pname}` | {m['welfare_mean']:.4f} | {ub_s} | "
                f"{m['accuracy_mean']:.3f} | {m['delay_mean_s']:.2f} | {m['delay_p95_s']:.2f} | "
                f"{m['delay_p99_s']:.2f} | {m['delay_cvar95_s']:.2f} | {m['kv_preemptions']} | "
                f"{100.0 * m['decline_share']:.1f}% | {m['slo_goodput']:.3f} | {m['decision_latency_mean_us']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("sim", "live"), default="sim")
    parser.add_argument("--panel-run", type=Path, required=True, help="graded panel directory (dev or heldout)")
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path(os.environ.get("ROUTING_PANEL_DIR", str(Path.home() / ".local/state/routing/stage2/panel"))),
    )
    parser.add_argument("--physics", type=Path, required=True, help="physics.json from probe-physics.py")
    parser.add_argument("--capacity", type=Path, default=None, help="optional capacity aggregate.json")
    parser.add_argument("--split", choices=benchmark.SPLITS, default="dev")
    parser.add_argument("--partition", choices=benchmark.PARTITION_SCHEMES, default="geometry")
    parser.add_argument("--gate-max-cap", default="0", help="fast-gate cap (default: 0) or 'none' for unrestricted")
    parser.add_argument("--specialist-slots", type=int, default=8)
    parser.add_argument("--pool-fraction", type=float, default=1.0)
    parser.add_argument("--delay-cost", type=float, default=0.005)
    parser.add_argument("--fallback-value", type=float, default=0.0)
    parser.add_argument("--slo-seconds", type=float, default=30.0)
    parser.add_argument("--z-margin", type=float, default=1.5)
    parser.add_argument("--primal-dual-warm-start", action="store_true", help="warm-start PrimalDualPolicy at fluid prices (default: prior-free)")
    parser.add_argument("--referral-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--replicas", type=int, nargs="+", default=[1])
    parser.add_argument("--loads", type=float, nargs="+", default=[0.15, 0.35, 0.65], help="stationary arrival rates per replica (req/s)")
    parser.add_argument("--burst-schedule", default=None, help="non-stationary burst schedule 'r1:d1,r2:d2,...' per replica")
    parser.add_argument("--requests", type=int, default=512, help="arrivals per stationary cell")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ci-blocks", type=int, default=20)
    parser.add_argument("--policies", nargs="+", choices=ALL_POLICIES, default=list(ALL_POLICIES))
    parser.add_argument("--no-prefill-stall", action="store_true", help="disable serial prefill stall interference in DES")
    # Live 2xA100 options
    parser.add_argument("--gate-weights", type=Path, default=Path(os.environ.get("ROUTING_GATE_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/gate")))
    parser.add_argument("--specialist-weights", type=Path, default=Path(os.environ.get("ROUTING_SPECIALIST_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/specialist")))
    parser.add_argument("--gate-port", type=int, default=8001)
    parser.add_argument("--specialist-port", type=int, default=8002)
    parser.add_argument("--live-timeout", type=float, default=3600.0)
    parser.add_argument("--v2-plateau-check", action="store_true", help="also run live.run_v2_plateau_check in live mode")
    parser.add_argument("--out", type=Path, default=None, help="JSON output path (default: $ROUTING_RUN_DIR/routing-benchmark.json or stdout)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="optional Markdown summary table path")
    args = parser.parse_args(argv)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _: (_ for _ in ()).throw(SystemExit(128 + s)))

    gate_max_cap = None if args.gate_max_cap.lower() in ("none", "unrestricted", "all") else int(args.gate_max_cap)
    rows, qmap = _load_rows_and_questions(args.panel_run.expanduser().resolve(), args.panel_dir.expanduser().resolve(), args.split)
    probe = json.loads(args.physics.expanduser().resolve().read_text(encoding="utf-8"))
    cap_agg = json.loads(args.capacity.expanduser().resolve().read_text(encoding="utf-8")) if args.capacity else None

    tiers = (
        physics.TierPhysics.from_probe(probe["tiers"]["gate"], pool_fraction=args.pool_fraction),
        physics.TierPhysics.from_probe(
            probe["tiers"]["specialist"],
            capacity_aggregate=cap_agg,
            max_num_seqs=args.specialist_slots,
            pool_fraction=args.pool_fraction,
        ),
    )
    part_spec = benchmark.fit_partition(args.partition, rows)
    summary = analysis.summarize_panel(
        rows,
        questions=qmap,
        partition=part_spec,
        tiers=tiers,
        referral_thresholds=tuple(args.referral_thresholds),
    )
    inst = fluid.build_instance(
        summary,
        tiers,
        gate_max_cap=gate_max_cap,
        bound_mode=False,
        delay_cost=args.delay_cost,
        fallback_value=args.fallback_value,
    )
    bound_inst = fluid.build_instance(
        summary,
        tiers,
        gate_max_cap=gate_max_cap,
        bound_mode=True,
        delay_cost=args.delay_cost,
        fallback_value=args.fallback_value,
    )

    regimes: list[tuple[str, float, list[tuple[float, float]] | None]] = [
        (f"stationary-{rho:g}", rho, None) for rho in args.loads
    ]
    if args.burst_schedule:
        sched = _parse_burst_schedule(args.burst_schedule)
        mean_rate = sum(r * d for r, d in sched) / sum(d for _, d in sched)
        regimes.append((f"burst-{args.burst_schedule}", mean_rate, sched))

    cells = []
    if args.mode == "sim":
        for n_rep in args.replicas:
            for regime_name, rho, sched in regimes:
                if sched is None:
                    events = simulation.poisson_events(rows, rho * n_rep, args.requests * n_rep, args.seed)
                else:
                    scaled_sched = [(r * n_rep, d) for r, d in sched]
                    events = simulation.nonstationary_events(rows, scaled_sched, args.seed)
                ub = policy.clairvoyant_upper_bound(bound_inst, load=rho, replicas=n_rep)
                pol_results = {}
                for pname in args.policies:
                    inner = _make_policy(
                        pname,
                        inst,
                        tiers,
                        part_spec,
                        load=rho,
                        replicas=n_rep,
                        seed=args.seed,
                        z_margin=args.z_margin,
                        warm_start=args.primal_dual_warm_start,
                    )
                    timed = _TimedPolicy(inner)
                    reqs, stats = simulation.simulate_cluster(
                        events,
                        tiers,
                        timed,
                        replicas=n_rep,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                        serial_prefill_stall=not args.no_prefill_stall,
                    )
                    pol_results[pname] = _summarize_requests(
                        reqs, stats, timed.decision_us, slo_seconds=args.slo_seconds, ci_blocks=args.ci_blocks
                    )
                cells.append(
                    {
                        "regime": regime_name,
                        "load_per_replica": rho,
                        "replicas": n_rep,
                        "clairvoyant_upper_bound": float(ub) if isinstance(ub, (int, float)) else _to_jsonable(ub),
                        "policies": pol_results,
                    }
                )
    else:
        out_dir = Path(os.environ.get("ROUTING_RUN_DIR", ".")).expanduser().resolve()
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        weights_map = {
            "gate": args.gate_weights.expanduser().resolve(),
            "specialist": args.specialist_weights.expanduser().resolve(),
        }
        ports = (args.gate_port, args.specialist_port)
        with serving.managed_servers(
            out_dir,
            weights_map,
            ports={"gate": ports[0], "specialist": ports[1]},
            scheduler_cls="triage.physics.EventObserverScheduler",
        ) as clients_map:
            clients = (clients_map["gate"], clients_map["specialist"])
            for regime_name, rho, sched in regimes:
                if sched is None:
                    events = simulation.poisson_events(rows, rho, args.requests, args.seed)
                else:
                    events = simulation.nonstationary_events(rows, sched, args.seed)
                ub = policy.clairvoyant_upper_bound(bound_inst, load=rho, replicas=1)
                pol_results = {}
                for pname in args.policies:
                    inner = _make_policy(
                        pname,
                        inst,
                        tiers,
                        part_spec,
                        load=rho,
                        replicas=1,
                        seed=args.seed,
                        z_margin=args.z_margin,
                        warm_start=args.primal_dual_warm_start,
                    )
                    timed = _TimedPolicy(inner)
                    live_res = live.run_open_loop_policy(
                        events,
                        timed,
                        clients,
                        ports,
                        timeout=args.live_timeout,
                    )
                    sim_reqs, sim_stats = simulation.simulate_cluster(
                        events,
                        tiers,
                        _make_policy(
                            pname,
                            inst,
                            tiers,
                            part_spec,
                            load=rho,
                            replicas=1,
                            seed=args.seed,
                            z_margin=args.z_margin,
                            warm_start=args.primal_dual_warm_start,
                        ),
                        replicas=1,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                        serial_prefill_stall=not args.no_prefill_stall,
                    )
                    cmp = live.compare_live_and_simulated(live_res, (sim_reqs, sim_stats))
                    pol_results[pname] = {
                        **_to_jsonable(live_res),
                        "decision_latency_mean_us": float(np.mean(timed.decision_us)) if timed.decision_us else 0.0,
                        "decision_latency_p99_us": float(np.quantile(timed.decision_us, 0.99)) if timed.decision_us else 0.0,
                        "sim_comparison": _to_jsonable(cmp),
                    }
                cells.append(
                    {
                        "regime": regime_name,
                        "load_per_replica": rho,
                        "replicas": 1,
                        "clairvoyant_upper_bound": float(ub) if isinstance(ub, (int, float)) else _to_jsonable(ub),
                        "policies": pol_results,
                    }
                )
            if args.v2_plateau_check:
                plateau_res = live.run_v2_plateau_check(
                    rows=rows,
                    instance=inst,
                    tiers=tiers,
                    partition=part_spec,
                    clients=clients,
                    ports=ports,
                    timeout=args.live_timeout,
                )
                cells.append({"regime": "v2-plateau-check", "replicas": 1, "result": _to_jsonable(plateau_res)})

    report = {
        "study": "v3-routing-benchmark",
        "mode": args.mode,
        "split": args.split,
        "partition": args.partition,
        "gate_max_cap": gate_max_cap,
        "specialist_slots": args.specialist_slots,
        "pool_fraction": args.pool_fraction,
        "delay_cost": args.delay_cost,
        "fallback_value": args.fallback_value,
        "slo_seconds": args.slo_seconds,
        "z_margin": args.z_margin,
        "primal_dual_warm_start": args.primal_dual_warm_start,
        "cells": cells,
    }

    out_path = args.out
    if out_path is None and os.environ.get("ROUTING_RUN_DIR"):
        out_path = Path(os.environ["ROUTING_RUN_DIR"]) / "routing-benchmark.json"
    if out_path is not None:
        p = out_path.expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(p)
        print(f"run-routing: wrote {p}", flush=True)
    else:
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False, allow_nan=False)
        sys.stdout.write("\n")

    if args.markdown_out is not None and args.mode == "sim":
        mp = args.markdown_out.expanduser().resolve()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(_render_markdown(report), encoding="utf-8")
        print(f"run-routing: wrote {mp}", flush=True)


if __name__ == "__main__":
    main()
