#!/usr/bin/env python3
"""Unified V2/V3 policy benchmark runner (`--mode sim|live`) with multi-replica and burst support.

Supports all contracted policies (`primal-dual`, `two-price`, `slot-only`, `static-randomized`,
`static-cascade`, `always-specialist`, `always-gate`, `jsq`, `least-kv`, plus optional
`primal-dual-warm` and `slot-only-pd` variants), the clairvoyant hindsight fluid upper bound,
stationary loads and non-stationary burst schedules, and all four zero-ML prompt partitions
(`blind`, `geometry`, `domain`, `domain_length`).

Examples:
    # Local multi-replica DES benchmark (CPU)
    python3 scripts/run-routing.py --mode sim \
        --panel-run ~/.local/state/routing/stage2/dev-final \
        --panel-dir ~/.local/state/routing/stage2/panel \
        --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
        --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
        --replicas 1 4 16 64 --loads 0.10 0.25 0.50 --include-burst \
        --out /tmp/v3-sim.json --markdown-out /tmp/v3-sim.md

    # Live 2xA100 Zenith benchmark (auto-allocates 2 GPUs via zenith-job.sh)
    scripts/zenith-job.sh start -- scripts/run-routing.py --mode live \
        --panel-run /personal_fast_storage/routing-stage1/runs/.../artifacts \
        --physics /personal_fast_storage/routing-stage1/runs/.../artifacts/physics.json \
        --loads 0.20 0.45 --requests 256
"""

from __future__ import annotations

import argparse
import asyncio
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

DEFAULT_POLICIES = (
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
SUPPORTED_POLICIES = (*DEFAULT_POLICIES, "primal-dual-warm", "slot-only-pd")


def _to_jsonable(obj):
    if dataclasses.is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class _TimedPolicy:
    """Transparent wrapper measuring O(1) decision latency in microseconds."""

    def __init__(self, inner: policy.RoutingPolicy, *, label: str | None = None):
        self._inner = inner
        self.name = label or inner.name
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


def _load_rows_and_questions(
    panel_run: Path,
    panel_dir: Path,
    split: str,
) -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    graded_dir = panel_run / "graded"
    if not graded_dir.is_dir():
        raise FileNotFoundError(f"missing graded/ directory under {panel_run}")
    loaded_q = benchmark.load_questions(panel_dir, heldout=(split == "heldout"))
    qlist = loaded_q[0] if isinstance(loaded_q, tuple) else loaded_q
    qmap = {
        (q["id"] if isinstance(q, dict) else q.id): (
            q if isinstance(q, dict) else {"id": q.id, "domain": q.domain, "question": q.question}
        )
        for q in qlist
    }
    loaded_l = benchmark.load_labels(panel_dir, heldout=(split == "heldout"))
    labels = loaded_l[0] if isinstance(loaded_l, tuple) else loaded_l

    rows = []
    for path in sorted(graded_dir.glob("*.jsonl.gz")):
        for row in judge.read_cell(path):
            qid = str(row["id"])
            text = row.get("question") or (qmap[qid]["question"] if qid in qmap else "")
            rows.append({**row, "question": text})
    if not rows:
        raise ValueError(f"no graded cells found under {graded_dir}")
    return rows, qmap, labels


def _make_policy(
    name: str,
    inst: fluid.Instance,
    part_spec: benchmark.PartitionSpec,
    *,
    load: float,
    replicas: int,
    seed: int,
    z_margin: float,
    v_scale: float,
    warm_start: bool,
    resolve_interval: float | None,
) -> policy.RoutingPolicy:
    spec_caps = [a.cap for a in inst.actions if a.tier == physics.SPECIALIST and a.cap is not None]
    gate_caps = [a.cap for a in inst.actions if a.tier == physics.GATE and a.cap is not None]
    max_spec = max(spec_caps) if spec_caps else 4096
    min_gate = min(gate_caps) if gate_caps else 0

    if name == "primal-dual":
        return policy.PrimalDualPolicy(
            inst,
            replicas=replicas,
            v_scale=v_scale,
            z_risk=z_margin,
            warm_start_load=load if warm_start else None,
            partition_spec=part_spec,
            name="primal-dual",
        )
    if name == "primal-dual-warm":
        return policy.PrimalDualPolicy(
            inst,
            replicas=replicas,
            v_scale=v_scale,
            z_risk=z_margin,
            warm_start_load=load,
            partition_spec=part_spec,
            name="primal-dual-warm",
        )
    if name == "two-price":
        return policy.TwoPriceIndexPolicy(
            inst,
            load=load,
            replicas=replicas,
            z=z_margin,
            resolve_interval=resolve_interval,
            partition_spec=part_spec,
        )
    if name == "slot-only":
        return policy.SlotPriceOnlyPolicy(
            inst,
            load=load,
            replicas=replicas,
            mode="fluid",
            z=z_margin,
            v_scale=v_scale,
            partition_spec=part_spec,
        )
    if name == "slot-only-pd":
        return policy.SlotPriceOnlyPolicy(
            inst,
            load=load if warm_start else None,
            replicas=replicas,
            mode="primal-dual",
            z=z_margin,
            v_scale=v_scale,
            partition_spec=part_spec,
        )
    if name == "static-randomized":
        return policy.StaticRandomizedPolicy(
            inst,
            load=load,
            replicas=replicas,
            z=0.0,
            seed=seed,
            partition_spec=part_spec,
        )
    if name == "static-cascade":
        return policy.StaticCascadePolicy(inst, gate_cap=min_gate)
    if name == "always-specialist":
        return policy.AlwaysSpecialistPolicy(cap=max_spec)
    if name == "always-gate":
        return policy.AlwaysGatePolicy(cap=min_gate)
    if name == "jsq":
        return policy.JoinShortestQueuePolicy(
            gate_slots=inst.slots[physics.GATE],
            specialist_slots=inst.slots[physics.SPECIALIST],
            replicas=replicas,
            gate_cap=min_gate,
            specialist_cap=max_spec,
        )
    if name == "least-kv":
        return policy.LeastKVPolicy(gate_cap=min_gate, specialist_cap=max_spec)
    raise ValueError(f"unknown policy: {name}")


def _parse_replicas(raw_items: list[str]) -> list[int]:
    out = [int(tok) for item in raw_items for tok in str(item).split(",") if tok.strip()]
    if not out or any(n < 1 for n in out):
        raise ValueError(f"--replicas requires positive integers, got {raw_items!r}")
    return out


def _summarize_requests(
    reqs: list[simulation.SimulatedRequest],
    stats: dict,
    decision_us: list[float],
    *,
    slo_seconds: float,
    ci_blocks: int,
    fluid_bound_per_replica: float | None = None,
    fluid_ub_per_arrival: float | None = None,
) -> dict:
    sim_sum = simulation.summarize_simulation(
        reqs,
        stats,
        sla_seconds=slo_seconds,
        blocks=ci_blocks,
        fluid_bound_per_replica=fluid_bound_per_replica,
    )
    dec_arr = np.array(decision_us, dtype=float) if decision_us else np.array([0.0])
    spec_tel = (stats.get("tiers") or {}).get("specialist") or {}
    gate_tel = (stats.get("tiers") or {}).get("gate") or {}
    ci_dict = _to_jsonable(sim_sum["net_value_ci95"])
    ci_hw = 0.5 * (float(ci_dict["high"]) - float(ci_dict["low"]))
    w_mean = float(sim_sum["mean_net_value"])

    return {
        "requests": sim_sum["n"],
        "served": sim_sum["served_n"],
        "declined": sim_sum["declined_n"],
        "decline_share": sim_sum["decline_share"],
        "referred_share": sim_sum["referral_share"],
        "cascade_assigned_share": sim_sum["cascade_assigned_share"],
        "direct_gate_share": sim_sum["direct_gate_share"],
        "direct_specialist_share": sim_sum["direct_specialist_share"],
        "welfare_mean": w_mean,
        "welfare_ci": ci_dict,
        "welfare_ci_half_width": ci_hw,
        "fluid_ub_per_arrival": fluid_ub_per_arrival,
        "gap_to_fluid_ub": (fluid_ub_per_arrival - w_mean) if fluid_ub_per_arrival is not None else None,
        "cluster_welfare_per_second": sim_sum["cluster_welfare_per_second"],
        "per_replica_welfare_per_second": sim_sum["per_replica_welfare_per_second"],
        "fluid_cluster_bound": sim_sum.get("fluid_cluster_bound"),
        "optimality_gap": sim_sum.get("optimality_gap"),
        "scaled_gap_over_sqrt_n": sim_sum.get("scaled_gap_over_sqrt_n"),
        "accuracy_mean": sim_sum["mean_quality"],
        "served_accuracy": sim_sum["served_accuracy"],
        "delay_mean_s": sim_sum["mean_delay_seconds"],
        "delay_p95_s": sim_sum["p95_delay_seconds"],
        "delay_p99_s": sim_sum["p99_delay_seconds"],
        "delay_cvar95_s": sim_sum["cvar95_delay_seconds"],
        "served_delay_mean_s": sim_sum["served_mean_delay_seconds"],
        "served_delay_p95_s": sim_sum["served_p95_delay_seconds"],
        "served_delay_p99_s": sim_sum["served_p99_delay_seconds"],
        "served_delay_cvar95_s": sim_sum["served_cvar95_delay_seconds"],
        "ttft_mean_s": sim_sum["mean_ttft_seconds"],
        "ttft_p95_s": sim_sum["p95_ttft_seconds"],
        "tpot_mean_s": sim_sum["mean_tpot_seconds"],
        "tpot_p95_s": sim_sum["p95_tpot_seconds"],
        "kv_preemptions": sim_sum["preemptions_total"],
        "specialist_kv_preemptions": int(spec_tel.get("preemptions", 0)),
        "gate_kv_preemptions": int(gate_tel.get("preemptions", 0)),
        "specialist_recomputed_tokens": int(spec_tel.get("recomputed_tokens", 0)),
        "specialist_mean_kv_fraction": spec_tel.get("mean_kv_fraction"),
        "specialist_mean_waiting": spec_tel.get("mean_waiting"),
        "slo_seconds": slo_seconds,
        "on_time_correct_share": sim_sum["on_time_correct"] / max(1, sim_sum["n"]),
        "slo_goodput_per_second": sim_sum["slo_goodput"],
        "decision_latency_mean_us": float(np.mean(dec_arr)),
        "decision_latency_p99_us": float(np.quantile(dec_arr, 0.99)),
        "raw_stats": _to_jsonable(stats),
    }


def _to_live_events(events: list[tuple[float, dict]]) -> list[tuple[float, benchmark.Question]]:
    out: list[tuple[float, benchmark.Question]] = []
    for ts, row in events:
        pt = tuple(row["prompt_tokens"]) if isinstance(row.get("prompt_tokens"), (list, tuple)) else None
        out.append(
            (
                float(ts),
                benchmark.Question(
                    id=str(row["id"]),
                    domain=str(row["domain"]),
                    question=str(row["question"]),
                    prompt_tokens=pt,
                ),
            )
        )
    return out


def _render_markdown(report: dict) -> str:
    parts = report.get("partitions") or [report["partition"]]
    part_label = ", ".join(parts)
    lines = [f"# V3 Routing Policy Benchmark (`mode={report['mode']}`)", ""]
    lines.append(
        f"- Train split: `{report.get('train_split', report['split'])}` -> Eval split: `{report['split']}` | "
        f"Partitions: `{part_label}` | Gate cap: `{report['gate_max_cap']}` | "
        f"Specialist slots: `{report['specialist_slots']}` | Pool fraction: `{report['pool_fraction']}` | "
        f"Delay cost `c={report['delay_cost']}` | Fallback `v0={report['fallback_value']}` | SLO: `{report['slo_seconds']}s`"
    )
    lines.append("")
    lines.append(
        "| Partition | Regime | Replicas | Policy | Welfare (95% CI) | Fluid UB | Trace UB | Acc | Mean Lat (s) | P95 (s) | P99 (s) | CVaR95 (s) | Preempt | Decline | On-Time Acc | Goodput/s | Dec (us) |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell in report["cells"]:
        if "policies" not in cell:
            continue
        p_cell = cell.get("partition", report["partition"])
        f_ub = cell.get("fluid_ub_per_arrival")
        f_ub_s = f"{f_ub:.4f}" if isinstance(f_ub, (int, float)) else "n/a"
        ub = cell.get("clairvoyant_per_arrival_net_value")
        ub_s = f"{ub:.4f}" if isinstance(ub, (int, float)) else "n/a"
        for pname, m in cell["policies"].items():
            hw = m.get("welfare_ci_half_width")
            w_s = f"{m['welfare_mean']:+.4f} ± {hw:.4f}" if isinstance(hw, (int, float)) else f"{m['welfare_mean']:+.4f}"
            lines.append(
                f"| `{p_cell}` | {cell['regime']} | {cell['replicas']} | `{pname}` | {w_s} | {f_ub_s} | {ub_s} | "
                f"{m['accuracy_mean']:.3f} | {m['delay_mean_s']:.2f} | {m['delay_p95_s']:.2f} | "
                f"{m['delay_p99_s']:.2f} | {m['delay_cvar95_s']:.2f} | {m['kv_preemptions']} | "
                f"{100.0 * m['decline_share']:.1f}% | {m['on_time_correct_share']:.3f} | "
                f"{m['slo_goodput_per_second']:.3f} | {m['decision_latency_mean_us']:.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("sim", "live"), default="sim")
    parser.add_argument("--panel-run", type=Path, required=True, help="evaluation graded panel directory (dev or heldout)")
    parser.add_argument("--train-panel-run", type=Path, default=None, help="optional calibration graded panel directory for out-of-sample fitting (defaults to --panel-run)")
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
    parser.add_argument("--physics", type=Path, required=True, help="physics.json from probe-physics.py")
    parser.add_argument("--capacity", type=Path, default=None, help="optional capacity aggregate.json")
    parser.add_argument("--split", choices=benchmark.SPLITS, default="dev", help="evaluation split")
    parser.add_argument("--train-split", choices=benchmark.SPLITS, default=None, help="calibration split (defaults to --split)")
    parser.add_argument("--partition", choices=benchmark.PARTITION_SCHEMES, default="geometry")
    parser.add_argument(
        "--partitions",
        nargs="+",
        choices=benchmark.PARTITION_SCHEMES,
        default=None,
        help="optional list of partitions to sweep in one run (overrides --partition)",
    )
    parser.add_argument("--gate-max-cap", default="0", help="fast-gate cap (default: 0) or 'none' for unrestricted")
    parser.add_argument("--gate-slots", type=int, default=None)
    parser.add_argument("--specialist-slots", type=int, default=8)
    parser.add_argument("--gate-pool-fraction", type=float, default=1.0)
    parser.add_argument("--pool-fraction", type=float, default=1.0, help="specialist KV pool fraction (default: 1.0)")
    parser.add_argument("--delay-cost", type=float, default=0.005)
    parser.add_argument("--fallback-value", type=float, default=0.0)
    parser.add_argument("--slo-seconds", type=float, default=30.0)
    parser.add_argument("--z-margin", type=float, default=1.0)
    parser.add_argument("--v-scale", type=float, default=2.0)
    parser.add_argument("--resolve-interval", type=float, default=None, help="optional periodic LP re-solve interval (s) for two-price")
    parser.add_argument("--primal-dual-warm-start", action="store_true", help="warm-start PrimalDualPolicy at fluid prices (default: prior-free)")
    parser.add_argument("--referral-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--replicas", nargs="+", default=["1"], help="replica counts (space or comma separated, e.g. 1 4 16 64 or 1,2,4,8,16,32,64)")
    parser.add_argument("--loads", type=float, nargs="*", default=[0.15, 0.35, 0.65], help="stationary arrival rates per replica (pass empty --loads with --burst-schedule for burst-only)")
    parser.add_argument("--burst-schedule", default=None, help="non-stationary burst schedule 'r1:d1,r2:d2,...' per replica")
    parser.add_argument("--include-burst", action="store_true", help="include a default 3-stage light -> 2.5x overload -> recovery burst cell")
    parser.add_argument("--requests", type=int, default=512, help="arrivals per stationary cell per replica")
    parser.add_argument("--min-requests", type=int, default=0, help="minimum total cluster arrivals per stationary cell across all replica counts")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ci-blocks", type=int, default=20)
    parser.add_argument("--policies", nargs="+", choices=SUPPORTED_POLICIES, default=list(DEFAULT_POLICIES))
    parser.add_argument("--no-prefill-stall", action="store_true", help="disable serial prefill stall interference in DES")
    parser.add_argument("--speed-scales", type=float, nargs=2, default=[1.0, 1.0], metavar=("GATE_SCALE", "SPEC_SCALE"))
    # Live 2xA100 options
    parser.add_argument("--gate-weights", type=Path, default=Path(os.environ.get("ROUTING_GATE_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/gate")))
    parser.add_argument("--specialist-weights", type=Path, default=Path(os.environ.get("ROUTING_SPECIALIST_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/specialist")))
    parser.add_argument("--gate-port", type=int, default=8001)
    parser.add_argument("--specialist-port", type=int, default=8002)
    parser.add_argument("--live-timeout", type=float, default=3600.0)
    parser.add_argument("--out", type=Path, default=None, help="JSON output path (default: $ROUTING_RUN_DIR/routing-benchmark.json or stdout)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="optional Markdown summary table path")
    args = parser.parse_args(argv)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _: (_ for _ in ()).throw(SystemExit(128 + s)))

    replicas_list = _parse_replicas(args.replicas)
    partitions_list = list(args.partitions) if args.partitions else [args.partition]
    if args.mode == "live" and len(partitions_list) > 1:
        parser.error("--mode live supports a single --partition per server invocation")
    if not args.loads and not args.burst_schedule and not args.include_burst:
        parser.error("at least one stationary --loads value, --burst-schedule, or --include-burst is required")

    gate_max_cap = None if args.gate_max_cap.lower() in ("none", "unrestricted", "all") else int(args.gate_max_cap)
    panel_dir = args.panel_dir.expanduser().resolve()
    eval_panel_run = args.panel_run.expanduser().resolve()
    train_panel_run = args.train_panel_run.expanduser().resolve() if args.train_panel_run is not None else eval_panel_run
    train_split = args.train_split or args.split

    rows, qmap, labels = _load_rows_and_questions(eval_panel_run, panel_dir, args.split)
    if train_panel_run == eval_panel_run and train_split == args.split:
        train_rows, train_qmap = rows, qmap
    else:
        train_rows, train_qmap, _ = _load_rows_and_questions(train_panel_run, panel_dir, train_split)

    probe = json.loads(args.physics.expanduser().resolve().read_text(encoding="utf-8"))
    cap_agg = json.loads(args.capacity.expanduser().resolve().read_text(encoding="utf-8")) if args.capacity else None

    tiers = physics.tiers_from_probe(
        probe,
        capacity_aggregate=cap_agg,
        gate_slots=args.gate_slots,
        specialist_slots=args.specialist_slots,
        gate_pool_fraction=args.gate_pool_fraction,
        specialist_pool_fraction=args.pool_fraction,
    )
    taus = tuple(args.referral_thresholds)

    def build_for_partition(part_name: str):
        p_spec = benchmark.fit_partition(part_name, train_rows)
        p_rows = analysis.pair_panel_rows(rows, questions=qmap, partition=p_spec)
        tr_sum = analysis.summarize_panel(
            train_rows,
            questions=train_qmap,
            partition=p_spec,
            tiers=tiers,
            referral_thresholds=taus,
        )
        ev_sum = (
            tr_sum
            if (train_panel_run == eval_panel_run and train_split == args.split)
            else analysis.summarize_panel(
                rows,
                questions=qmap,
                partition=p_spec,
                tiers=tiers,
                referral_thresholds=taus,
            )
        )
        tr_inst = fluid.build_instance(
            tr_sum,
            tiers,
            gate_max_cap=gate_max_cap,
            referral_thresholds=taus,
            bound_mode=False,
            delay_cost=args.delay_cost,
            fallback_value=args.fallback_value,
            serial_prefill_stall=not args.no_prefill_stall,
        )
        ev_bnd = fluid.build_instance(
            ev_sum,
            tiers,
            gate_max_cap=gate_max_cap,
            referral_thresholds=taus,
            bound_mode=True,
            delay_cost=args.delay_cost,
            fallback_value=args.fallback_value,
            serial_prefill_stall=not args.no_prefill_stall,
        )
        return p_spec, p_rows, tr_inst, ev_bnd

    regimes: list[tuple[str, float, list[tuple[float, float]] | None]] = [
        (f"stationary-{rho:g}", rho, None) for rho in (args.loads or [])
    ]
    burst_raw = args.burst_schedule
    if burst_raw is None and args.include_burst:
        base_rate = max(args.loads) if args.loads else 0.40
        r_light = round(max(0.04, 0.40 * base_rate), 4)
        r_spike = round(max(0.20, 2.50 * base_rate), 4)
        ref_reqs = max(args.min_requests, args.requests)
        dur_light = round(max(10.0, 0.25 * ref_reqs / r_light), 1)
        dur_spike = round(max(10.0, 0.50 * ref_reqs / r_spike), 1)
        burst_raw = f"{r_light}:{dur_light},{r_spike}:{dur_spike},{r_light}:{dur_light}"
    if burst_raw:
        sched = _parse_burst_schedule(burst_raw)
        mean_rate = sum(r * d for r, d in sched) / sum(d for _, d in sched)
        regimes.append((f"burst-{burst_raw}", mean_rate, sched))

    speed_scales = (float(args.speed_scales[0]), float(args.speed_scales[1]))
    cells = []
    boundaries_by_partition: dict[str, dict] = {}

    if args.mode == "sim":
        for part_name in partitions_list:
            part_spec, paired_rows, inst, bound_inst = build_for_partition(part_name)
            boundaries_by_partition[part_name] = _to_jsonable(fluid.phase_map(inst, [])["boundaries"])
            for n_rep in replicas_list:
                for regime_name, rho, sched in regimes:
                    if sched is None:
                        req_count = max(args.min_requests, args.requests * n_rep)
                        events = simulation.poisson_events(paired_rows, rho * n_rep, req_count, args.seed)
                    else:
                        # nonstationary_events expects (duration_seconds, rate_per_second) tuples!
                        scaled_sched = [(d, r * n_rep) for r, d in sched]
                        events = simulation.nonstationary_events(paired_rows, scaled_sched, args.seed)
                    ub_info = policy.clairvoyant_upper_bound(
                        events,
                        tiers,
                        replicas=n_rep,
                        gate_max_cap=gate_max_cap,
                        referral_thresholds=taus,
                        bound_mode=True,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                    )
                    fluid_bound_per_rep = fluid.solve(bound_inst, rho).value if sched is None else None
                    fluid_ub_per_arr = (
                        (fluid_bound_per_rep / rho) if (fluid_bound_per_rep is not None and rho > 0) else None
                    )
                    pol_results = {}
                    for pname in args.policies:
                        inner = _make_policy(
                            pname,
                            inst,
                            part_spec,
                            load=rho,
                            replicas=n_rep,
                            seed=args.seed,
                            z_margin=args.z_margin,
                            v_scale=args.v_scale,
                            warm_start=args.primal_dual_warm_start,
                            resolve_interval=args.resolve_interval,
                        )
                        timed = _TimedPolicy(inner, label=pname)
                        reqs, stats = simulation.simulate_cluster(
                            events,
                            tiers,
                            timed,
                            replicas=n_rep,
                            delay_cost=args.delay_cost,
                            fallback_value=args.fallback_value,
                            serial_prefill_stall=not args.no_prefill_stall,
                            speed_scales=speed_scales,
                        )
                        pol_results[pname] = _summarize_requests(
                            reqs,
                            stats,
                            timed.decision_us,
                            slo_seconds=args.slo_seconds,
                            ci_blocks=args.ci_blocks,
                            fluid_bound_per_replica=fluid_bound_per_rep,
                            fluid_ub_per_arrival=fluid_ub_per_arr,
                        )
                    cells.append(
                        {
                            "partition": part_name,
                            "regime": regime_name,
                            "load_per_replica": rho,
                            "replicas": n_rep,
                            "requests": len(events),
                            "speed_scales": list(speed_scales),
                            "clairvoyant_per_arrival_net_value": ub_info["per_arrival_net_value"],
                            "clairvoyant_upper_bound": _to_jsonable(ub_info),
                            "fluid_bound_per_replica": fluid_bound_per_rep,
                            "fluid_ub_per_arrival": fluid_ub_per_arr,
                            "policies": pol_results,
                        }
                    )
    else:
        part_name = partitions_list[0]
        part_spec, paired_rows, inst, bound_inst = build_for_partition(part_name)
        boundaries_by_partition[part_name] = _to_jsonable(fluid.phase_map(inst, [])["boundaries"])
        out_dir = Path(os.environ.get("ROUTING_RUN_DIR", ".")).expanduser().resolve()
        out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ports = (args.gate_port, args.specialist_port)
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
        gate_dev = devices[0].strip()
        spec_dev = devices[1].strip() if len(devices) > 1 else devices[0].strip()
        gate_log = out_dir / "gate.live.server.log"
        spec_log = out_dir / "specialist.live.server.log"
        gate_ev = out_dir / "gate.live.scheduler.jsonl"
        spec_ev = out_dir / "specialist.live.scheduler.jsonl"
        for p in (gate_log, spec_log, gate_ev, spec_ev):
            p.unlink(missing_ok=True)

        specs = [
            {
                "tier": "gate",
                "weights": args.gate_weights.expanduser().resolve(),
                "port": ports[0],
                "device": gate_dev,
                "log_path": gate_log,
                "max_num_seqs": tiers[physics.GATE].max_num_seqs,
                "kv_cache_bytes": round(tiers[physics.GATE].capacity_mib * physics.MIB),
                "scheduler_cls": "triage.physics.EventObserverScheduler",
                "extra_env": {physics.SCHEDULER_EVENTS_ENV: str(gate_ev), "PYTHONPATH": str(ROOT / "src")},
            },
            {
                "tier": "specialist",
                "weights": args.specialist_weights.expanduser().resolve(),
                "port": ports[1],
                "device": spec_dev,
                "log_path": spec_log,
                "max_num_seqs": tiers[physics.SPECIALIST].max_num_seqs,
                "kv_cache_bytes": round(tiers[physics.SPECIALIST].capacity_mib * physics.MIB),
                "scheduler_cls": "triage.physics.EventObserverScheduler",
                "extra_env": {physics.SCHEDULER_EVENTS_ENV: str(spec_ev), "PYTHONPATH": str(ROOT / "src")},
            },
        ]
        judge_dir = args.judge_dir.expanduser().resolve()
        with serving.managed_servers(specs) as (clients, check_alive):
            for regime_name, rho, sched in regimes:
                if sched is None:
                    req_count = max(args.min_requests, args.requests)
                    events = simulation.poisson_events(paired_rows, rho, req_count, args.seed)
                else:
                    scaled_sched = [(d, r) for r, d in sched]
                    events = simulation.nonstationary_events(paired_rows, scaled_sched, args.seed)
                live_events = _to_live_events(events)
                ub_info = policy.clairvoyant_upper_bound(
                    events,
                    tiers,
                    replicas=1,
                    gate_max_cap=gate_max_cap,
                    referral_thresholds=taus,
                    bound_mode=True,
                    delay_cost=args.delay_cost,
                    fallback_value=args.fallback_value,
                )
                pol_results = {}
                for pname in args.policies:
                    inner = _make_policy(
                        pname,
                        inst,
                        part_spec,
                        load=rho,
                        replicas=1,
                        seed=args.seed,
                        z_margin=args.z_margin,
                        v_scale=args.v_scale,
                        warm_start=args.primal_dual_warm_start,
                        resolve_interval=args.resolve_interval,
                    )
                    timed = _TimedPolicy(inner, label=pname)
                    cell_timeout = max(args.live_timeout, live_events[-1][0] + 600.0)
                    live_res = asyncio.run(
                        live.run_open_loop_policy(
                            live_events,
                            timed,
                            (clients[0], clients[1]),
                            ports,
                            timeout=cell_timeout,
                            check_servers=check_alive,
                            scheduler_events=(gate_ev, spec_ev),
                        )
                    )
                    sim_reqs, sim_stats = simulation.simulate_cluster(
                        events,
                        tiers,
                        _make_policy(
                            pname,
                            inst,
                            part_spec,
                            load=rho,
                            replicas=1,
                            seed=args.seed,
                            z_margin=args.z_margin,
                            v_scale=args.v_scale,
                            warm_start=args.primal_dual_warm_start,
                            resolve_interval=args.resolve_interval,
                        ),
                        replicas=1,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                        serial_prefill_stall=not args.no_prefill_stall,
                    )
                    cmp = live.compare_live_and_simulated(
                        live_res,
                        sim_reqs,
                        sim_stats,
                        labels,
                        judge_dir,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                        sla_seconds=args.slo_seconds,
                        blocks=args.ci_blocks,
                    )
                    obs = cmp["observed"] or {}
                    obs_ci = obs.get("net_value_ci95") or {}
                    obs_hw = (
                        0.5 * (float(obs_ci["high"]) - float(obs_ci["low"]))
                        if ("high" in obs_ci and "low" in obs_ci)
                        else None
                    )
                    pol_results[pname] = {
                        "welfare_mean": obs.get("mean_net_value", 0.0),
                        "welfare_ci": _to_jsonable(obs_ci) if obs_ci else None,
                        "welfare_ci_half_width": obs_hw,
                        "accuracy_mean": obs.get("mean_quality", 0.0),
                        "delay_mean_s": obs.get("mean_delay_seconds", 0.0),
                        "delay_p95_s": obs.get("p95_delay_seconds", 0.0),
                        "delay_p99_s": obs.get("p99_delay_seconds", 0.0),
                        "delay_cvar95_s": obs.get("cvar95_delay_seconds", 0.0),
                        "ttft_mean_s": obs.get("mean_ttft_seconds"),
                        "ttft_p95_s": obs.get("p95_ttft_seconds"),
                        "tpot_mean_s": obs.get("mean_tpot_seconds"),
                        "tpot_p95_s": obs.get("p95_tpot_seconds"),
                        "kv_preemptions": obs.get("preemptions_total", 0),
                        "decline_share": obs.get("decline_share", 0.0),
                        "on_time_correct_share": obs.get("on_time_correct", 0) / max(1, obs.get("n", 1)),
                        "slo_goodput_per_second": obs.get("slo_goodput", 0.0),
                        "decision_latency_mean_us": float(np.mean(timed.decision_us)) if timed.decision_us else 0.0,
                        "decision_latency_p99_us": float(np.quantile(timed.decision_us, 0.99)) if timed.decision_us else 0.0,
                        "live_measurement": _to_jsonable(live_res),
                        "sim_comparison": _to_jsonable(cmp),
                    }
                fluid_bound_per_rep = fluid.solve(bound_inst, rho).value if sched is None else None
                fluid_ub_per_arr = (
                    (fluid_bound_per_rep / rho) if (fluid_bound_per_rep is not None and rho > 0) else None
                )
                cells.append(
                    {
                        "partition": part_name,
                        "regime": regime_name,
                        "load_per_replica": rho,
                        "replicas": 1,
                        "requests": len(events),
                        "clairvoyant_per_arrival_net_value": ub_info["per_arrival_net_value"],
                        "clairvoyant_upper_bound": _to_jsonable(ub_info),
                        "fluid_bound_per_replica": fluid_bound_per_rep,
                        "fluid_ub_per_arrival": fluid_ub_per_arr,
                        "policies": pol_results,
                    }
                )

    report = {
        "study": "v3-routing-benchmark",
        "mode": args.mode,
        "train_split": train_split,
        "split": args.split,
        "partition": partitions_list[0],
        "partitions": partitions_list,
        "gate_max_cap": gate_max_cap,
        "specialist_slots": args.specialist_slots,
        "pool_fraction": args.pool_fraction,
        "gate_pool_fraction": args.gate_pool_fraction,
        "boundaries": boundaries_by_partition[partitions_list[0]],
        "boundaries_by_partition": boundaries_by_partition,
        "delay_cost": args.delay_cost,
        "fallback_value": args.fallback_value,
        "slo_seconds": args.slo_seconds,
        "z_margin": args.z_margin,
        "v_scale": args.v_scale,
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

    if args.markdown_out is not None:
        mp = args.markdown_out.expanduser().resolve()
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(_render_markdown(report), encoding="utf-8")
        print(f"run-routing: wrote {mp}", flush=True)


if __name__ == "__main__":
    main()
