#!/usr/bin/env python3
"""V2 analytical & empirical OR phase-diagram and Proposition 9 information-value solver.

Runs `summarize_panel`, `build_instance`, `boundaries`, `trace_load_path`, `balance_analysis`,
and `phase_map` across:
  - Fast-Gate (`--gate-max-cap 0`) vs Unrestricted Gate (`--gate-max-cap none`)
  - Prediction (`u < 1`, batch-dependent r(N)) vs T1 Upper Bound (`--bound`)
  - Discrete referral confidence thresholds `tau`
  - All 4 zero-ML observable prompt partitions (`blind`, `geometry`, `domain`, `domain_length`)
    to quantify exact Proposition 9 information value V*(P_f) - V*(P_c).

Example:
    python3 scripts/compute-phase-map.py \
        --panel-run ~/.local/state/routing/stage2/dev-final \
        --panel-dir ~/.local/state/routing/stage2/panel \
        --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
        --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
        --out /tmp/phase-map.json --markdown-out /tmp/phase-map.md
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import analysis, benchmark, fluid, judge, physics  # noqa: E402

DEFAULT_SETTINGS = ((8, 1.0), (8, 0.5), (16, 1.0), (32, 1.0))
GRID_POINTS = 33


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


def _parse_gate_max_cap(raw: str) -> int | None:
    if raw.lower() in ("none", "unrestricted", "all"):
        return None
    return int(raw)


def _load_questions_map(panel_dir: Path, split: str) -> dict[str, dict]:
    loaded = benchmark.load_questions(panel_dir, heldout=(split == "heldout"))
    qlist = loaded[0] if isinstance(loaded, tuple) else loaded
    out: dict[str, dict] = {}
    for q in qlist:
        if isinstance(q, dict):
            out[q["id"]] = q
        else:
            out[q.id] = {"id": q.id, "domain": q.domain, "question": q.question}
    return out


def _load_panel_rows(panel_run: Path, questions: dict[str, dict]) -> list[dict]:
    graded_dir = panel_run / "graded"
    if not graded_dir.is_dir():
        raise FileNotFoundError(f"missing graded/ directory under {panel_run}")
    rows: list[dict] = []
    for path in sorted(graded_dir.glob("*.jsonl.gz")):
        for row in judge.read_cell(path):
            qid = str(row["id"])
            q_entry = questions.get(qid)
            text = row.get("question") or (q_entry["question"] if q_entry is not None else "")
            rows.append({**row, "question": text})
    if not rows:
        raise ValueError(f"no graded cells found under {graded_dir}")
    return rows


def _build_tiers(
    probe: dict,
    cap_agg: dict | None,
    *,
    specialist_slots: int,
    pool_fraction: float,
    gate_pool_fraction: float,
    memory_factor: float | None,
    bound_mode: bool,
) -> tuple[physics.TierPhysics, physics.TierPhysics]:
    u_override = 1.0 if bound_mode else memory_factor
    return physics.tiers_from_probe(
        probe,
        capacity_aggregate=cap_agg,
        specialist_slots=specialist_slots,
        gate_pool_fraction=gate_pool_fraction,
        specialist_pool_fraction=pool_fraction,
        memory_factor=u_override,
    )


def _solve_setting(
    rows: list[dict],
    questions: dict[str, dict],
    probe: dict,
    cap_agg: dict | None,
    *,
    partition_scheme: str,
    slots: int,
    pool_fraction: float,
    gate_pool_fraction: float,
    gate_max_cap: int | None,
    bound_mode: bool,
    memory_factor: float | None,
    delay_cost: float,
    fallback_value: float,
    referral_thresholds: tuple[float, ...],
    loads: list[float] | None,
) -> dict:
    tiers = _build_tiers(
        probe,
        cap_agg,
        specialist_slots=slots,
        pool_fraction=pool_fraction,
        gate_pool_fraction=gate_pool_fraction,
        memory_factor=memory_factor,
        bound_mode=bound_mode,
    )
    part_spec = benchmark.fit_partition(partition_scheme, rows)
    summary = analysis.summarize_panel(
        rows,
        questions=questions,
        partition=part_spec,
        tiers=tiers,
        referral_thresholds=referral_thresholds,
    )
    inst = fluid.build_instance(
        summary,
        tiers,
        gate_max_cap=gate_max_cap,
        referral_thresholds=referral_thresholds,
        bound_mode=bound_mode,
        delay_cost=delay_cost,
        fallback_value=fallback_value,
    )
    bounds = fluid.boundaries(inst)

    if loads is None:
        r1 = bounds.rho_1 if (math.isfinite(bounds.rho_1) and bounds.rho_1 > 0) else max(1e-3, bounds.rho_hat * 0.1)
        rhat = bounds.rho_hat if (math.isfinite(bounds.rho_hat) and bounds.rho_hat > 0) else max(r1 * 2.0, 1.0)
        low = max(1e-4, r1 * 0.5)
        high = max(low * 2.0, rhat * 2.0)
        grid = [low * (high / low) ** (i / (GRID_POINTS - 1)) for i in range(GRID_POINTS)]
    else:
        grid = list(loads)

    pmap = fluid.phase_map(inst, grid)
    return {
        "partition": partition_scheme,
        "classes": list(inst.mix.keys()),
        "specialist_slots": slots,
        "pool_fraction": pool_fraction,
        "gate_pool_fraction": gate_pool_fraction,
        "gate_max_cap": gate_max_cap,
        "mode": "bound" if bound_mode else "prediction",
        "slots": list(inst.slots),
        "memory_mib": list(inst.memory),
        "boundaries": _to_jsonable(pmap["boundaries"]),
        "breakpoints": _to_jsonable(pmap["segments"]),
        "balance": _to_jsonable(pmap["balance"]),
        "phase_map": _to_jsonable(pmap),
        "grid_loads": grid,
    }


def _compute_prop9_info_value(
    rows: list[dict],
    questions: dict[str, dict],
    probe: dict,
    cap_agg: dict | None,
    *,
    slots: int,
    pool_fraction: float,
    gate_pool_fraction: float,
    gate_max_cap: int | None,
    bound_mode: bool,
    memory_factor: float | None,
    delay_cost: float,
    fallback_value: float,
    referral_thresholds: tuple[float, ...],
    eval_loads: list[float],
) -> dict:
    tiers = _build_tiers(
        probe,
        cap_agg,
        specialist_slots=slots,
        pool_fraction=pool_fraction,
        gate_pool_fraction=gate_pool_fraction,
        memory_factor=memory_factor,
        bound_mode=bound_mode,
    )
    values_by_scheme: dict[str, list[float]] = {}
    for scheme in benchmark.PARTITION_SCHEMES:
        spec = benchmark.fit_partition(scheme, rows)
        summary = analysis.summarize_panel(
            rows,
            questions=questions,
            partition=spec,
            tiers=tiers,
            referral_thresholds=referral_thresholds,
        )
        inst = fluid.build_instance(
            summary,
            tiers,
            gate_max_cap=gate_max_cap,
            referral_thresholds=referral_thresholds,
            bound_mode=bound_mode,
            delay_cost=delay_cost,
            fallback_value=fallback_value,
        )
        values_by_scheme[scheme] = [fluid.solve(inst, load=rho).value for rho in eval_loads]

    pairs = [
        ("geometry", "blind"),
        ("domain", "blind"),
        ("domain_length", "blind"),
        ("domain_length", "domain"),
        ("domain_length", "geometry"),
    ]
    deltas = {}
    for fine, coarse in pairs:
        if fine in values_by_scheme and coarse in values_by_scheme:
            diff = [f - c for f, c in zip(values_by_scheme[fine], values_by_scheme[coarse], strict=True)]
            deltas[f"{fine}_minus_{coarse}"] = {
                "by_load": diff,
                "mean": sum(diff) / len(diff),
                "max": max(diff),
                "min": min(diff),
            }
    return {
        "specialist_slots": slots,
        "pool_fraction": pool_fraction,
        "gate_max_cap": gate_max_cap,
        "mode": "bound" if bound_mode else "prediction",
        "loads": eval_loads,
        "values": values_by_scheme,
        "information_value": deltas,
    }


def _fmt_bound(val: float | None) -> str:
    return "inf" if val is None else f"{val:.4f}"


def _render_markdown(report: dict) -> str:
    lines = ["# V2 Fluid Phase Map and Proposition 9 Information Value", ""]
    lines.append(
        f"- Split: `{report['split']}` | Gate check (fast-gate cap 0): "
        f"`parse_fail={report['gate_check_fast_gate'].get('parse_failure_rate', float('nan')):.4f}`, "
        f"`passed={report['gate_check_fast_gate'].get('passed')}`"
    )
    lines.append(
        f"- Referral thresholds `tau`: `{report['referral_thresholds']}` | Delay cost `c={report['delay_cost']}`"
    )
    lines.append("")
    lines.append("## Phase Boundaries by Serving Configuration and Gate Regime")
    lines.append("")
    lines.append("| Partition | Gate Cap | Mode | Slots | Pool Frac | `rho_1` | `rho_2` | `rho_g` | `rho_hat` | Plateau |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for entry in report["runs"]:
        b = entry["boundaries"]
        gcap = "unrestricted" if entry["gate_max_cap"] is None else str(entry["gate_max_cap"])
        plat = f"[{_fmt_bound(b['rho_2'])}, {_fmt_bound(b['rho_g'])}]" if b.get("plateau_nonempty") else "empty"
        lines.append(
            f"| {entry['partition']} | {gcap} | {entry['mode']} | {entry['specialist_slots']} | "
            f"{entry['pool_fraction']:.2f} | {_fmt_bound(b['rho_1'])} | {_fmt_bound(b['rho_2'])} | "
            f"{_fmt_bound(b['rho_g'])} | {_fmt_bound(b['rho_hat'])} | {plat} |"
        )
    lines.append("")
    if report.get("prop9_information_value"):
        lines.append("## Proposition 9 Zero-ML Partition Information Value (`V*(P_f) - V*(P_c)`)")
        lines.append("")
        lines.append("| Comparison | Gate Cap | Mode | Slots | Pool | Mean Gain | Max Gain | Min Gain |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for block in report["prop9_information_value"]:
            gcap = "unrestricted" if block["gate_max_cap"] is None else str(block["gate_max_cap"])
            for label, stat in block["information_value"].items():
                lines.append(
                    f"| `{label}` | {gcap} | {block['mode']} | {block['specialist_slots']} | "
                    f"{block['pool_fraction']:.2f} | {stat['mean']:+.5f} | {stat['max']:+.5f} | {stat['min']:+.5f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel-run", type=Path, required=True, help="graded panel directory (holds plan.json and graded/)")
    parser.add_argument("--panel-dir", type=Path, required=True, help="benchmark panel directory (holds dev/ or heldout/ questions.jsonl)")
    parser.add_argument("--physics", type=Path, required=True, help="physics.json from probe-physics.py")
    parser.add_argument("--capacity", type=Path, default=None, help="optional capacity aggregate.json")
    parser.add_argument("--split", choices=benchmark.SPLITS, default="dev")
    parser.add_argument("--partition", choices=benchmark.PARTITION_SCHEMES, default="domain", help="primary partition for phase map")
    parser.add_argument(
        "--partitions",
        nargs="+",
        choices=benchmark.PARTITION_SCHEMES,
        default=None,
        help="optional list of partitions to evaluate for phase maps (overrides --partition)",
    )
    parser.add_argument("--gate-max-cap", default="0", help="fast-gate cap (default: 0) or 'none' for unrestricted gate")
    parser.add_argument("--compare-gate-regimes", action="store_true", help="evaluate both gate_max_cap=0 and unrestricted")
    parser.add_argument("--bound", action="store_true", help="compute T1 upper bound instead of prediction mode")
    parser.add_argument("--compare-modes", action="store_true", help="evaluate both prediction and T1 bound modes")
    parser.add_argument("--gate-pool-fraction", type=float, default=1.0, help="gate KV pool fraction (default: 1.0)")
    parser.add_argument("--memory-factor", type=float, default=None, help="override effective memory factor u in prediction mode")
    parser.add_argument("--delay-cost", type=float, default=0.0)
    parser.add_argument("--fallback-value", type=float, default=0.0)
    parser.add_argument("--referral-thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--setting", action="append", nargs=2, metavar=("SLOTS", "POOL_FRAC"))
    parser.add_argument("--loads", type=float, nargs="+", default=None)
    parser.add_argument("--skip-prop9", action="store_true", help="skip 4-partition Prop 9 information-value sweep")
    parser.add_argument("--out", type=Path, default=None, help="JSON output path (default: stdout)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="optional Markdown tables path")
    args = parser.parse_args(argv)

    panel_run = args.panel_run.expanduser().resolve()
    panel_dir = args.panel_dir.expanduser().resolve()
    physics_path = args.physics.expanduser().resolve()
    cap_path = args.capacity.expanduser().resolve() if args.capacity else None

    questions = _load_questions_map(panel_dir, args.split)
    rows = _load_panel_rows(panel_run, questions)
    probe = json.loads(physics_path.read_text(encoding="utf-8"))
    cap_agg = json.loads(cap_path.read_text(encoding="utf-8")) if cap_path else None

    partitions = list(args.partitions) if args.partitions else [args.partition]
    gate_caps = [0, None] if args.compare_gate_regimes else [_parse_gate_max_cap(args.gate_max_cap)]
    modes = [False, True] if args.compare_modes else [args.bound]
    settings = [(int(s), float(p)) for s, p in args.setting] if args.setting else list(DEFAULT_SETTINGS)
    taus = tuple(args.referral_thresholds)

    runs = []
    for part in partitions:
        for gcap in gate_caps:
            for bmode in modes:
                for slots, pfrac in settings:
                    runs.append(
                        _solve_setting(
                            rows,
                            questions,
                            probe,
                            cap_agg,
                            partition_scheme=part,
                            slots=slots,
                            pool_fraction=pfrac,
                            gate_pool_fraction=args.gate_pool_fraction,
                            gate_max_cap=gcap,
                            bound_mode=bmode,
                            memory_factor=args.memory_factor,
                            delay_cost=args.delay_cost,
                            fallback_value=args.fallback_value,
                            referral_thresholds=taus,
                            loads=args.loads,
                        )
                    )

    prop9_blocks = []
    if not args.skip_prop9:
        for gcap in gate_caps:
            for bmode in modes:
                ref_run = next(
                    r for r in runs if r["gate_max_cap"] == gcap and r["mode"] == ("bound" if bmode else "prediction")
                )
                eval_loads = args.loads if args.loads else ref_run["grid_loads"][::4]
                prop9_blocks.append(
                    _compute_prop9_info_value(
                        rows,
                        questions,
                        probe,
                        cap_agg,
                        slots=ref_run["specialist_slots"],
                        pool_fraction=ref_run["pool_fraction"],
                        gate_pool_fraction=args.gate_pool_fraction,
                        gate_max_cap=gcap,
                        bound_mode=bmode,
                        memory_factor=args.memory_factor,
                        delay_cost=args.delay_cost,
                        fallback_value=args.fallback_value,
                        referral_thresholds=taus,
                        eval_loads=eval_loads,
                    )
                )

    report = {
        "study": "v2-phase-map",
        "split": args.split,
        "partitions": partitions,
        "inputs_sha256": {
            "physics": hashlib.sha256(physics_path.read_bytes()).hexdigest(),
            **({"capacity": hashlib.sha256(cap_path.read_bytes()).hexdigest()} if cap_path else {}),
        },
        "gate_check_fast_gate": _to_jsonable(analysis.gate_check(rows, active_gate_caps=(0,))),
        "gate_check_unrestricted": _to_jsonable(analysis.gate_check(rows, active_gate_caps=None)),
        "referral_thresholds": list(taus),
        "delay_cost": args.delay_cost,
        "fallback_value": args.fallback_value,
        "runs": runs,
        "prop9_information_value": prop9_blocks,
    }

    if args.out is not None:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(out_path)
        print(f"compute-phase-map: wrote {out_path}", flush=True)
    else:
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False, allow_nan=False)
        sys.stdout.write("\n")

    if args.markdown_out is not None:
        md_path = args.markdown_out.expanduser().resolve()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(_render_markdown(report), encoding="utf-8")
        print(f"compute-phase-map: wrote {md_path}", flush=True)


if __name__ == "__main__":
    main()
