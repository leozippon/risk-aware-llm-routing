#!/usr/bin/env python3
"""Replay collected JSONL on Zenith; this script never calls a model server."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist, mean, stdev
import sys

# Also allow `python scripts/evaluate.py` from a checkout without an install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.control import CAPS, DEFAULT_CAPACITY, DEFAULT_GAMMA, GATE_CAP, POLICIES, Model, delay_cost, fit
from triage.data import question_id
from triage.inference import protocol_manifest
from triage.simulation import RequestResult, poisson_events, replay

DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_LOADS = (0.25, 0.75, 1.25, 2.0)
DEFAULT_REQUESTS = 1000
SLA_SECONDS = 10.0
# 97.5th percentiles of Student's t for 1 through 30 degrees of freedom.
T95 = (
    12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
    2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
    2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
)


def load_rows(content: bytes) -> dict[str, list[dict]]:
    """Read the collection's single row schema; reject overlapping questions."""
    splits: dict[str, list[dict]] = {split: [] for split in ("train", "calibration", "test")}
    ids = set()
    questions = set()
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            split, question, id_ = row["split"], row["question"], row["id"]
            if type(id_) not in (str, int) or not isinstance(question, str) or not question.strip():
                raise ValueError("expected a string or integer id and nonempty question")
            normalized = question_id(question)
            if id_ in ids or normalized in questions:
                raise ValueError("duplicate id or normalized question")
            if "gold" not in row or set(row["specialist"]) != {str(cap) for cap in CAPS}:
                raise ValueError("expected gold and one outcome for each specialist cap")
            if "unresolved" not in row["gate"]:
                raise ValueError("gate outcome is missing unresolved")
            for outcome in (row["gate"], *row["specialist"].values()):
                if not {"correct", "tokens", "seconds", "prompt_tokens"} <= outcome.keys():
                    raise ValueError("incomplete service outcome")
                timing = outcome.get("timing_mode", row.get("timing_mode", "isolated"))
                if timing not in ("isolated", "batch") or (split == "test" and timing != "isolated"):
                    raise ValueError("unknown timing mode or non-isolated held-out service time")
            splits[split].append(row)
            ids.add(id_)
            questions.add(normalized)
        except (KeyError, AttributeError, ValueError, TypeError) as error:
            raise ValueError(f"invalid collection row at line {line_number}: {error}") from error
    if any(not rows for rows in splits.values()):
        raise ValueError("the collection must contain train, calibration, and test rows")
    return splits


def _service_reference(rows: list[dict], tier: int) -> float:
    seconds = []
    for row in rows:
        obs = row["gate"] if tier == 0 else row["specialist"][str(CAPS[-1])]
        if obs.get("timing_mode", row.get("timing_mode", "isolated")) == "isolated":
            seconds.append(obs["seconds"])
    if not seconds:
        raise ValueError(f"no isolated full-cap calibration timings for tier {tier}")
    if any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0 for value in seconds):
        raise ValueError("calibration service seconds must be finite and positive")
    return mean(seconds)


def _quantile(sorted_values: list[float], probability: float) -> float:
    index = (len(sorted_values) - 1) * probability
    lo = math.floor(index)
    hi = math.ceil(index)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (index - lo)


def metrics(results: list[RequestResult]) -> dict[str, float]:
    latencies = sorted(r.latency for r in results)
    elapsed = max(r.completion_time for r in results)  # Clock starts at zero, before the first arrival.
    quality = 100.0 * mean(r.correct for r in results)
    cost = mean(delay_cost(delay) for delay in latencies)
    n = len(results)
    return {
        "elapsed_seconds": elapsed,
        "mean_quality": quality,
        "mean_delay_seconds": mean(latencies),
        "p95_delay_seconds": _quantile(latencies, 0.95),
        "p99_delay_seconds": _quantile(latencies, 0.99),
        "mean_cost": cost,
        "mean_net_value": quality - cost,
        "goodput": sum(r.correct and r.latency <= SLA_SECONDS for r in results) / elapsed,
        **{f"mode_{mode}_fraction": sum(r.mode == mode for r in results) / n for mode in ("G", "R", "S")},
        "referred_fraction": sum(r.referred for r in results) / n,
        **{f"chosen_depth_{cap}_fraction": sum(r.cap == cap for r in results) / n for cap in CAPS},
        **{
            f"used_depth_{cap}_fraction": sum(
                r.cap == cap and (r.mode == "S" or r.referred) for r in results
            ) / n for cap in CAPS
        },
    }


def mean_ci(values: list[float]) -> dict:
    """Two-sided 95% Student-t interval across independent seed replications."""
    df = len(values) - 1
    estimate = mean(values)
    if 1 <= df <= len(T95):
        critical = T95[df - 1]
    elif df > len(T95):
        z = NormalDist().inv_cdf(0.975)
        critical = z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
    else:
        raise ValueError("at least two seeds are required for a confidence interval")
    half_width = critical * stdev(values) / math.sqrt(len(values))
    return {"mean": estimate, "ci95": [estimate - half_width, estimate + half_width]}


def mechanism_sweep(model: Model, calibration: list[dict]) -> dict:
    """Hold the question and state fixed between both gamma arms.

    Only the generated-KV slope in the footprint is turned off. Prompt KV,
    linear decode time, and the state prices stay fixed. Score regions below
    describe the fitted binned policy, not the population or a dynamic optimum.
    """
    fixed = sorted(calibration, key=lambda row: str(row["id"]))[len(calibration) // 2]
    fixed_x = model.score(fixed["question"])
    edges = (0.0, *model.cuts, 1.0)
    service = tuple(_service_reference(calibration, tier) for tier in (0, 1))
    paths = {}
    for name, (gate_on, specialist_on) in {
        "joint": (True, True), "gate_only": (True, False), "specialist_only": (False, True),
    }.items():
        states = []
        for level in (0.0, 0.25, 0.75, 1.25, 2.0, 4.0):
            g, s = level * gate_on, level * specialist_on
            waits = (g * service[0], s * service[1])
            counts = (math.ceil(g), math.ceil(s))
            loads = (g / (1 + g), s / (1 + s))
            arms = {}
            for arm, flat in (("fitted_gamma", False), ("zero_gamma", True)):
                values = model.values_at(fixed_x, waits, loads, constant_footprint=flat)
                mode, cap = max(values, key=values.__getitem__)
                s_cap = max(CAPS, key=lambda depth: values["S", depth])
                regions = []
                for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
                    choice, _ = model.choose_at("space-time", lo, waits, counts, loads, constant_footprint=flat)
                    if choice == "R":
                        regions.append({"lo": lo, "hi": hi, "includes_hi": i == len(edges) - 2})
                arms[arm] = {
                    "fixed_question_mode": mode,
                    "fixed_question_depth": None if mode == "G" else cap,
                    "fixed_question_specialist_only_depth": s_cap,
                    "referral_score_regions": regions,
                }
            states.append({"level": level, "waits_seconds": waits, "counts": counts, "loads": loads, **arms})
        paths[name] = states
    return {"fixed_question_id": fixed["id"], "fixed_question_score": fixed_x, "paths": paths}


def evaluate(model: Model, test: list[dict], rates: list[float], seeds: list[int], count: int) -> list[dict]:
    settings = []
    for rate in rates:
        replicates = []
        for seed in seeds:
            events = poisson_events(test, rate, count, seed)
            replicates.append({
                "seed": seed,
                "policies": {
                    policy: metrics(replay(events, model, policy))
                    for policy in POLICIES
                },
            })
        keys = replicates[0]["policies"]["space-time"].keys()
        estimates = {
            policy: {
                key: mean_ci([rep["policies"][policy][key] for rep in replicates]) for key in keys
            } for policy in POLICIES
        }
        differences = {
            policy: {
                key: mean_ci([
                    rep["policies"]["space-time"][key] - rep["policies"][policy][key] for rep in replicates
                ]) for key in keys
            } for policy in POLICIES if policy != "space-time"
        }
        settings.append({
            "rate_per_second": rate,
            "requests_per_seed": count,
            "replicates": replicates,
            "policy_estimates": estimates,
            "paired_space_time_minus_comparator": differences,
        })
    return settings


def _write_json(path: Path, data: dict) -> str:
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="joint potential outcomes JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for aggregate.json and manifest.json")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS, help="arrivals per seed and rate")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--capacity-mib", type=float, nargs=2, default=DEFAULT_CAPACITY, metavar=("GATE", "SPECIALIST"))
    parser.add_argument("--gamma-mib-per-token", type=float, nargs=2, default=DEFAULT_GAMMA, metavar=("GATE", "SPECIALIST"))
    parser.add_argument("--rates", type=float, nargs="+", help="fixed arrivals per second instead of the registered load multipliers")
    args = parser.parse_args(argv)
    if len(args.seeds) < 5 or len(args.seeds) != len(set(args.seeds)):
        parser.error("provide at least five distinct seeds")
    if args.requests < 1:
        parser.error("requests must be positive")
    try:
        raw = args.rows.read_bytes()
        splits = load_rows(raw)
        calibration = splits["calibration"]
        reference_rate = 1.0 / _service_reference(calibration, 1)
        if args.rates is None:
            loads = DEFAULT_LOADS
            rates = [reference_rate * factor for factor in loads]
        else:
            loads, rates = None, args.rates
        if any(not math.isfinite(rate) or rate <= 0 for rate in rates) or len(rates) != len(set(rates)):
            raise ValueError("arrival rates must be distinct, finite, and positive")
        model = fit(splits["train"], calibration, capacity=args.capacity_mib, gamma=args.gamma_mib_per_token)
        mechanism = mechanism_sweep(model, calibration)
        runs = evaluate(model, splits["test"], rates, args.seeds, args.requests)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        aggregate_hash = _write_json(args.out_dir / "aggregate.json", {"runs": runs, "mechanism": mechanism})
        _write_json(args.out_dir / "manifest.json", {
            "input_file": args.rows.name,
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "aggregate_sha256": aggregate_hash,
            "split_sizes": {key: len(rows) for key, rows in splits.items()},
            "policies": POLICIES,
            "seeds": args.seeds,
            "requests_per_seed": args.requests,
            "load_multipliers": loads,
            "rates_per_second": rates,
            "calibration_full_depth_capacity_per_second": reference_rate,
            "gate_output_cap": GATE_CAP,
            "specialist_depth_caps": CAPS,
            "collection_protocol": protocol_manifest(),
            "kv_capacity_mib": model.capacity,
            "kv_growth_mib_per_token": model.gamma,
            "setup_seconds": model.setup,
            "decode_tokens_per_second": model.rate,
            "timing_fit": model.timing_fit,
            "score_coefficients": model.line,
            "score_bin_cuts": model.cuts,
            "fixed_policy_caps": {"specialist": CAPS[-1], "static-cascade": model.cascade_cap},
            "quadratic_delay_cost_coefficient": delay_cost(1.0),
            "sla_seconds": SLA_SECONDS,
            "start_and_drain": "empty at time zero, no warm-up exclusions, stop on last completion",
            "sampling": "Poisson arrivals; sample whole test rows with replacement and reuse them across policies within seed",
            "service": "one active per tier, no prefix reuse or batching; use recorded seconds for each cold visit",
            "routing_observations": "queued service predictions plus elapsed-adjusted active prediction; active KV reservation / capacity",
            "kv_accounting": "dense token-linear prompt plus maximum output; not vLLM allocator telemetry",
            "intervals": "95% Student-t across seed-level metrics or within-seed differences; spreads do not cover benchmark sampling error",
            "depth_denominator": "all arrivals; chosen includes planned R even if unused, used counts only specialist visits",
            "tail_quantiles": "linear interpolation within each seed, with requests_per_seed samples",
        })
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
