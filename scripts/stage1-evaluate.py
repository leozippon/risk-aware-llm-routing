#!/usr/bin/env python3
"""Freeze a Stage 1 load manifest and replay a separate held-out scored export on Zenith."""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from math import ceil, floor, isfinite, sqrt
import os
from pathlib import Path
import re
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage.control import DELAY_COEFFICIENT
from triage.data import question_id
from triage.simulation import poisson_events
from triage.stage1.control import CAPS, POLICIES, fit
from triage.stage1.inference import protocol_manifest
from triage.stage1.panel import COUNTS, DOMAINS
from triage.stage1.simulation import replay

SEEDS = (1, 2, 3, 4, 5)
REQUESTS = 1000
SLA_SECONDS = 10.0
T95_DF4 = 2.7764451051977987
LOAD_MANIFEST = "load-manifest.json"
LOAD_DIGEST = "load-manifest.sha256"
STRUCTURAL = "structural.json"
EVALUATION = "evaluation.json"
KV_AXIS = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)
ARMS = ("fitted_gamma", "zero_gamma")


def _sha(data):
    return sha256(data).hexdigest()


def _json(data, *, indent=None):
    # One-line sorted form also matches stage1-collect.py's policy-header bytes.
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=indent) + "\n").encode()


def _write_new(path, raw):
    with path.open("xb") as out:
        out.write(raw)


def _design():
    return {
        "policies": list(POLICIES),
        "specialist_depth_caps": list(CAPS),
        "collection_protocol": protocol_manifest(),
        "seeds": list(SEEDS),
        "requests_per_seed": REQUESTS,
        "delay_cost_coefficient": DELAY_COEFFICIENT,
        "sla_seconds": SLA_SECONDS,
        "sampler_python": list(sys.version_info[:2]),
    }


def _sources():
    files = ("scripts/stage1-evaluate.py", "src/triage/control.py", "src/triage/data.py",
             "src/triage/simulation.py", "src/triage/stage1/control.py",
             "src/triage/stage1/inference.py", "src/triage/stage1/panel.py", "src/triage/stage1/simulation.py")
    return {key: _sha((ROOT / key).read_bytes()) for key in files}


def _keys(row):
    return row["id"], question_id(row["question"])


def load_rows(raw, allowed_splits, prior=()):
    """Read only the named scored splits; no filtering of unexpected rows."""
    ids, questions = set(), set()
    for row in prior:
        identity, normalized = _keys(row)
        ids.add(identity)
        questions.add(normalized)
    splits = {split: [] for split in allowed_splits}
    expected_caps = {str(cap) for cap in CAPS}
    for line_number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row[key], str) or not row[key].strip()
                for key in ("id", "split", "domain", "question")
            ):
                raise ValueError("expected id, split, domain, and question as nonempty strings")
            split, domain = row["split"], row["domain"]
            if split not in splits or domain not in DOMAINS:
                raise ValueError("unexpected split or domain")
            identity, normalized = _keys(row)
            if identity in ids or normalized in questions:
                raise ValueError("duplicate ID or normalized question across or within splits")
            gate, expert = row["gate"], row["specialist"]
            if type(gate["unresolved"]) is not bool or not isinstance(expert, dict) or set(expert) != expected_caps:
                raise ValueError("expected gate unresolved flag and all four specialist outcomes")
            for outcome in (gate, *expert.values()):
                if type(outcome["correct"]) is not bool or any(
                    type(outcome[key]) is not int or outcome[key] < 0 for key in ("prompt_tokens", "tokens")
                ):
                    raise ValueError("expected boolean correctness and nonnegative prompt/output counts")
            splits[split].append(row)
            ids.add(identity)
            questions.add(normalized)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"invalid scored row at line {line_number}: {exc}") from exc
    if any(not rows for rows in splits.values()):
        raise ValueError("each specified split must be nonempty")
    return splits


def _read_object(raw, name):
    try:
        obj = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid Stage 1 {name} JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"expected a Stage 1 {name} JSON object")
    return obj


def _scoring_marker(scored_path, phase):
    marker_path = scored_path.with_name(f"{phase}.scoring.json")
    raw = marker_path.read_bytes()
    marker = _read_object(raw, marker_path.name)
    schema = marker.get("schema")
    if type(schema) is not int or schema != 1 or marker.get("phase") != phase:
        raise ValueError(f"{marker_path.name}: scoring marker schema or phase mismatch")
    for key in ("inputs_sha256", "outputs_sha256", "rows_by_split"):
        if not isinstance(marker.get(key), dict):
            raise ValueError(f"{marker_path.name}: expected an object for {key}")
    return marker, _sha(raw)


def _scored_bytes(path, phase, marker):
    raw = path.read_bytes()
    if _sha(raw) != marker["outputs_sha256"].get(f"{phase}.scored.jsonl"):
        raise ValueError(f"{phase} scored export SHA-256 mismatch with scoring marker")
    return raw


def _registered_rows(raw, marker, splits, prior=()):
    rows = load_rows(raw, splits, prior)
    for split, items in rows.items():
        if Counter(row["domain"] for row in items) != {domain: COUNTS[split] for domain in DOMAINS}:
            raise ValueError(f"{split} requires exactly {COUNTS[split]} scored questions per domain")
    declared = marker["rows_by_split"]
    if any(type(n) is not int for n in declared.values()) or declared != {split: len(items) for split, items in rows.items()}:
        raise ValueError("scoring marker row counts do not match the scored export")
    return rows


def _verified_development(path):
    marker, marker_hash = _scoring_marker(path, "dev")
    inputs = marker["inputs_sha256"]
    for key in ("panel_manifest", "raw_responses"):
        digest = inputs.get(key)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"dev.scoring.json: missing or invalid {key} SHA-256")
    raw = _scored_bytes(path, "dev", marker)
    splits = _registered_rows(raw, marker, ("train", "calibration"))
    return raw, splits, {
        "dev_marker_sha256": marker_hash,
        "panel_manifest_sha256": inputs["panel_manifest"],
        "dev_raw_responses_sha256": inputs["raw_responses"],
    }


def _fit_development(splits, physics_raw):
    return fit(splits["train"], splits["calibration"], _read_object(physics_raw, "physics"))


def _reference(model, calibration):
    points = sorted((model.score(row["domain"], row["question"]), row["id"]) for row in calibration)
    rank = ceil(0.9 * len(points))
    score, identity = points[rank - 1]
    return {"id": identity, "score": score, "class_index": bisect_right(model.cuts, score),
            "nearest_rank": rank, "calibration_size": len(points)}


def _loads(model):
    loads = model.loads()
    live, sim = loads["live_rates"], loads["sim_rates"]
    if (set(live) != {"light", "expert", "dual"} or not set(live.values()) <= set(sim)
            or len(sim) != len(set(sim)) or any(not isfinite(rate) or rate <= 0 for rate in sim)):
        raise ValueError("invalid registered Stage 1 arrival rates")
    return loads


def _fit_config(model, splits):
    return {
        "split_sizes": {key: len(rows) for key, rows in splits.items()},
        "score_cuts": list(model.cuts),
        "representative": _reference(model, splits["calibration"]),
        "score_line": {key: getattr(model.line, key) for key in ("math_intercept", "code_intercept", "slope")},
        "static_cascade_cap": model.cascade_cap,
        "physics": [{key: getattr(tier, key) for key in (
            "gamma", "capacity", "setup", "fixed", "block_tokens", "max_num_seqs"
        )} for tier in model.tiers],
    }


def structure(model, calibration):
    """Compare both controllers at the same scores and independent tier states."""
    representative = _reference(model, calibration)
    edges = (0.0, *model.cuts, 1.0)
    regions = [
        {"class_index": i, "lo": lo, "hi": hi, "includes_hi": i == len(edges) - 2,
         "calibration_count": sum(
             bisect_right(model.cuts, model.score(row["domain"], row["question"])) == i for row in calibration
         )}
        for i, (lo, hi) in enumerate(zip(edges, edges[1:]))
    ]
    points = {f"class_{r['class_index']}": r["lo"] for r in regions}
    points["representative"] = representative["score"]

    def compare(state):
        arms = {}
        for arm in ARMS:
            decisions = {}
            for name, score in points.items():
                values = model.values_at(score, state, constant_footprint=arm == "zero_gamma")
                mode, cap = max(values, key=values.__getitem__)
                direct = max(CAPS, key=lambda c: values["S", c])
                decisions[name] = {"mode": mode, "cap": None if mode == "G" else cap,
                                   "value": values[mode, cap], "direct_s_cap": direct,
                                   "direct_s_value": values["S", direct]}
            arms[arm] = {"decisions": decisions, "referral_classes": [
                r["class_index"] for r in regions if decisions[f"class_{r['class_index']}"]["mode"] == "R"
            ]}
        return {"state": state, "arms": arms}

    def tier_axis(tier, queued):
        return [(min(tier.max_num_seqs, 2), tier.max_num_seqs if queued else 0, kv)
                if kv else (0, 0, 0.0) for kv in KV_AXIS]

    slices = {}
    for queued in (False, True):
        g, e = [tier_axis(t, queued) for t in model.tiers]
        grid = [[compare((gate, expert)) for expert in e] for gate in g]
        switches = []
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                for axis, a, b in (("gate", i + 1, j), ("specialist", i, j + 1)):
                    if max(a, b) == len(KV_AXIS):
                        continue
                    for arm in ARMS:
                        for name, left in cell["arms"][arm]["decisions"].items():
                            right = grid[a][b]["arms"][arm]["decisions"][name]
                            fields = ("mode", "cap", "direct_s_cap")
                            changed = {key: [left[key], right[key]] for key in fields if left[key] != right[key]}
                            if changed:
                                switches.append({"axis": axis, "from_index": [i, j], "to_index": [a, b],
                                                 "arm": arm, "score_point": name, "changes": changed})
        slices["queued" if queued else "no_waiting"] = {"grid": grid, "adjacent_switches": switches}
    return {
        "score_regions": regions, "representative": representative, "score_points": points,
        "kv_fraction_axis": list(KV_AXIS),
        "grid_order": "gate KV fraction by row, specialist KV fraction by column",
        "slices": slices,
        "interpretation": "Fixed-state grid, not a distribution of visited or necessarily attainable states. "
                          "A tier is idle at the zero endpoint; at positive KV fractions its counts stay fixed within a slice. "
                          "Zero gamma deletes only the generated-token quadratic charge in the controller. "
                          "Switches are differences between adjacent sampled cells, not estimates of thresholds.",
        "price_and_wait": "Each tier forecasts rate at min(max_num_seqs, running+1). "
                          "Free places are bounded by sequence slots and free KV divided by mean prompt memory. "
                          "Wait is the excess ahead-of-arrival count divided by nominal throughput, including the arrival. "
                          "Price = 2 * delay_cost_coefficient * (wait + KV fraction * singleton reference seconds) / capacity. "
                          "The controller does not forecast the realized referral snapshot or optimize the dynamic system.",
    }


def freeze(dev_path, physics_path, out):
    for name in (STRUCTURAL, LOAD_MANIFEST, LOAD_DIGEST):
        if (out / name).exists():
            raise ValueError("refusing to replace an earlier Stage 1 freeze")
    dev_raw, splits, scoring = _verified_development(dev_path)
    physics_raw = physics_path.read_bytes()
    model = _fit_development(splits, physics_raw)
    mechanism = _json(structure(model, splits["calibration"]), indent=2)
    manifest = {
        "schema": 1,
        "study": "stage1-shared-pool",
        "design": _design(),
        "sources_sha256": _sources(),
        "inputs_sha256": {"dev_scored": _sha(dev_raw), "physics": _sha(physics_raw)},
        "scoring": scoring,
        "fitted": _fit_config(model, splits),
        "loads": _loads(model),
        "structural_sha256": _sha(mechanism),
    }
    raw = _json(manifest)
    _write_new(out / STRUCTURAL, mechanism)
    _write_new(out / LOAD_MANIFEST, raw)
    _write_new(out / LOAD_DIGEST, (_sha(raw) + "\n").encode())  # Commit marker written last.
    return manifest


def _verify_frozen(dev_path, physics_path, frozen):
    raw = (frozen / LOAD_MANIFEST).read_bytes()
    digest = _sha(raw)
    if (frozen / LOAD_DIGEST).read_text().strip() != digest:
        raise ValueError("load manifest hash mismatch")
    manifest = _read_object(raw, "load manifest")
    if (manifest.get("schema") != 1 or manifest.get("study") != "stage1-shared-pool"
            or manifest.get("design") != _design()
            or manifest.get("sources_sha256") != _sources()):
        raise ValueError("frozen Stage 1 design or source hashes mismatch")
    if _sha((frozen / STRUCTURAL).read_bytes()) != manifest["structural_sha256"]:
        raise ValueError("structural report hash mismatch")
    dev_raw, splits, scoring = _verified_development(dev_path)
    physics_raw = physics_path.read_bytes()
    if manifest["inputs_sha256"] != {"dev_scored": _sha(dev_raw), "physics": _sha(physics_raw)}:
        raise ValueError("frozen development or physics hash mismatch")
    if manifest.get("scoring") != scoring:
        raise ValueError("frozen development scoring marker or panel hash mismatch")
    model = _fit_development(splits, physics_raw)
    if _loads(model) != manifest["loads"] or _fit_config(model, splits) != manifest["fitted"]:
        raise ValueError("refitted controller or registered rates mismatch")
    return splits, model, manifest, digest


def _quantile(values, prob):
    index = (len(values) - 1) * prob
    lo, hi = floor(index), ceil(index)
    return values[lo] + (index - lo) * (values[hi] - values[lo])


def metrics(results, elapsed):
    delays = sorted(row["delay"] for row in results)
    n = len(results)
    quality = 100.0 * sum(row["correct"] for row in results) / n
    cost = mean(DELAY_COEFFICIENT * d**2 for d in delays)
    return {
        "elapsed_seconds": elapsed,
        "drain_seconds": elapsed - results[-1]["arrival"],
        "mean_quality": quality,
        "mean_cost": cost,
        "mean_net_value": quality - cost,
        "mean_delay_seconds": mean(delays),
        "p95_delay_seconds": _quantile(delays, 0.95),
        "p99_delay_seconds": _quantile(delays, 0.99),
        "goodput": sum(r["correct"] and r["delay"] <= SLA_SECONDS for r in results) / elapsed,
        **{f"mode_{mode}_fraction": sum(r["mode"] == mode for r in results) / n for mode in ("G", "R", "S")},
        "referred_fraction": sum(r["referred"] for r in results) / n,
        **{f"chosen_depth_{cap}_fraction": sum(
            r["mode"] != "G" and r["cap"] == cap for r in results
        ) / n for cap in CAPS},
        **{f"used_depth_{cap}_fraction": sum(
            (r["mode"] == "S" or r["referred"]) and r["cap"] == cap for r in results
        ) / n for cap in CAPS},
    }


def _ci(values):
    estimate = mean(values)
    half_width = T95_DF4 * stdev(values) / sqrt(len(SEEDS))
    return {"mean": estimate, "ci95": [estimate - half_width, estimate + half_width]}


def evaluate(model, heldout, rates, *, count=REQUESTS):
    runs = []
    for rate in rates:
        replicates = []
        for seed in SEEDS:
            events = poisson_events(heldout, rate, count, seed)
            policies = {}
            for policy in POLICIES:
                results, pressure = replay(events, model, policy)
                policies[policy] = {"metrics": metrics(results, pressure["elapsed_seconds"]), "pressure": pressure}
            replicates.append({"seed": seed, "policies": policies})
        by_policy = {policy: [rep["policies"][policy]["metrics"] for rep in replicates] for policy in POLICIES}
        keys = by_policy["space-time"][0].keys()
        runs.append({
            "rate_per_second": rate,
            "requests_per_seed": count,
            "replicates": replicates,
            "policy_estimates": {
                policy: {key: _ci([result[key] for result in reps]) for key in keys}
                for policy, reps in by_policy.items()
            },
            "paired_space_time_minus_comparator": {
                policy: {key: _ci([base[key] - other[key] for base, other in zip(by_policy["space-time"], reps)])
                         for key in keys}
                for policy, reps in by_policy.items() if policy != "space-time"
            },
        })
    return runs


def heldout_report(dev_path, physics_path, frozen, test_path, out):
    if (out / EVALUATION).exists():
        raise ValueError("refusing to replace an earlier Stage 1 evaluation")
    splits, model, manifest, digest = _verify_frozen(dev_path, physics_path, frozen)
    marker, marker_hash = _scoring_marker(test_path, "test")
    inputs = marker["inputs_sha256"]
    if inputs.get("policy_header_sha256") != digest:
        raise ValueError("test.scoring.json: policy header does not match the load manifest")
    if inputs.get("panel_manifest") != manifest["scoring"]["panel_manifest_sha256"]:
        raise ValueError("test.scoring.json: panel manifest does not match frozen development scoring")
    if inputs.get("frozen_dev_responses_sha256") != manifest["scoring"]["dev_raw_responses_sha256"]:
        raise ValueError("test.scoring.json: capture does not match frozen development responses")
    test_raw = _scored_bytes(test_path, "test", marker)
    test = _registered_rows(test_raw, marker, ("test",), prior=[*splits["train"], *splits["calibration"]])["test"]
    report = {
        "schema": 1, "study": "stage1-shared-pool", "load_manifest_sha256": digest,
        "heldout_sha256": _sha(test_raw), "heldout_scoring_sha256": marker_hash,
        "panel_manifest_sha256": inputs["panel_manifest"],
        "split_sizes": {**manifest["fitted"]["split_sizes"], "test": len(test)},
        "design": manifest["design"], "loads": manifest["loads"],
        "sampling": "Paired Poisson gaps and whole held-out rows with replacement; same seed and draws across policies, "
                    "same marks and rate-scaled gaps across rates. Clock starts empty at zero and includes full drain.",
        "intervals": "95% Student-t over five seed metrics or within-seed differences, conditional on this finite panel.",
        "tails": "P95/P99 are linearly interpolated within each finite trace, not stationary percentiles.",
        "depth_denominator": "All arrivals. Chosen includes planned referral depth; used counts specialist visits only.",
        "pressure": "Time-weighted from zero through final completion; near full means allocated KV >= 90% of the finite tier pool. "
                    "Simultaneous pressure means each tier has waiting work or is near full at the same time. "
                    "Recompute and prefill seconds are sums over visits, not wall-clock seconds.",
        "allocator": "Paged prompt and decode allocation with FCFS admission, per-resident-batch decode rates, "
                     "fixed concurrent cold prefills, and newest-resident eviction on page growth conflicts. "
                     "Admissions wait for a tier completion after an eviction; resume rebuilds the retained prefix. "
                     "The model does not reproduce vLLM scheduling or its victim ordering.",
        "runs": evaluate(model, test, manifest["loads"]["sim_rates"]),
    }
    _write_new(out / EVALUATION, _json(report, indent=2))
    return report


def _artifact_dir():
    dest = Path(os.environ["ROUTING_RUN_DIR"]).resolve(strict=True)
    runs = Path("/personal_fast_storage/routing-stage1/runs").resolve(strict=True)
    if (not dest.is_dir() or dest.name != "artifacts" or dest.parent.parent != runs
            or dest.parent / "checkout" != ROOT or dest.stat().st_mode & 0o777 != 0o700
            or dest.stat().st_uid != os.getuid()):
        raise ValueError("Zenith private Stage 1 custom-entry checkout and artifact directory required")
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    stages = {
        "freeze": "freeze using development and physics only",
        "verify": "verify a freeze before held-out capture, without opening any held-out file",
        "test": "verify a freeze and replay strictly held-out responses",
    }
    for stage, help_text in stages.items():
        command = sub.add_parser(stage, help=help_text)
        command.add_argument("input_dir", type=Path, help="directory with dev.scored.jsonl, dev.scoring.json and physics.json")
        command.add_argument("--dev", type=Path, help="override dev.scored.jsonl; dev.scoring.json must be beside it")
        command.add_argument("--physics", type=Path, help="override the physics.json path")
        if stage != "freeze":
            command.add_argument("--frozen-dir", type=Path, required=True, help="artifact directory of the freeze job")
        if stage == "test":
            command.add_argument("--heldout", type=Path, help="override test.scored.jsonl; test.scoring.json must be beside it")
    args = parser.parse_args(argv)
    try:
        dev = args.dev or args.input_dir / "dev.scored.jsonl"
        physics = args.physics or args.input_dir / "physics.json"
        if args.stage == "verify":
            _verify_frozen(dev, physics, args.frozen_dir)
            print("Stage 1 freeze verified")
            return
        os.umask(0o077)
        out = _artifact_dir()
        if args.stage == "freeze":
            freeze(dev, physics, out)
        else:
            test_path = args.heldout or args.input_dir / "test.scored.jsonl"
            heldout_report(dev, physics, args.frozen_dir, test_path, out)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
