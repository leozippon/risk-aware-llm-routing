#!/usr/bin/env python3
"""Explore which tier resource binds, on Stage 1 development responses only.

Two estimates are produced. ``in-sample`` fits the score line and moments on all
development questions and replays the same questions. ``cross-fit`` fits both on one
registered development split and replays the other, then swaps, and averages the two
replays of each seed. Neither is held-out evidence.

Load 1 is the arrival rate at which the idle-optimal action of every development
question just fills the most loaded tier, counting slots or KV, whichever is tighter.
Slot limits apply to both tiers. Above eight streams the per-stream rate stays at the
eight-stream measurement, which extrapolates the hardware probe.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import runpy
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage.simulation import poisson_events
from triage.stage1.control import CAPS, estimate
from triage.stage1.simulation import replay, run
from triage.stage1.workload import POLICIES, Dispatcher, expected_work

EVALUATE = runpy.run_path(str(ROOT / "scripts/stage1-evaluate.py"))
COEFFICIENTS = (0.01, 0.003, 0.001, 0.0003)
SLOTS = (8, 16, 32)
POOLS = (0.5, 1.0, 2.0)  # specialist KV relative to the measured pool
LOADS = (0.5, 0.8, 1.0, 1.3)
SEEDS = EVALUATE["SEEDS"]
ARRIVALS = 1000
EXISTING = ("mean-cmu", "static-triage", "static-cascade", "least-kv")
FIXED_CAPS = {f"shortest-delay-{cap}": cap for cap in CAPS}
ARMS = (*(p for p in POLICIES if p != "shortest-delay"), *FIXED_CAPS, *EXISTING)
FOLDS = ("all", "fit-calibration", "fit-train")
IDLE = ((0, 0, 0.0), (0, 0, 0.0))


def fitted(splits, physics, fold, coefficient, slots, pool):
    """Return the model at one hardware setting and the questions to replay."""
    train, calibration = splits["train"], splits["calibration"]
    source, target = {"all": (train + calibration,) * 2, "fit-calibration": (calibration, train),
                      "fit-train": (train, calibration)}[fold]
    model = estimate(source, source, physics, coefficient)
    gate, expert = model.tiers
    return replace(model, tiers=(replace(gate, max_num_seqs=slots), replace(
        expert, max_num_seqs=slots, capacity=expert.capacity * pool))), target


def capacity(model, rows):
    """Load 1 in requests per second; see the module docstring."""
    work = [[0.0, 0.0], [0.0, 0.0]]
    for row in rows:
        x = model.score(row["domain"], row["question"])
        values = model.values_at(x, IDLE)
        mode, cap = max(values, key=values.__getitem__)
        cell = model.cells[bisect_right(model.cuts, x)]
        visits = [] if mode == "S" else [(0, cell.gate)]
        if mode != "G":
            depth = cell.depths[CAPS.index(cap)]
            visits.append((1, depth.all if mode == "S" else depth.unresolved))
        for j, visit in visits:
            work[j] = [a + b for a, b in zip(work[j], expected_work(visit, model.tiers[j]))]
    return len(rows) / max(max(s / t.max_num_seqs, k / t.capacity) for (s, k), t in zip(work, model.tiers))


def trace(model, events, arm):
    if arm in EXISTING:
        results, pressure = replay(events, model, arm)
    else:
        policy = "shortest-delay" if arm in FIXED_CAPS else arm
        results, pressure = run(events, model.tiers, Dispatcher(model, policy, FIXED_CAPS.get(arm)))
    delays = sorted(r["delay"] for r in results)
    quality = 100 * mean(r["correct"] for r in results)
    classes = [bisect_right(model.cuts, model.score(row["domain"], row["question"])) for _, row in events]
    metrics = {
        "net": quality - model.delay_coefficient * mean(d * d for d in delays), "quality": quality,
        "mean_delay": mean(delays),
        "p95": EVALUATE["_quantile"](delays, 0.95), "p99": EVALUATE["_quantile"](delays, 0.99),
    }
    for tier, limits in zip(("gate", "specialist"), model.tiers):
        p = pressure["tiers"][tier]
        metrics.update({f"{tier}_slots": p["mean_running"] / limits.max_num_seqs, f"{tier}_kv": p["mean_kv_fraction"],
                        f"{tier}_queued": p["queued_fraction"], f"{tier}_preemptions": p["preemptions"]})
    actions = Counter(f"{k}:{r['mode']}{r['cap']}" for k, r in zip(classes, results))
    return {"metrics": metrics, "actions": dict(actions)}


def simulate(job):
    splits, physics, fold, setting, load, seed = job
    rate = load * capacity(*fitted(splits, physics, "all", *setting))
    model, rows = fitted(splits, physics, fold, *setting)
    events = poisson_events(rows, rate, ARRIVALS, seed)
    return {"fold": fold, "setting": setting, "load": load, "seed": seed, "rate": rate,
            "arms": {arm: trace(model, events, arm) for arm in ARMS}}


def summarize(records):
    """Per setting, load and estimate: metrics by seed, and two-resource minus each arm."""
    cells = {}
    for r in records:
        kind = "in-sample" if r["fold"] == "all" else "cross-fit"
        cells.setdefault((kind, r["setting"], r["load"], r["rate"]), {}).setdefault(r["seed"], []).append(r["arms"])
    out = []
    for (kind, setting, load, rate), seeds in sorted(cells.items()):
        by_arm = {arm: [{key: mean(fold[arm]["metrics"][key] for fold in folds) for key in folds[0][arm]["metrics"]}
                        for _, folds in sorted(seeds.items())] for arm in ARMS}
        actions = {arm: sum((Counter(fold[arm]["actions"]) for folds in seeds.values() for fold in folds), Counter())
                   for arm in ARMS}
        base = by_arm["two-resource"]
        out.append({
            "estimate": kind, **dict(zip(("coefficient", "slots", "pool"), setting)), "load": load, "rate": rate,
            "arms": {arm: {"by_seed": reps, "actions": dict(actions[arm]),
                           "two_resource_minus": {key: EVALUATE["_ci"]([a[key] - b[key] for a, b in zip(base, reps)])
                                                  for key in ("net", "quality", "p95", "p99")}}
                     for arm, reps in by_arm.items()}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dev", type=Path, help="dev.scored.jsonl, with dev.scoring.json beside it")
    parser.add_argument("physics", type=Path)
    parser.add_argument("out", type=Path, help="existing private directory outside the repository")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args(argv)
    out = args.out.resolve(strict=True)
    if out.is_relative_to(ROOT) or out.stat().st_mode & 0o077:
        parser.error("the output directory must be private and outside the repository")
    os.umask(0o077)
    _, splits, _ = EVALUATE["_verified_development"](args.dev)
    physics = json.loads(args.physics.read_bytes())
    jobs = [(splits, physics, fold, setting, load, seed) for setting in product(COEFFICIENTS, SLOTS, POOLS)
            for load, seed, fold in product(LOADS, SEEDS, FOLDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        summary = summarize(pool.map(simulate, jobs))
    with (out / "resource-sweep.json").open("x") as stream:
        json.dump(summary, stream)


if __name__ == "__main__":
    main()
