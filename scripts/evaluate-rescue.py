#!/usr/bin/env python3
"""Stress test deadline upgrades on disjoint graded panels.

Use --dev and --heldout for runs containing graded/ cells and --benchmark for the
archived 24-slot live routing-benchmark.json. The busy-window scenarios reuse
held-out workload telemetry. They measure throughput per running slot in the
old policy mix, not available time for a new request. All other budgets are
hypothetical. The gate answer is banked. A direct specialist gets back the
gate decode time at illustrative rates of 40 and 60 tokens/s. This replay
neither resimulates queues nor charges for prefill.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.integrate import trapezoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage import analysis, benchmark, judge, physics, rescue, serving  # noqa: E402

BUDGETS = {
    **{f"fixed-{b}": {b: 1.0} for b in (128, 640, 1152, 2176, 4224, 9216)},
    "interrupted": {0: 0.125, 640: 0.125, 1152: 0.75},
    "variable": {128: 0.25, 1152: 0.25, 2176: 0.25, 4224: 0.25},
}
POLICIES = ("gate", "direct", "direct-independent", "replace", "valid", "refer", "signed", "robust", "signed-same-cap")
BURST = "burst-0.27:160,1.6875:50,0.27:160"
TRACE_POLICIES = {"primal-dual", "two-price", "slot-only", "static-cascade", "jsq"}


def busy_windows(metrics: list[dict], seconds: int) -> list[int]:
    """Tile the 50-second burst from onset. Drop the incomplete final window.

    Linearly interpolate token counters and running counts. Include only windows
    with a running specialist at every scrape including both bracketing samples.
    Unsampled idle periods can still occur between scrapes.
    """
    j = physics.SPECIALIST
    time = np.array([m["t"] for m in metrics], dtype=float)
    running = np.array([m["state"][j][0] for m in metrics], dtype=float)
    tokens = np.array([m["generation_tokens_total"][j] for m in metrics], dtype=float)
    if not len(time) or not np.isfinite([time, running, tokens]).all() or np.any(np.diff(time) <= 0):
        raise ValueError("invalid specialist telemetry")
    if time[0] > 160 or time[-1] < 210:
        raise ValueError("telemetry does not cover the burst")
    budgets = []
    for start in range(160, 211 - seconds, seconds):
        end = start + seconds
        left = time.searchsorted(start, side="right") - 1
        right = time.searchsorted(end)
        span = slice(left, right + 1)
        if np.any(np.diff(time[span]) > 0.25) or np.any(np.diff(tokens[span]) < 0) or np.any(running[span] < 0):
            raise ValueError("gap or invalid counters in burst telemetry")
        if np.any(running[span] == 0):
            continue
        knots = np.r_[start, time[left + 1:right], end]
        slot_seconds = trapezoid(np.interp(knots, time, running), knots)
        before, after = np.interp([start, end], time, tokens)
        # Quantize to one 16-token KV page to avoid tiny completion cells.
        budgets.append(16 * int(seconds * (after - before) / slot_seconds / 16))
    return budgets


def trace_laws(report: dict) -> tuple[dict, dict]:
    """Give each eligible window equal weight across all five paired live policies."""
    cells = [c for c in report["cells"] if c["regime"] == BURST]
    if (report["mode"], report["split"], report["specialist_slots"], report["pool_fraction"], len(cells)) != (
        "live", "heldout", 24, 0.75, 1
    ):
        raise ValueError("expected the 24-slot live burst benchmark")
    policies = cells[0]["policies"]
    if set(policies) != TRACE_POLICIES:
        raise ValueError("need all five archived burst policies")
    laws, counts = {}, {}
    for seconds in (2, 6, 12):
        name = f"busy-{seconds}s"
        counts[name] = {}
        pooled = Counter()
        for policy, row in policies.items():
            live = row["live_measurement"]
            if live["termination"] != "finished" or live["failures"] or live["censored"]:
                raise ValueError("incomplete live burst cell")
            budgets = busy_windows(live["metrics"], seconds)
            counts[name][policy] = len(budgets)
            pooled.update(budgets)
        if not pooled:
            raise ValueError(f"no eligible windows for {name}")
        laws[name] = {b: n / pooled.total() for b, n in sorted(pooled.items())}
    return laws, counts


def load(run: Path) -> list[dict]:
    rows = []
    for domain in benchmark.DOMAINS:
        for tier, caps in (("gate", (0,)), ("specialist", serving.CAPS)):
            for cap in caps:
                cell = judge.read_cell(run / "graded" / f"{tier}-cap{cap}-{domain}.jsonl.gz")
                if not cell or any((r["domain"], r["tier"], r["cap"]) != (domain, tier, cap) for r in cell):
                    raise ValueError(f"empty or mislabeled cell for {tier}, {cap}, {domain}")
                rows.extend(cell)
    panel = analysis.pair_panel_rows(rows)
    for q in panel:
        if set(q["specialist"]) != set(map(str, serving.CAPS)) or any(
            s["domain"] != q["gate"]["0"]["domain"] for s in q["specialist"].values()
        ):
            raise ValueError("incomplete or inconsistent paired visits")
    return panel


def offers(panel: list[dict], cap: int, budget: dict[int, float], direct: bool) -> list[rescue.Offer]:
    # Collapse lengths with identical eligibility across the budget support.
    # The policy observes only this bucket, validity and the gate referral bit.
    support = sorted(budget)
    result = []
    for q in panel:
        g, s = q["gate"]["0"], q["specialist"][str(cap)]
        z = s["completion_tokens"]
        if direct:
            z = max(0, z - g["completion_tokens"] * 40 // 60)
        demand = next((b for b in support if b >= z), support[-1] + 1)
        mark = (analysis.is_unresolved(g), s["parse_status"] == "valid")
        gain = int(s["correct"]) - (0 if direct else int(g["correct"]))
        result.append(rescue.Offer((demand, mark), gain))
    return result


def acceptance(policy: str, sample: list[rescue.Offer], budget: dict[int, float]):
    if policy == "robust":
        return rescue.fit(sample, budget).accept
    if policy == "signed":
        # Under independence, accept all deliverable cells with positive net gain.
        return rescue.fit(sample, {max(budget): 1.0}).accept
    if policy in ("direct", "replace"):
        return None
    unresolved = (True,) if policy == "refer" else (False, True)
    return {(b, (u, True)) for b in budget for u in unresolved}


def evaluate(policy, panel, sample, accept, budget):
    if accept is not None:
        sample = [o if o.cell in accept else rescue.Offer(o.cell, 0) for o in sample]
    gain = rescue.score(sample, budget)
    gate = 0 if policy == "direct" else mean(q["gate"]["0"]["correct"] for q in panel)
    return {"worst": gate + gain.worst, "independent": gate + gain.independent}


def compare(dev: list[dict], heldout: list[dict], budget: dict[int, float]) -> dict:
    """Fit each domain separately and evaluate frozen policies on held-out questions.

    Signed and direct-independent choose caps under independence. Other policies
    optimize worst-case accuracy. Signed-same-cap changes only the acceptance
    rule after selecting the robust cap, isolating the effect of the cutoff.
    """
    results = {}
    for name in POLICIES:
        policy = "robust" if name == "signed-same-cap" else name.removesuffix("-independent")
        totals = Counter()
        caps = {}
        for domain in benchmark.DOMAINS:
            train = [q for q in dev if q["domain"] == domain]
            test = [q for q in heldout if q["domain"] == domain]
            if policy == "gate":
                accuracy = mean(q["gate"]["0"]["correct"] for q in test)
                scores = {"worst": accuracy, "independent": accuracy}
            else:
                criterion = "independent" if name in ("signed", "direct-independent") else "worst"
                candidates = []
                for cap in serving.CAPS:
                    sample = offers(train, cap, budget, policy == "direct")
                    accept = acceptance(policy, sample, budget)
                    value = evaluate(policy, train, sample, accept, budget)[criterion]
                    candidates.append((value, cap, accept))
                _, cap, accept = max(candidates, key=lambda item: item[0])
                caps[domain] = cap
                if name == "signed-same-cap":
                    accept = acceptance("signed", offers(train, cap, budget, False), budget)
                sample = offers(test, cap, budget, policy == "direct")
                scores = evaluate(policy, test, sample, accept, budget)
            for k, v in scores.items():
                totals[k] += len(test) * v / len(heldout)
        results[name] = {"caps": caps, **totals}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    laws, counts = trace_laws(json.loads(args.benchmark.read_bytes()))
    budgets = {**laws, **BUDGETS}
    dev, heldout = load(args.dev), load(args.heldout)
    if {q["id"] for q in dev}.intersection(q["id"] for q in heldout):
        raise ValueError("development and held-out questions overlap")
    print(json.dumps({
        "dev": len(dev), "heldout": len(heldout), "budgets": budgets,
        "trace": {"regime": BURST, "busy_windows": counts},
        "scores": {name: compare(dev, heldout, law) for name, law in budgets.items()},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
