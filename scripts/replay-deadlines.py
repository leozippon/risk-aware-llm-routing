#!/usr/bin/env python3
"""Replay paired deadline waves assuming shorter answer windows preserve the recorded prefix.

Any truncated answer loses credit. Slowdown factors change decode times after
planning. A single memory overflow invalidates that policy's aggregate scores.
"""

import argparse
import json
import os
from pathlib import Path
import random
import runpy
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage import benchmark, judge
from triage.dispatch import Offer, REASONING_CAPS, fit_scores
from triage.physics import DEFAULT_PREFILL_RATE, StepLaw

LIVE = runpy.run_path(str(Path(__file__).with_name("run-deadlines.py")))
SLOTS, DEADLINES = LIVE["SLOTS"], LIVE["DEADLINES"]


def calendar(jobs, law):
    """All prefills first. Each event ends with a simultaneous release."""
    t = sum(prompt for prompt, _ in jobs) / DEFAULT_PREFILL_RATE
    previous = peak = 0
    finish = {}
    for end in sorted({length for _, length in jobs}):
        active = [p for p, z in jobs if z >= end]
        peak = max(peak, sum((p + end + 15) // 16 for p in active))
        t += (end - previous) * (law.step + law.slope * len(active))
        finish[end] = t
        previous = end
    return peak, [finish[z] for _, z in jobs]


def replay(waves, decisions, policy, pages, law, duration_factor):
    actual = StepLaw(law.step * duration_factor, law.slope * duration_factor)
    declined = clipped = truncated = lost_correct = thinking = 0
    late = hits = overflow = cap_overflow = cap_late = 0
    for (offers, outcomes), plans in zip(waves, decisions, strict=True):
        jobs, limits, served = [], [], []
        for offer, rows, plan in zip(offers, outcomes, plans, strict=True):
            if plan is None:
                declined += 1
                continue
            cap, window = plan
            row = rows[cap]
            thinking += cap > 0
            clipped += window < benchmark.ANSWER_TOKENS[offer.domain]
            cut = row["answer_tokens"] > window
            truncated += cut
            lost_correct += cut and row["correct"]
            length = row["completion_tokens"] - max(0, row["answer_tokens"] - window)
            jobs.append((row["prompt_tokens"], length))
            limits.append((row["prompt_tokens"], cap + bool(cap) + window))
            served.append((offer.deadline, row["correct"] and not cut))

        peak, times = calendar(jobs, actual)
        worst, bounds = calendar(limits, law)
        overflow += peak > pages
        cap_overflow += worst > pages
        for (deadline, correct), t, bound in zip(served, times, bounds, strict=True):
            cap_late += bound > deadline
            late += t > deadline
            hits += correct and t <= deadline
    if (policy == "guarded" or policy in LIVE["WAVE_POLICIES"]) and (cap_late or cap_overflow):
        raise RuntimeError("independent calendar refuted the admission check")
    return {
        "policy": policy, "pages": pages, "duration_factor": duration_factor, "offered": SLOTS * len(waves),
        "declined": declined, "thinking": thinking, "clipped_windows": clipped,
        "truncated": truncated, "truncated_correct": lost_correct,
        "cap_overflow_waves": cap_overflow, "cap_late": cap_late, "overflow_waves": overflow,
        "missed_including_declines": None if overflow else late + declined,
        "correct_on_time": None if overflow else hits,
    }


def main(output):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--heldout-run", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    # Fit the documented single-stream and 16-stream specialist speeds.
    slope = (1 / 39.8 - 1 / 47.2) / (SLOTS - 1)
    parser.add_argument("--step", type=float, default=1 / 47.2 - slope)
    parser.add_argument("--slope", type=float, default=slope)
    args = parser.parse_args()
    law = StepLaw(args.step, args.slope)
    questions, digest = benchmark.load_questions(args.panel, heldout=True)
    if not 1 <= args.waves <= len(questions) // SLOTS:
        parser.error("waves must fit the heldout panel without replacement")
    rows = {q["id"]: {} for q in questions}
    for domain in benchmark.DOMAINS:
        for cap in REASONING_CAPS:
            file = Path("graded") / f"specialist-cap{cap}-{domain}.jsonl.gz"
            if any(r["id"] in rows for r in judge.read_cell(args.dev_run / file)):
                raise ValueError("development and held-out questions overlap")
            for r in judge.read_cell(args.heldout_run / file):
                if cap in rows[r["id"]] or (r["domain"], r["cap"], r["tier"]) != (domain, cap, "specialist"):
                    raise ValueError("duplicate or mislabeled outcome")
                rows[r["id"]][cap] = r
    for q in questions:
        cells = rows[q["id"]]
        if set(cells) != set(REASONING_CAPS) or any(r["domain"] != q["domain"] for r in cells.values()):
            raise ValueError("held-out outcomes do not match the question panel")
    random.Random(args.seed).shuffle(questions)
    waves = []
    for offset in range(0, args.waves * SLOTS, SLOTS):
        sample = [rows[q["id"]] for q in questions[offset:offset + SLOTS]]
        offers = [
            Offer(r[0]["domain"], r[0]["prompt_tokens"], r[512]["prompt_tokens"], DEADLINES[i % len(DEADLINES)])
            for i, r in enumerate(sample, offset)
        ]
        waves.append((offers, sample))
    scores = fit_scores(args.dev_run)
    LIVE["wave_planners"]()
    results = []
    for pages in (LIVE["PAGES"], LIVE["PAGES"] // 2, LIVE["PAGES"] // 4):
        for policy in LIVE["ALL_POLICIES"]:
            start = perf_counter()
            plans = [LIVE["choose_plans"](o, policy, law, scores, pages) for o, _ in waves]
            mean_ms = 1000 * (perf_counter() - start) / len(waves)
            expected_hits = sum(
                scores[o.domain][plan]
                for (offers, _), decisions in zip(waves, plans, strict=True)
                for o, plan in zip(offers, decisions, strict=True)
                if plan is not None
            )
            for factor in (1.0, 0.8, 1.4):
                result = replay(waves, plans, policy, pages, law, factor)
                results.append(dict(result, mean_plan_ms=mean_ms, dev_expected_correct=float(expected_hits)))
    print(json.dumps(dict(seed=args.seed, question_digest=digest, waves=args.waves, step=law.step,
                          slope=law.slope, results=results), indent=2, allow_nan=False), file=output)


if __name__ == "__main__":
    # Some HiGHS builds write native diagnostics to stdout even in quiet mode.
    # Keep those on stderr and reserve the original stream for the JSON report.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as report:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        main(report)
