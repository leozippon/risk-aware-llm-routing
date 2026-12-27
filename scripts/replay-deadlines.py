#!/usr/bin/env python3
"""Replay paired deadline waves assuming shorter answer windows preserve the recorded prefix.

Validity is a forecast from the recorded parse status. A clipped answer that
loses tokens counts as invalid and incorrect. Slowdown factors change decode
times after planning. A memory overflow invalidates aggregate scores.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import runpy
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage import benchmark, judge
from triage.clipping import clipping_effects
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


def idle_diagnostic(offers, plans, law, pages):
    """Check whether the independent choices fit together at their full caps."""
    jobs, deadlines = [], []
    for offer, plan in zip(offers, plans, strict=True):
        if plan is None:
            continue
        cap, window = plan
        prompt = offer.prompt_think if cap else offer.prompt_zero
        jobs.append((prompt, cap + bool(cap) + window))
        deadlines.append(offer.deadline)
    peak, finish = calendar(jobs, law)
    prefill = sum(p for p, _ in jobs) / DEFAULT_PREFILL_RATE
    slack = min((d - t for d, t in zip(deadlines, finish, strict=True)), default=None)
    # Keep the prefill pause fixed while scaling every decode step together.
    multiplier = min(((d - prefill) / (t - prefill)
                      for d, t in zip(deadlines, finish, strict=True)), default=None)
    return {
        "admitted": len(jobs), "peak_pages": peak, "prefill_s": prefill,
        "jointly_feasible": len(jobs) <= SLOTS and peak <= pages and (slack is None or slack >= 0),
        "min_slack_s": slack, "critical_decode_multiplier": multiplier,
    }


def replay(waves, decisions, policy, pages, law, duration_factor):
    actual = StepLaw(law.step * duration_factor, law.slope * duration_factor)
    declined = clipped = truncated = lost_correct = thinking = 0
    late = hits = valid = invalid = overflow = cap_overflow = cap_late = 0
    clipping = Counter()
    full_window_overflow = False
    for (offers, outcomes), plans in zip(waves, decisions, strict=True):
        jobs, limits, served = [], [], []
        originals = []
        for offer, rows, plan in zip(offers, outcomes, plans, strict=True):
            if plan is None:
                declined += 1
                continue
            cap, window = plan
            row = rows[cap]
            originals.append(row)
            thinking += cap > 0
            clipped += window < benchmark.ANSWER_TOKENS[offer.domain]
            cut = row["answer_tokens"] > window
            truncated += cut
            lost_correct += cut and row["correct"]
            length = row["completion_tokens"] - max(0, row["answer_tokens"] - window)
            jobs.append((row["prompt_tokens"], length))
            limits.append((row["prompt_tokens"], cap + bool(cap) + window))
            served.append((offer.deadline, row["correct"] and not cut, row["parse_status"] == "valid" and not cut))

        peak, times = calendar(jobs, actual)
        worst, bounds = calendar(limits, law)
        # Freeze reasoning and admissions. Widen only the final answer windows.
        full = [(r["prompt_tokens"], r["completion_tokens"]) for r in originals]
        full_peak, full_times = calendar(full, actual)
        full_window_overflow |= full_peak > pages
        effects = clipping_effects(
            full=[z for _, z in full], clipped=[z for _, z in jobs],
            correct=[r["correct"] for r in originals], deadlines=[d for d, _, _ in served],
            prefill=sum(p for p, _ in jobs) / DEFAULT_PREFILL_RATE, step_law=actual,
        )
        clipping.update(effects)
        before = sum(r["correct"] and t <= d for r, t, (d, _, _) in zip(originals, full_times, served, strict=True))
        after = sum(q and t <= d for (d, q, _), t in zip(served, times, strict=True))
        if after - before != effects["rescued"] - effects["lost"]:
            raise RuntimeError("clipping decomposition disagrees with the independent calendar")
        overflow += peak > pages
        cap_overflow += worst > pages
        for (deadline, correct, parsed), t, bound in zip(served, times, bounds, strict=True):
            cap_late += bound > deadline
            if t > deadline:
                late += 1
            else:
                hits += correct
                valid += parsed
                invalid += not parsed
    if (policy == "guarded" or policy in LIVE["WAVE_POLICIES"]) and (cap_late or cap_overflow):
        raise RuntimeError("independent calendar refuted the admission check")
    return {
        "policy": policy, "pages": pages, "duration_factor": duration_factor, "offered": SLOTS * len(waves),
        "declined": declined, "thinking": thinking, "clipped_windows": clipped,
        "truncated": truncated, "truncated_correct": lost_correct,
        "cap_overflow_waves": cap_overflow, "cap_late": cap_late, "overflow_waves": overflow,
        "missed_including_declines": None if overflow else late + declined,
        "valid_on_time": None if overflow else valid,
        "invalid_on_time": None if overflow else invalid,
        "clipping_effects": None if overflow or full_window_overflow else dict(clipping),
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
    results, full_pool = [], {}
    for pages in (LIVE["PAGES"], LIVE["PAGES"] // 2, LIVE["PAGES"] // 4):
        for policy in LIVE["ALL_POLICIES"]:
            start = perf_counter()
            plans = [LIVE["choose_plans"](o, policy, law, scores, pages) for o, _ in waves]
            mean_ms = 1000 * (perf_counter() - start) / len(waves)
            if pages == LIVE["PAGES"]:
                full_pool[policy] = plans
            expected_hits = sum(
                scores[o.domain][plan]
                for (offers, _), decisions in zip(waves, plans, strict=True)
                for o, plan in zip(offers, decisions, strict=True)
                if plan is not None
            )
            for factor in (1.0, 0.8, 1.4):
                result = replay(waves, plans, policy, pages, law, factor)
                results.append(dict(result, mean_plan_ms=mean_ms, dev_expected_correct=float(expected_hits)))
    diagnostics = []
    for i, (offers, _) in enumerate(waves):
        idle = full_pool["idle"][i]
        entry = idle_diagnostic(offers, idle, law, LIVE["PAGES"])
        entry["wave"] = i + 1
        entry["action_mismatches_vs_idle"] = {
            policy: sum(a != b for a, b in zip(idle, full_pool[policy][i], strict=True))
            for policy in ("guarded", "joint", "reserve-first")
        }
        diagnostics.append(entry)
    print(json.dumps(dict(seed=args.seed, question_digest=digest, waves=args.waves, step=law.step,
                          slope=law.slope, results=results, full_pool_idle_diagnostics=diagnostics),
                     indent=2, allow_nan=False), file=output)


if __name__ == "__main__":
    # Some HiGHS builds write native diagnostics to stdout even in quiet mode.
    # Keep those on stderr and reserve the original stream for the JSON report.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as report:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        main(report)
