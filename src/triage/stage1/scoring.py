"""Private Stage 1 judging and paired, descriptive calibration summaries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from itertools import combinations
from math import ceil, floor, isfinite
from pathlib import Path
from random import Random
from statistics import fmean, pvariance
from typing import Any

from . import inference, judge, panel

SPECIALIST_DEPTHS = {str(depth): depth for depth in inference.DEPTHS}
ARMS = ("gate", *SPECIALIST_DEPTHS)
BOOTSTRAP_SEED = 91501
BOOTSTRAP_REPLICATES = 2000


class GradeError(RuntimeError):
    """Infrastructure or unusable benchmark data; no accuracy measurement exists."""


def grade(domain: str, text: str, label: Mapping[str, Any], runtime_dir: str | Path) -> dict:
    """Grade decoded final text only; never use it or the label for routing.

    Returns boolean ``correct`` and ``parseable`` and a string ``diagnostic``.
    Code additionally returns ``passed_tests`` and ``total_tests``. The caller
    must provision and smoke-check the trusted WASI runtime before judging code.
    Invalid labels and unscored judge results raise ``GradeError``.
    """
    if domain not in panel.DOMAINS or not isinstance(text, str):
        raise ValueError("expected a supported domain and decoded final text")
    if not isinstance(label, Mapping):
        raise GradeError("invalid panel label")
    if domain == "math":
        answer = label.get("answer")
        if not isinstance(answer, str):
            raise GradeError("invalid math label")
        try:
            correct = panel.score_math(text, answer)
        except ValueError:
            raise GradeError("invalid math label") from None
        parseable = panel.extract_math_answer(text) is not None
        return {"correct": correct, "parseable": parseable,
                "diagnostic": "accepted" if correct else "wrong_answer" if parseable else "unparseable"}
    cases = label.get("cases")
    if not isinstance(cases, list):
        raise GradeError("invalid code label: expected a case array")
    result = judge.score_code(text, cases, runtime_dir)
    if not result.scored:
        raise GradeError(f"WASI scoring failed: {result.diagnostic}")
    return {"correct": result.correct, "parseable": result.readable is True, "diagnostic": result.diagnostic,
            "passed_tests": result.passed_tests, "total_tests": result.total}


def _prepare(raw: object, domain: str, depth: int, origins: set[str], *, gate: bool) -> tuple[str, dict]:
    if not isinstance(raw, dict) or "correct" not in raw or raw["correct"] is not None:
        raise ValueError("expected an unscored response object")
    if not all(isinstance(raw.get(key), str) for key in ("text", "raw_text")):
        raise ValueError("expected decoded final and raw text")
    flags = ("format_valid", "reasoning_budget_reached", "final_budget_reached") + (("unresolved",) if gate else ())
    if any(type(raw.get(key)) is not bool for key in flags):
        raise ValueError("missing or nonboolean capture flags")
    counts = ("prompt_tokens", "tokens", "reasoning_tokens", "final_tokens")
    if any(type(raw.get(key)) is not int for key in counts):
        raise ValueError("missing or noninteger capture token counts")
    prompt, tokens, reasoning, final = (raw[key] for key in counts)
    final_cap = inference.FINAL_TOKENS[domain]
    if (not 0 < prompt <= panel.PROMPT_MAX_TOKENS or not 0 <= reasoning <= depth or not 1 <= final <= final_cap
            or tokens != reasoning + bool(depth) + final
            or raw["reasoning_budget_reached"] != (depth > 0 and reasoning == depth)
            or raw["final_budget_reached"] != (final == final_cap)):
        raise ValueError("inconsistent prompt, reasoning, closure, or final token counts")
    ids = raw.get("output_token_ids")
    if not isinstance(ids, list) or len(ids) != tokens or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("invalid output token ID count or type")

    status = "valid" if raw["format_valid"] else "budget_failure" if final == final_cap else "format_failure"
    metrics = {key: raw[key] for key in (*flags, *counts)}
    metrics.update(reasoning_budget=depth, final_budget=final_cap, status=status)
    for key, expected in (("reasoning_budget", depth), ("final_budget", final_cap), ("reasoning_closed", bool(depth)),
                          ("cached_prompt_tokens", 0), ("status", status)):
        if key in raw:
            if type(raw[key]) is not type(expected) or raw[key] != expected:
                raise ValueError(f"inconsistent capture {key}")
            metrics[key] = raw[key]
    if "seconds" in raw:
        seconds = raw["seconds"]
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
            raise ValueError("invalid capture request seconds")
        metrics["seconds"] = seconds
    if "finish_reason" in raw:
        if not (raw["finish_reason"] == "stop" or (raw["finish_reason"] == "length" and final == final_cap)):
            raise ValueError("invalid capture finish reason")
        metrics["finish_reason"] = raw["finish_reason"]
    if "capture_phase" in raw:
        phase = raw["capture_phase"]
        if not isinstance(phase, str) or phase not in origins:
            raise ValueError("wrong response capture phase")
        metrics["capture_phase"] = phase
    if "timing_mode" in raw or "submitted_batch_size" in raw:
        mode, size = raw.get("timing_mode"), raw.get("submitted_batch_size")
        if (mode not in ("batch", "isolated") or type(size) is not int or not 1 <= size <= inference.MAX_NUM_SEQS
                or (mode == "isolated" and size != 1)):
            raise ValueError("invalid capture timing metadata")
        metrics.update(timing_mode=mode, submitted_batch_size=size)
    return raw["text"], metrics


def score_rows(paired: list[tuple[dict, dict, dict]], *, phase: str, probe_ids: set[str], runtime_dir: Path) -> list[dict]:
    """Score panel-ordered (question, capture, label) triples validated by the CLI."""
    prepared = []
    for question, capture, label in paired:
        identity, domain = question["id"], question["domain"]
        expert = capture.get("specialist")
        if not isinstance(expert, dict) or expert.keys() != SPECIALIST_DEPTHS.keys():
            raise ValueError(f"{identity}: incomplete or unexpected specialist arms")
        origins = {phase, "pilot"} if phase == "dev" and identity in probe_ids else {phase}
        arms = {}
        for arm, raw in zip(ARMS, (capture.get("gate"), *(expert[key] for key in ARMS[1:])), strict=True):
            try:
                arms[arm] = _prepare(raw, domain, SPECIALIST_DEPTHS.get(arm, 0), origins, gate=arm == "gate")
            except ValueError as exc:
                raise ValueError(f"{identity}, arm {arm}: {exc}") from None
        prepared.append((question, label, arms))

    scored = []
    for question, label, arms in prepared:
        cache = {}  # One label/question only. Timings and lengths always come from the individual captures.
        outcomes = {}
        for arm, (text, metrics) in arms.items():
            if text not in cache:
                try:
                    cache[text] = grade(question["domain"], text, label, runtime_dir)
                except GradeError as exc:
                    raise GradeError(f"{question['id']}, arm {arm}: {exc}") from None
            outcomes[arm] = {**metrics, **cache[text]}
        scored.append({**question, "gate": outcomes.pop("gate"), "specialist": outcomes})
    return scored


def _quantile(ordered: list, prob: float) -> float:
    pos = prob * (len(ordered) - 1)
    lo = floor(pos)
    return ordered[lo] + (pos - lo) * (ordered[ceil(pos)] - ordered[lo])


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def _lengths(values: list[int]) -> dict:
    ordered = sorted(values)
    upper = ordered[-ceil(0.10 * len(ordered)):]
    median, p90, p95 = (_quantile(ordered, p) for p in (0.5, 0.9, 0.95))
    squared = sum(x * x for x in values)
    return {"mean": fmean(values), "mean_square": squared / len(values), "variance_population": pvariance(values),
            "min": ordered[0], "max": ordered[-1], "median": median, "p90": p90, "p95": p95,
            "p90_over_median": _ratio(p90, median), "p95_over_median": _ratio(p95, median),
            "top_decile_count": len(upper), "top_decile_token_share": _ratio(sum(upper), sum(values)),
            "top_decile_squared_token_share": _ratio(sum(x * x for x in upper), squared)}


def _arm_summary(outcomes: list[dict]) -> dict:
    n = len(outcomes)
    return {
        "accuracy": sum(x["correct"] for x in outcomes) / n,
        "parseability": sum(x["parseable"] for x in outcomes) / n,
        "capture_format_valid_rate": sum(x["format_valid"] for x in outcomes) / n,
        "reasoning_budget_hit_rate": sum(x["reasoning_budget_reached"] for x in outcomes) / n,
        "final_budget_hit_rate": sum(x["final_budget_reached"] for x in outcomes) / n,
        "final_budget_and_unparseable_rate": sum(x["final_budget_reached"] and not x["parseable"] for x in outcomes) / n,
        "diagnostic_counts": dict(Counter(x["diagnostic"] for x in outcomes)),
        "length_tokens": {key: _lengths([x[key] for x in outcomes]) for key in ("tokens", "reasoning_tokens", "final_tokens")},
    }


def _draws(rows: list[dict]) -> list[list[int]]:
    strata = [[i for i, row in enumerate(rows) if row["domain"] == domain] for domain in panel.DOMAINS]
    rng = Random(BOOTSTRAP_SEED)
    return [[rng.choice(stratum) for stratum in strata for _ in stratum] for _ in range(BOOTSTRAP_REPLICATES)]


def _ci(values: list[float]):
    return [_quantile(ordered, p) for p in (0.025, 0.975)] if (ordered := sorted(values)) else None


def _paired(left: str, right: str, before: list[dict], after: list[dict], draws: list[list[int]]) -> dict:
    delta = [b["correct"] - a["correct"] for a, b in zip(before, after, strict=True)]
    reasoning = [b["reasoning_tokens"] - a["reasoning_tokens"] for a, b in zip(before, after, strict=True)]
    generated = [b["tokens"] - a["tokens"] for a, b in zip(before, after, strict=True)]
    n = len(delta)
    means = [sum(delta[i] for i in sample) / n for sample in draws]
    up, down = delta.count(1), delta.count(-1)
    pair = {"from_arm": left, "to_arm": right, "up": up, "down": down,
            "both_correct": sum(a["correct"] and b["correct"] for a, b in zip(before, after, strict=True)),
            "both_wrong": sum(not a["correct"] and not b["correct"] for a, b in zip(before, after, strict=True)),
            "accuracy_delta": (up - down) / n, "accuracy_delta_ci95": _ci(means),
            "mean_added_reasoning_tokens": fmean(reasoning), "mean_added_generated_tokens": fmean(generated)}
    if left != "gate":  # A tier change is not an experimental intervention on the cap alone.
        lo, hi = SPECIALIST_DEPTHS[left], SPECIALIST_DEPTHS[right]
        cap_step = hi - lo
        slope = _ratio(sum(delta), sum(reasoning))
        slopes = []
        for change, sample in zip(means, draws, strict=True):
            added = sum(reasoning[i] for i in sample) / n
            if added > 0:
                slopes.append(change / added)
        pair.update(adjacent=inference.DEPTHS.index(hi) - inference.DEPTHS.index(lo) == 1,
                    added_reasoning_cap=cap_step, accuracy_delta_per_added_cap_token=(up - down) / (n * cap_step),
                    accuracy_delta_per_added_reasoning_token=slope,
                    # No interval if any resample has a nonpositive denominator. Conditioning on success
                    # would hide instability of the slope in sparse/nonmonotone cells.
                    accuracy_delta_per_added_reasoning_token_ci95=_ci(slopes) if slope is not None and len(slopes) == len(draws) else None,
                    actual_slope_undefined_bootstrap_replicates=len(draws) - len(slopes))
    return pair


def _group_summary(rows: list[dict]) -> dict:
    outcomes = {"gate": [row["gate"] for row in rows],
                **{key: [row["specialist"][key] for row in rows] for key in ARMS[1:]}}
    draws = _draws(rows)
    pairs = [_paired(left, right, outcomes[left], outcomes[right], draws) for left, right in combinations(ARMS, 2)]
    adjacent = [p for p in pairs if p.get("adjacent")]
    slopes = [p["accuracy_delta_per_added_reasoning_token"] for p in adjacent]
    staircase = (all(p["accuracy_delta"] > 0 for p in adjacent) and all(slope is not None for slope in slopes)
                 and all(a >= b for a, b in zip(slopes, slopes[1:])))
    return {"n": len(rows), "gate_unresolved_rate": fmean(x["unresolved"] for x in outcomes["gate"]),
            "arms": {name: _arm_summary(arm) for name, arm in outcomes.items()}, "paired": pairs,
            "staircase_point_criterion_met": staircase}


def calibration_report(rows: list[dict], *, phase: str, scored_sha256: str) -> dict:
    """Describe only pilot or full-calibration rows, without fitting an accuracy curve."""
    expected = panel.PROBE_COUNT if phase == "pilot" else panel.COUNTS["calibration"]
    if phase not in ("pilot", "dev") or any(row["split"] != "calibration" for row in rows):
        raise ValueError("calibration report accepts only pilot or dev calibration observations")
    groups = {domain: [row for row in rows if row["domain"] == domain] for domain in panel.DOMAINS}
    if len(rows) != expected * len(groups) or any(len(group) != expected for group in groups.values()):
        raise ValueError("calibration report requires the entire registered subset")
    return {
        "schema": 1, "phase": phase, "split": "calibration", "scored_sha256": scored_sha256,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
                      "method": "95% percentile intervals over whole-question pairs with replacement; pooled resamples preserve domain counts."},
        "notes": [
            "Small fixed panel; intervals describe finite-panel resampling, not population guarantees or simultaneous tests. Sparse and zero-discordance cells may give unstable or degenerate intervals.",
            "Accuracy is a fraction, not percent. Actual slopes divide the paired accuracy delta by the mean paired increase in generated reasoning tokens; cap slopes use the prespecified change in ceiling. No slope is defined for a gate-to-specialist comparison.",
            "The observed staircase point criterion requires all adjacent specialist accuracy gains to be positive and actual-token slopes to be defined and nonincreasing; it is not evidence of statistical significance or a fitted curve.",
            "Generated token totals include control and stop tokens. The reasoning hit rate counts only positive caps. Final limits are forced at the boundary; reaching the final limit alone does not demonstrate answer truncation. Coincident judge parse failure is reported separately.",
            "Tail quantiles interpolate at (n-1)*p, and top-decile shares use the largest ceil(n/10) lengths. Null ratios have zero denominator. These bounded, finite length samples cannot establish an asymptotic heavy-tail law.",
            "Capture format validity, gate referral and deterministic judge parseability are separate signals; passing fixed code cases is not proof of program correctness.",
        ],
        "groups": {name: _group_summary(group) for name, group in {**groups, "pooled": rows}.items()},
    }
