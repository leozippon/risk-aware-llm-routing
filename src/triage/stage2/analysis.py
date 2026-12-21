"""Stage 2 analysis: the panel gate, quality curves by cap and visit-length moments.

The gate (docs/study-protocol-stage2.md) passes when, on the dev split, fewer than
5% of all visits of both tiers fail to parse and the specialist's paired accuracy
gain from cap 0 to cap 4,096 has a 95% interval whose lower end is above zero.

The quality curve of each tier and domain is fitted as a + b log2(1 + cap/512) by
least squares on the 0/1 outcomes, with standard errors clustered by question. The
moments E[Z], E[Z^2] and E[Z^3] of the decoded tokens Z of a visit, reasoning end
and answer included, are those that the formulation's T3 band and T5 margin use.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import math
from statistics import fmean

from .answer import DOMAINS
from .inference import CAPS, TIERS

Z95 = 1.959963984540054
PARSE_FAILURE_LIMIT = 0.05
GAIN_CAPS = (0, 4096)
CURVE_SCALE = 512


def _select(rows: Iterable[dict], tier: str, domain: str | None = None, cap: int | None = None) -> list[dict]:
    return [row for row in rows if row["tier"] == tier and (domain is None or row["domain"] == domain)
            and (cap is None or row["cap"] == cap)]


def mean_interval(values: list[float]) -> dict:
    n = len(values)
    mean = fmean(values)
    half = Z95 * math.sqrt(math.fsum((x - mean) ** 2 for x in values) / (n - 1) / n) if n > 1 else math.inf
    return {"n": n, "mean": mean, "low": mean - half, "high": mean + half}


def paired_gain(rows: Iterable[dict], tier: str, low: int, high: int, domain: str | None = None) -> dict:
    """Mean over questions of correct(high) - correct(low), with a 95% normal interval."""
    outcome: dict[int, dict[str, bool]] = {low: {}, high: {}}
    for row in _select(rows, tier, domain):
        if row["cap"] in outcome:
            outcome[row["cap"]][row["id"]] = row["correct"]
    if outcome[low].keys() != outcome[high].keys():
        raise ValueError("paired gain needs every question at both caps")
    return mean_interval([float(outcome[high][q]) - float(outcome[low][q]) for q in sorted(outcome[low])])


def fit_curve(rows: Iterable[dict], tier: str, domain: str | None = None) -> dict:
    """Least squares a + b log2(1 + cap/512) with covariance clustered by question."""
    data = [(math.log2(1 + row["cap"] / CURVE_SCALE), float(row["correct"]), row["id"]) for row in _select(rows, tier, domain)]
    n, sx, sxx = len(data), math.fsum(x for x, _, _ in data), math.fsum(x * x for x, _, _ in data)
    det = n * sxx - sx * sx
    inv = ((sxx / det, -sx / det), (-sx / det, n / det))
    xty = (math.fsum(y for _, y, _ in data), math.fsum(x * y for x, y, _ in data))
    a = inv[0][0] * xty[0] + inv[0][1] * xty[1]
    b = inv[1][0] * xty[0] + inv[1][1] * xty[1]
    scores: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for x, y, question in data:
        residual = y - a - b * x
        scores[question][0] += residual
        scores[question][1] += x * residual
    groups = len(scores)
    meat = [[math.fsum(s[i] * s[j] for s in scores.values()) for j in range(2)] for i in range(2)]
    cov = [[groups / (groups - 1) * math.fsum(inv[i][k] * meat[k][m] * inv[m][j] for k in range(2) for m in range(2))
            for j in range(2)] for i in range(2)]
    fitted = {}
    for cap in CAPS:
        x = math.log2(1 + cap / CURVE_SCALE)
        half = Z95 * math.sqrt(cov[0][0] + 2 * x * cov[0][1] + x * x * cov[1][1])
        fitted[str(cap)] = {"value": a + b * x, "low": a + b * x - half, "high": a + b * x + half}
    se = (math.sqrt(cov[0][0]), math.sqrt(cov[1][1]))
    return {"form": f"a + b log2(1 + cap/{CURVE_SCALE})", "questions": groups, "a": a, "b": b,
            "a_interval": [a - Z95 * se[0], a + Z95 * se[0]], "b_interval": [b - Z95 * se[1], b + Z95 * se[1]],
            "covariance": cov, "fitted": fitted}


def _failure_rate(rows: Iterable[dict]) -> float:
    return fmean(float(row["parse_status"] != "valid") for row in rows)


def moments(rows: list[dict]) -> dict:
    """Moments of decoded tokens Z, prompt and answer lengths, and the share of visits cut at the cap."""
    z = [row["completion_tokens"] for row in rows]
    return {"n": len(rows), "E[Z]": fmean(z), "E[Z^2]": fmean(x * x for x in z), "E[Z^3]": fmean(x ** 3 for x in z),
            "E[prompt_tokens]": fmean(row["prompt_tokens"] for row in rows),
            "E[answer_tokens]": fmean(row["answer_tokens"] for row in rows),
            "P[reasoning_truncated]": fmean(float(row["reasoning_truncated"]) for row in rows),
            "parse_failure_rate": _failure_rate(rows)}


def gate_check(rows: list[dict]) -> dict:
    """The registered rule on pooled visits, with its parts by cap and by domain."""
    failures = _failure_rate(rows)
    gain = paired_gain(rows, "specialist", *GAIN_CAPS)
    gain_passed = gain["low"] > 0  # Reasoning must raise accuracy: the whole interval lies above zero.
    return {"visits": len(rows), "parse_failure_rate": failures, "parse_failure_limit": PARSE_FAILURE_LIMIT,
            "parse_failure_by_cap": {str(cap): _failure_rate(r for r in rows if r["cap"] == cap) for cap in CAPS},
            "parse_failure_by_domain": {d: _failure_rate(r for r in rows if r["domain"] == d) for d in DOMAINS},
            "parse_passed": failures < PARSE_FAILURE_LIMIT, "gain_caps": list(GAIN_CAPS), "gain": gain,
            "gain_by_domain": {d: paired_gain(rows, "specialist", *GAIN_CAPS, d) for d in DOMAINS},
            "gain_passed": gain_passed, "passed": failures < PARSE_FAILURE_LIMIT and gain_passed}


def report(rows: list[dict]) -> dict:
    scopes = (None, *DOMAINS)
    by_tier = {}
    for tier in TIERS:
        summary = {}
        for domain in scopes:
            key = domain or "all"
            summary[key] = {
                "accuracy": {str(cap): mean_interval([float(r["correct"]) for r in _select(rows, tier, domain, cap)])
                             for cap in CAPS},
                "gain_from_cap0": {str(cap): paired_gain(rows, tier, 0, cap, domain) for cap in CAPS[1:]},
                "curve": fit_curve(rows, tier, domain),
                "moments": {str(cap): moments(_select(rows, tier, domain, cap)) for cap in CAPS},
            }
            if tier == "gate":
                summary[key]["unresolved_rate"] = {str(cap): fmean(float(r["unresolved"]) for r in _select(rows, tier, domain, cap))
                                                   for cap in CAPS}
        by_tier[tier] = summary
    return {"gate_check": gate_check(rows), "tiers": by_tier}
