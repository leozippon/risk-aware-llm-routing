"""Panel quality gate, isotonic and upper-concave-envelope curves, visit moments, and paired cascades."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
import math
from statistics import fmean
from typing import Any

from .benchmark import DOMAINS, PartitionSpec, _prompt_row_priority, classify_prompt, fit_partition
from .physics import GATE, SPECIALIST, TIERS, TierPhysics, VisitMoments
from .serving import CAPS, GATE_THRESHOLD

Z95 = 1.959963984540054
PARSE_FAILURE_LIMIT = 0.05
GAIN_CAPS = (0, 4096)
CURVE_SCALE = 512
TOLERANCE = 1e-9


def isotonic(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    """Weighted least-squares nondecreasing regression via Pool-Adjacent-Violators (PAVA)."""
    if len(values) != len(weights) or not values:
        raise ValueError("isotonic requires equal-length nonempty values and weights")
    blocks: list[list[float]] = []
    for value, weight in zip(values, weights, strict=True):
        w = float(weight)
        if w <= 0:
            raise ValueError(f"isotonic weights must be positive, got {weight!r}")
        blocks.append([float(value), w, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return [mean_val for mean_val, _, count in blocks for _ in range(int(count))]


def upper_concave_envelope(slots: Sequence[float], values: Sequence[float], *, tol: float = 1e-12) -> list[int]:
    """Return sorted indices of the upper concave hull of {(slots[m], values[m])}.

    Assumes `slots` is ordered by increasing cap. If two caps share identical slot-time
    within `tol`, only the higher-value point can appear on the upper envelope.
    """
    if len(slots) != len(values) or not slots:
        raise ValueError("upper_concave_envelope requires equal-length nonempty sequences")
    ordered = sorted(range(len(slots)), key=lambda i: (float(slots[i]), -float(values[i])))
    hull: list[int] = []
    for idx in ordered:
        s_new, v_new = float(slots[idx]), float(values[idx])
        if hull and abs(s_new - float(slots[hull[-1]])) <= tol:
            # Duplicate slot coordinate: higher value was already sorted first.
            continue
        while len(hull) >= 2:
            i_a, i_b = hull[-2], hull[-1]
            sa, va = float(slots[i_a]), float(values[i_a])
            sb, vb = float(slots[i_b]), float(values[i_b])
            # Cross product >= 0 means slope(b -> new) >= slope(a -> b), violating strict concavity.
            cross = (sb - sa) * (v_new - vb) - (vb - va) * (s_new - sb)
            if cross >= -tol * max(1.0, abs(sb - sa), abs(s_new - sb)):
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def mean_interval(values: Sequence[float]) -> dict:
    n = len(values)
    if n == 0:
        raise ValueError("mean_interval requires at least one value")
    m = fmean(values)
    half = Z95 * math.sqrt(math.fsum((x - m) ** 2 for x in values) / (n - 1) / n) if n > 1 else math.inf
    return {"n": n, "mean": m, "low": m - half, "high": m + half}


def _select(
    rows: Iterable[Mapping[str, Any]],
    tier: str,
    cls: str | None = None,
    cap: int | None = None,
    *,
    class_key: str = "cls",
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if row["tier"] == tier
        and (cls is None or row.get(class_key, row.get("domain")) == cls)
        and (cap is None or row["cap"] == cap)
    ]


def paired_gain(
    rows: Iterable[Mapping[str, Any]],
    tier: str,
    low: int,
    high: int,
    cls: str | None = None,
    *,
    class_key: str = "cls",
) -> dict:
    """Paired per-question accuracy difference correct(high) - correct(low) with 95% CI."""
    outcome: dict[int, dict[str, bool]] = {low: {}, high: {}}
    for row in _select(rows, tier, cls, class_key=class_key):
        if row["cap"] in outcome:
            outcome[row["cap"]][str(row["id"])] = bool(row["correct"])
    if not outcome[low] or outcome[low].keys() != outcome[high].keys():
        raise ValueError(f"paired_gain requires identical nonempty question sets at caps {low} and {high}")
    return mean_interval([float(outcome[high][q]) - float(outcome[low][q]) for q in sorted(outcome[low])])


def fit_log_curve(
    rows: Iterable[Mapping[str, Any]],
    tier: str,
    cls: str | None = None,
    *,
    caps: Sequence[int] | None = None,
    class_key: str = "cls",
) -> dict:
    """Fit accuracy = a + b log2(1 + cap / 512) by OLS with standard errors clustered by question."""
    selected = _select(rows, tier, cls, class_key=class_key)
    data = [(math.log2(1.0 + row["cap"] / CURVE_SCALE), float(row["correct"]), str(row["id"])) for row in selected]
    if len(data) < 2:
        raise ValueError("fit_log_curve requires at least two observations")
    n = len(data)
    sx = math.fsum(x for x, _, _ in data)
    sxx = math.fsum(x * x for x, _, _ in data)
    det = n * sxx - sx * sx
    if abs(det) <= 1e-15:
        mean_y = fmean(y for _, y, _ in data)
        return {
            "form": f"a + b log2(1 + cap/{CURVE_SCALE})",
            "questions": len({q for _, _, q in data}),
            "a": mean_y,
            "b": 0.0,
            "a_interval": [mean_y, mean_y],
            "b_interval": [0.0, 0.0],
            "covariance": [[0.0, 0.0], [0.0, 0.0]],
            "fitted": {str(c): {"value": mean_y, "low": mean_y, "high": mean_y} for c in (caps or CAPS)},
        }
    inv = ((sxx / det, -sx / det), (-sx / det, n / det))
    xty = (math.fsum(y for _, y, _ in data), math.fsum(x * y for x, y, _ in data))
    a = inv[0][0] * xty[0] + inv[0][1] * xty[1]
    b = inv[1][0] * xty[0] + inv[1][1] * xty[1]

    scores: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for x, y, qid in data:
        residual = y - a - b * x
        scores[qid][0] += residual
        scores[qid][1] += x * residual
    groups = len(scores)
    scale = groups / (groups - 1) if groups > 1 else 1.0
    meat = [[math.fsum(s[i] * s[j] for s in scores.values()) for j in range(2)] for i in range(2)]
    cov = [
        [scale * math.fsum(inv[i][k] * meat[k][m] * inv[m][j] for k in range(2) for m in range(2)) for j in range(2)]
        for i in range(2)
    ]
    eval_caps = sorted({int(r["cap"]) for r in selected}) if caps is None else list(caps)
    fitted = {}
    for cap in eval_caps:
        x = math.log2(1.0 + cap / CURVE_SCALE)
        var = max(0.0, cov[0][0] + 2.0 * x * cov[0][1] + x * x * cov[1][1])
        half = Z95 * math.sqrt(var)
        fitted[str(cap)] = {"value": a + b * x, "low": a + b * x - half, "high": a + b * x + half}
    se = (math.sqrt(max(0.0, cov[0][0])), math.sqrt(max(0.0, cov[1][1])))
    return {
        "form": f"a + b log2(1 + cap/{CURVE_SCALE})",
        "questions": groups,
        "a": a,
        "b": b,
        "a_interval": [a - Z95 * se[0], a + Z95 * se[0]],
        "b_interval": [b - Z95 * se[1], b + Z95 * se[1]],
        "covariance": cov,
        "fitted": fitted,
    }


fit_curve = fit_log_curve


def _failure_rate(rows: Iterable[Mapping[str, Any]]) -> float:
    items = list(rows)
    return fmean(float(r["parse_status"] != "valid") for r in items) if items else 0.0


def moments(rows: Sequence[Mapping[str, Any]], tier_physics: TierPhysics | None = None) -> dict:
    """Compute moments of decoded tokens Z, prompt tokens p, cross-moment E[pZ], and VisitMoments."""
    if not rows:
        raise ValueError("moments requires a nonempty row list")
    z = [int(r.get("completion_tokens", r.get("tokens"))) for r in rows]
    p = [int(r["prompt_tokens"]) for r in rows]
    ans = [int(r.get("answer_tokens", 0)) for r in rows]
    trunc = [float(bool(r.get("reasoning_truncated", False))) for r in rows]
    out: dict[str, Any] = {
        "n": len(rows),
        "E[Z]": fmean(z),
        "E[Z^2]": fmean(x * x for x in z),
        "E[Z^3]": fmean(x**3 for x in z),
        "E[prompt_tokens]": fmean(p),
        "E[pZ]": fmean(px * zx for px, zx in zip(p, z, strict=True)),
        "E[answer_tokens]": fmean(ans),
        "P[reasoning_truncated]": fmean(trunc),
        "parse_failure_rate": _failure_rate(rows),
        "max_Z": max(z),
    }
    if tier_physics is not None:
        vm = VisitMoments.from_observations(tier_physics, p, z)
        out["primitives"] = asdict(vm)
    return out


def gate_check(
    rows: Sequence[Mapping[str, Any]],
    *,
    active_gate_caps: Sequence[int] | None = None,
    gain_caps: tuple[int, int] = GAIN_CAPS,
) -> dict:
    """Evaluate the <5% parse-failure and positive specialist reasoning-gain quality gate."""
    filtered = [
        r for r in rows if r["tier"] != "gate" or active_gate_caps is None or r["cap"] in active_gate_caps
    ]
    failures = _failure_rate(filtered)
    fast_gate_rows = [r for r in rows if r["tier"] != "gate" or r["cap"] == 0]
    fast_gate_failures = _failure_rate(fast_gate_rows)

    caps_present = sorted({int(r["cap"]) for r in filtered})
    domains_present = [d for d in DOMAINS if any(r.get("domain") == d for r in filtered)]
    gain = paired_gain(rows, "specialist", *gain_caps, class_key="domain")
    gain_passed = gain["low"] > 0.0
    return {
        "visits": len(filtered),
        "active_gate_caps": None if active_gate_caps is None else list(active_gate_caps),
        "parse_failure_rate": failures,
        "parse_failure_limit": PARSE_FAILURE_LIMIT,
        "parse_failure_by_cap": {
            str(cap): _failure_rate(r for r in filtered if r["cap"] == cap) for cap in caps_present
        },
        "parse_failure_by_domain": {
            d: _failure_rate(r for r in filtered if r.get("domain") == d) for d in domains_present
        },
        "parse_passed": failures < PARSE_FAILURE_LIMIT,
        "fast_gate_parse_failure_rate": fast_gate_failures,
        "fast_gate_passed": fast_gate_failures < PARSE_FAILURE_LIMIT and gain_passed,
        "gain_caps": list(gain_caps),
        "gain": gain,
        "gain_by_domain": {
            d: paired_gain(rows, "specialist", *gain_caps, d, class_key="domain") for d in domains_present
        },
        "gain_passed": gain_passed,
        "passed": failures < PARSE_FAILURE_LIMIT and gain_passed,
    }


def is_unresolved(gate_row: Mapping[str, Any], threshold: float = GATE_THRESHOLD) -> bool:
    """Evaluate endogenous gate referral indicator I_tau at confidence threshold tau."""
    if "parse_status" in gate_row and gate_row["parse_status"] != "valid":
        return True
    if "low_decile_confidence" in gate_row:
        conf = gate_row["low_decile_confidence"]
        if conf is None:
            # Some synthetic rows omit confidence and provide boolean `unresolved` directly.
            if "unresolved" in gate_row and abs(threshold - GATE_THRESHOLD) <= TOLERANCE:
                return bool(gate_row["unresolved"])
            return True
        return float(conf) < threshold
    if "unresolved" in gate_row:
        if type(gate_row["unresolved"]) is not bool:
            raise ValueError("gate unresolved flag must be boolean")
        return gate_row["unresolved"]
    raise ValueError(f"gate row {gate_row.get('id')!r} lacks confidence and unresolved fields")


def _threshold_key(threshold: float) -> str:
    return f"{threshold:.4f}".rstrip("0").rstrip(".") if threshold % 1 else f"{threshold:.1f}"


def cascades_for_class(
    rows: Sequence[Mapping[str, Any]],
    cls: str | None = None,
    *,
    tiers: tuple[TierPhysics, TierPhysics] | None = None,
    referral_thresholds: Sequence[float] = (GATE_THRESHOLD,),
    class_key: str = "cls",
) -> dict:
    """Compute question-paired cascade accuracy, referral gain, and conditional moments."""
    gate_caps = sorted({int(r["cap"]) for r in _select(rows, "gate", cls, class_key=class_key)})
    spec_caps = sorted({int(r["cap"]) for r in _select(rows, "specialist", cls, class_key=class_key)})
    if not gate_caps or not spec_caps:
        raise ValueError(f"cascade pairing requires gate and specialist visits (class {cls or 'all'})")

    tables: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for tier, tier_caps in (("gate", gate_caps), ("specialist", spec_caps)):
        for cap in tier_caps:
            selected = _select(rows, tier, cls, cap, class_key=class_key)
            table = {str(r["id"]): r for r in selected}
            if len(table) != len(selected):
                raise ValueError(f"duplicate question ID in {tier} cap {cap} for class {cls or 'all'}")
            tables[tier, cap] = table

    questions = sorted(tables["gate", gate_caps[0]])
    if not questions or any(sorted(tbl) != questions for tbl in tables.values()):
        raise ValueError(f"cascade pairing needs every question on both tiers at every cap (class {cls or 'all'})")

    gate_phys = tiers[GATE] if tiers is not None else None
    spec_phys = tiers[SPECIALIST] if tiers is not None else None
    by_gate_cap: dict[str, Any] = {}

    for gate_cap in gate_caps:
        gate_tbl = tables["gate", gate_cap]
        uncond_ez = fmean(int(gate_tbl[q].get("completion_tokens", gate_tbl[q].get("tokens"))) for q in questions)
        by_threshold: dict[str, Any] = {}

        for tau in referral_thresholds:
            referred = [q for q in questions if is_unresolved(gate_tbl[q], tau)]
            kept = [q for q in questions if not is_unresolved(gate_tbl[q], tau)]
            pi = len(referred) / len(questions)
            m_ref = moments([gate_tbl[q] for q in referred], gate_phys) if referred else None
            m_kept = moments([gate_tbl[q] for q in kept], gate_phys) if kept else None
            # Verify law of total expectation on conditional gate lengths.
            reconstructed_ez = (
                (pi * m_ref["E[Z]"] if m_ref else 0.0) + ((1.0 - pi) * m_kept["E[Z]"] if m_kept else 0.0)
            )
            if abs(reconstructed_ez - uncond_ez) > 1e-7 * max(1.0, uncond_ez):
                raise AssertionError("conditional gate moments failed total-expectation conservation")

            pairs: dict[str, Any] = {}
            for spec_cap in spec_caps:
                spec_tbl = tables["specialist", spec_cap]
                final = [
                    float(spec_tbl[q]["correct"] if q_ref else gate_tbl[q]["correct"])
                    for q, q_ref in ((q, is_unresolved(gate_tbl[q], tau)) for q in questions)
                ]
                gain = [
                    float(spec_tbl[q]["correct"]) - float(gate_tbl[q]["correct"])
                    if is_unresolved(gate_tbl[q], tau)
                    else 0.0
                    for q in questions
                ]
                pairs[str(spec_cap)] = {
                    "accuracy": mean_interval(final),
                    "referral_gain": mean_interval(gain),
                    "moments_given_I": moments([spec_tbl[q] for q in referred], spec_phys) if referred else None,
                }
            by_threshold[_threshold_key(tau)] = {
                "threshold": float(tau),
                "n": len(questions),
                "P[I]": pi,
                "gate_moments_given_I": {"1": m_ref, "0": m_kept},
                "specialist": pairs,
            }

        # Preserve direct top-level fields for the primary threshold (first in referral_thresholds, usually 0.5)
        # while exposing `by_threshold` for multi-threshold menus.
        primary = by_threshold[_threshold_key(referral_thresholds[0])]
        by_gate_cap[str(gate_cap)] = {
            **primary,
            "by_threshold": by_threshold,
        }
    return by_gate_cap


def _question_map(questions: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None) -> dict[str, str]:
    if questions is None:
        return {}
    if isinstance(questions, Mapping):
        out: dict[str, str] = {}
        for k, v in questions.items():
            out[str(k)] = v["question"] if isinstance(v, Mapping) else str(v)
        return out
    return {str(row["id"]): str(row["question"]) for row in questions}


def pair_panel_rows(
    rows: Iterable[Mapping[str, Any]],
    questions: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    *,
    partition: PartitionSpec | None = None,
) -> list[dict]:
    """Group per-(tier, cap) graded visit rows into paired per-question counterfactual records."""
    q_text = _question_map(questions)
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        qid = str(row["id"])
        entry = grouped.setdefault(
            qid,
            {
                "id": qid,
                "domain": row["domain"],
                "question": row.get("question") or q_text.get(qid, ""),
                "gate": {},
                "specialist": {},
            },
        )
        tier = str(row["tier"])
        cap_key = str(int(row["cap"]))
        if cap_key in entry[tier]:
            raise ValueError(f"duplicate ({tier}, cap={cap_key}) observation for question {qid!r}")
        entry[tier][cap_key] = dict(row)

    paired: list[dict] = []
    for qid in sorted(grouped):
        item = grouped[qid]
        if not item["gate"] or not item["specialist"]:
            raise ValueError(f"question {qid!r} is missing gate or specialist observations")
        gate_first = min(item["gate"].values(), key=_prompt_row_priority)
        spec_first = min(item["specialist"].values(), key=lambda row: (int(row["cap"]) != 0, int(row["cap"])))
        p_gate = int(gate_first["prompt_tokens"])
        p_spec = int(spec_first["prompt_tokens"])
        item["prompt_tokens"] = (p_gate, p_spec)
        if partition is not None:
            item["cls"] = classify_prompt(
                partition,
                item["question"],
                p_gate,
                domain=item["domain"],
            )
        else:
            item["cls"] = item["domain"]
        paired.append(item)
    return paired


def summarize_panel(
    rows: Sequence[Mapping[str, Any]],
    *,
    questions: Mapping[str, Any] | Iterable[Mapping[str, Any]] | None = None,
    partition: PartitionSpec | str | None = None,
    tiers: tuple[TierPhysics, TierPhysics] | None = None,
    referral_thresholds: Sequence[float] = (GATE_THRESHOLD,),
    active_gate_caps: Sequence[int] | None = None,
) -> dict:
    """Produce a complete panel analysis dictionary for any zero-ML prompt partition."""
    if not rows:
        raise ValueError("summarize_panel requires nonempty visit rows")
    if not referral_thresholds or any(not 0.0 <= t <= 1.0 for t in referral_thresholds):
        raise ValueError("referral_thresholds must be nonempty probabilities in [0, 1]")

    q_text = _question_map(questions)
    enriched_for_fit: list[dict[str, Any]] = []
    gate_rows_by_id: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        qid = str(row["id"])
        if row["tier"] == "gate" and (
            qid not in gate_rows_by_id or _prompt_row_priority(row) < _prompt_row_priority(gate_rows_by_id[qid])
        ):
            gate_rows_by_id[qid] = row

    for row in rows:
        qid = str(row["id"])
        text = row.get("question") or q_text.get(qid, "")
        enriched_for_fit.append(
            {
                **row,
                "question": text,
                "gate_prompt_tokens": int(gate_rows_by_id.get(qid, row)["prompt_tokens"]),
            }
        )

    if partition is None:
        spec = fit_partition("domain", enriched_for_fit)
    elif isinstance(partition, str):
        spec = fit_partition(partition, enriched_for_fit)
    else:
        spec = partition

    tagged_rows: list[dict[str, Any]] = []
    class_by_question: dict[str, str] = {}
    for row in enriched_for_fit:
        qid = str(row["id"])
        if qid not in class_by_question:
            class_by_question[qid] = classify_prompt(
                spec,
                row["question"],
                int(row["gate_prompt_tokens"]),
                domain=row.get("domain"),
            )
        tagged_rows.append({**row, "cls": class_by_question[qid]})

    active_classes = tuple(c for c in spec.classes if any(cls == c for cls in class_by_question.values()))
    total_questions = len(class_by_question)
    counts_by_class = {c: sum(1 for v in class_by_question.values() if v == c) for c in active_classes}
    mix = {c: counts_by_class[c] / total_questions for c in active_classes}

    scopes: tuple[str | None, ...] = (None, *active_classes) if active_classes != ("all",) else (None,)
    by_tier: dict[str, Any] = {}
    for j, tier_name in enumerate(TIERS):
        tier_phys = tiers[j] if tiers is not None else None
        tier_caps = sorted({int(r["cap"]) for r in tagged_rows if r["tier"] == tier_name})
        summary_for_tier: dict[str, Any] = {}
        for cls in scopes:
            key = cls or "all"
            summary_for_tier[key] = {
                "accuracy": {
                    str(cap): mean_interval(
                        [float(r["correct"]) for r in _select(tagged_rows, tier_name, cls, cap, class_key="cls")]
                    )
                    for cap in tier_caps
                },
                "gain_from_cap0": {
                    str(cap): paired_gain(tagged_rows, tier_name, tier_caps[0], cap, cls, class_key="cls")
                    for cap in tier_caps[1:]
                },
                "curve": fit_log_curve(tagged_rows, tier_name, cls, caps=tier_caps, class_key="cls"),
                "moments": {
                    str(cap): moments(_select(tagged_rows, tier_name, cls, cap, class_key="cls"), tier_phys)
                    for cap in tier_caps
                },
            }
            if tier_name == "gate":
                primary_tau = referral_thresholds[0]
                summary_for_tier[key]["unresolved_rate"] = {
                    str(cap): fmean(
                        float(is_unresolved(r, primary_tau))
                        for r in _select(tagged_rows, tier_name, cls, cap, class_key="cls")
                    )
                    for cap in tier_caps
                }
        by_tier[tier_name] = summary_for_tier

    cascade_summary = {
        (cls or "all"): cascades_for_class(
            tagged_rows,
            cls,
            tiers=tiers,
            referral_thresholds=referral_thresholds,
            class_key="cls",
        )
        for cls in scopes
    }

    return {
        "partition": {
            "scheme": spec.scheme,
            "classes": list(active_classes),
            "medians": dict(spec.medians),
            "questions_per_class": counts_by_class,
            "mix": mix,
        },
        "referral_thresholds": [float(t) for t in referral_thresholds],
        "gate_check": gate_check(tagged_rows, active_gate_caps=active_gate_caps),
        "tiers": by_tier,
        "cascades": cascade_summary,
    }


report = summarize_panel
