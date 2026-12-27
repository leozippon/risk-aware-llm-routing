"""Unit tests for triage.analysis: isotonic/UCE geometry, quality gate, moments, and multi-threshold cascades."""

from __future__ import annotations

import math

from triage.analysis import (
    cascades_for_class,
    fit_log_curve,
    gate_check,
    is_unresolved,
    isotonic,
    moments,
    pair_panel_rows,
    paired_gain,
    summarize_panel,
    upper_concave_envelope,
)
from triage.benchmark import PARTITION_SCHEMES
from triage.physics import StepLaw, TierPhysics


def _synthetic_tiers() -> tuple[TierPhysics, TierPhysics]:
    gate = TierPhysics(
        name="gate",
        gamma=0.11,
        capacity_mib=2000.0,
        setup_seconds=0.015,
        prefill_rate=16_000.0,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=8,
        rate_law=StepLaw(0.007, 0.0003),
    )
    spec = TierPhysics(
        name="specialist",
        gamma=0.14,
        capacity_mib=2600.0,
        setup_seconds=0.020,
        prefill_rate=16_000.0,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=8,
        rate_law=StepLaw(0.015, 0.0011),
    )
    return gate, spec


def _synthetic_panel_rows() -> tuple[list[dict], dict[str, str]]:
    questions: dict[str, str] = {}
    rows: list[dict] = []
    prompts = {
        "math": "Find the integer root of x^3 - 8 = 0.",
        "mc": "Choose one:\n\nA. Alpha\nB. Beta\nC. Gamma\nD. Delta",
        "code": "Read N from standard input and print 2*N.\nSample Input:\n3",
    }
    for d_idx, domain in enumerate(("math", "mc", "code")):
        for k in range(12):
            qid = f"{domain}-{k:02d}"
            questions[qid] = prompts[domain] + (" Extra context." * (k % 3))
            p_tok = 120 + 40 * (k % 4) + 20 * d_idx
            conf = 0.25 + 0.06 * k  # Spans [0.25, 0.91] across questions.
            for cap in (0, 512, 4096):
                # Gate: cap=0 has low parse failure; cap=4096 simulates thinking-gate truncation failures.
                g_valid = "valid" if (cap == 0 or k >= 3) else "unclosed"
                g_corr = (g_valid == "valid") and (k >= 6)
                rows.append(
                    {
                        "id": qid,
                        "domain": domain,
                        "tier": "gate",
                        "cap": cap,
                        "prompt_tokens": p_tok,
                        "completion_tokens": 24 + cap // 4 + 3 * k,
                        "answer_tokens": 12,
                        "reasoning_truncated": cap > 0 and k < 3,
                        "parse_status": g_valid,
                        "low_decile_confidence": conf if g_valid == "valid" else 0.1,
                        "unresolved": g_valid != "valid" or conf < 0.5,
                        "correct": g_corr,
                    }
                )
                # Specialist: strictly positive reasoning gain from cap=0 to cap=4096.
                s_corr = (k >= 8) if cap == 0 else ((k >= 4) if cap == 512 else (k >= 1))
                rows.append(
                    {
                        "id": qid,
                        "domain": domain,
                        "tier": "specialist",
                        "cap": cap,
                        "prompt_tokens": p_tok + 8,
                        "completion_tokens": 40 + cap // 2 + 10 * k,
                        "answer_tokens": 16,
                        "reasoning_truncated": False,
                        "parse_status": "valid",
                        "correct": s_corr,
                    }
                )
    return rows, questions


def test_isotonic_and_upper_concave_envelope() -> None:
    iso = isotonic([0.4, 0.3, 0.7, 0.68], [10, 10, 10, 10])
    assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(iso, [0.35, 0.35, 0.69, 0.69]))

    # S-shaped quality-cost curve: knot 1 lies below the chord between knot 0 and knot 2.
    slots = [1.0, 2.0, 3.0, 6.0]
    values = [0.20, 0.25, 0.60, 0.75]
    hull = upper_concave_envelope(slots, values)
    assert hull == [0, 2, 3]


def test_gate_check_distinguishes_full_panel_from_fast_gate() -> None:
    rows, _ = _synthetic_panel_rows()
    chk = gate_check(rows, gain_caps=(0, 4096))
    assert chk["gain_passed"] is True
    # Full 3-cap gate includes unclosed cap>0 rows (>5% overall), while Fast-Gate (cap=0) has 0% parse failure.
    assert chk["parse_failure_rate"] > 0.05
    assert chk["passed"] is False
    assert chk["fast_gate_parse_failure_rate"] == 0.0
    assert chk["fast_gate_passed"] is True

    chk_fast_only = gate_check(rows, active_gate_caps=(0,), gain_caps=(0, 4096))
    assert chk_fast_only["passed"] is True


def test_moments_and_cascades_conserve_total_expectation() -> None:
    gate, spec = _synthetic_tiers()
    rows, _ = _synthetic_panel_rows()
    spec_rows = [r for r in rows if r["tier"] == "specialist" and r["cap"] == 4096]
    m = moments(spec_rows, spec)
    assert m["E[Z^3]"] > m["E[Z^2]"] * m["E[Z]"]
    assert m["E[pZ]"] > 0
    assert m["primitives"]["n"] == len(spec_rows)

    cas = cascades_for_class(
        rows,
        "math",
        tiers=(gate, spec),
        referral_thresholds=(0.3, 0.5, 0.7, 0.9),
        class_key="domain",
    )
    by_tau = cas["0"]["by_threshold"]
    pis = [by_tau[k]["P[I]"] for k in ("0.3", "0.5", "0.7", "0.9")]
    assert pis == sorted(pis) and pis[0] < pis[-1]

    # Verify is_unresolved threshold monotonicity on a single row.
    row = {"parse_status": "valid", "low_decile_confidence": 0.62}
    assert not is_unresolved(row, 0.5)
    assert is_unresolved(row, 0.7)


def test_summarize_panel_and_pair_rows_across_all_partitions() -> None:
    gate, spec = _synthetic_tiers()
    rows, questions = _synthetic_panel_rows()
    gain = paired_gain(rows, "specialist", 0, 4096, "math", class_key="domain")
    assert gain["mean"] > 0.4
    curve = fit_log_curve(rows, "specialist", "math", class_key="domain")
    assert curve["b"] > 0.0

    for scheme in PARTITION_SCHEMES:
        summary = summarize_panel(
            rows,
            questions=questions,
            partition=scheme,
            tiers=(gate, spec),
            referral_thresholds=(0.5, 0.7),
            active_gate_caps=(0,),
        )
        assert summary["partition"]["scheme"] == scheme
        assert math.isclose(sum(summary["partition"]["mix"].values()), 1.0, rel_tol=1e-12)
        assert summary["gate_check"]["passed"] is True

    paired = pair_panel_rows(rows, questions=questions)
    assert len(paired) == 36
    assert set(paired[0]["specialist"]) == {"0", "512", "4096"}


def test_prompt_selection_is_independent_of_row_order() -> None:
    rows, questions = _synthetic_panel_rows()
    for row in rows:
        row["prompt_tokens"] += row["cap"]

    for omit_zero in (False, True):
        panel = [r for r in rows if not (omit_zero and r["tier"] == "gate" and r["cap"] == 0)]
        expected_cap = 512 if omit_zero else 0
        for scheme in ("geometry", "domain_length"):
            summaries = [summarize_panel(order, questions=questions, partition=scheme)["partition"]
                         for order in (panel, list(reversed(panel)))]
            assert summaries[0] == summaries[1]
            paired = [pair_panel_rows(order, questions=questions) for order in (panel, list(reversed(panel)))]
            assert [(r["id"], r["prompt_tokens"]) for r in paired[0]] == [
                (r["id"], r["prompt_tokens"]) for r in paired[1]
            ]
            for item in paired[0]:
                assert item["prompt_tokens"][0] == item["gate"][str(expected_cap)]["prompt_tokens"]
