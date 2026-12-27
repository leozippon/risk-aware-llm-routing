"""Unit tests for triage.benchmark: zero-ML partitions, answer parsing, grading, and panel isolation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from triage.benchmark import (
    PARTITION_SCHEMES,
    Source,
    build_panel,
    classify_prompt,
    cue,
    detect_prompt_shape,
    fit_partition,
    grade_answer,
    last_boxed,
    load_labels,
    load_questions,
    parse_answer,
    parse_math_answer,
    write_panel,
)


def test_math_and_forced_answer_parsing() -> None:
    assert last_boxed(r"Therefore \boxed{\frac{3}{4}} and finally \boxed{-1,250}.") == "-1,250"
    assert str(parse_math_answer(r"-\frac{6}{8}")) == "-3/4"
    assert str(parse_math_answer("$1,024.5$")) == "2049/2"
    assert parse_math_answer("3/0") is None

    # Forced <answer opening omits '>' so content begins with '>...'.
    assert cue("math", 0) == "<answer"
    assert cue("math", 512) == "\n\n<answer"
    assert parse_answer("math", r">\boxed{12/16}</answer>") == ("valid", "3/4")
    assert parse_answer("math", ">3/4</answer> trailing words") == ("invalid", None)
    assert parse_answer("math", ">3/4") == ("unclosed", None)

    assert parse_answer("mc", ">(D)</answer>") == ("valid", "D")
    assert parse_answer("mc", ">K</answer>") == ("invalid", None)

    assert parse_answer("code", "print(42)\n```") == ("valid", "print(42)")
    assert parse_answer("code", "   \n```") == ("invalid", None)


def test_grade_answer_math_mc_and_unparsed(tmp_path: Path) -> None:
    assert grade_answer("math", "valid", "6/8", {"answer": "3/4"}, tmp_path) == {"correct": True, "grade": "exact"}
    assert grade_answer("mc", "valid", "B", {"answer": "C"}, tmp_path) == {"correct": False, "grade": "exact"}
    assert grade_answer("code", "unclosed", None, {"cases": []}, tmp_path) == {"correct": False, "grade": "unparsed"}


def test_zero_ml_partitions_and_non_anticipation() -> None:
    mc_q = "Which law holds?\n\nA. First\nB. Second\nC. Third\nD. Fourth"
    code_q = "Read two integers from standard input and print their sum.\nSample Input:\n1 2"
    math_q = "Find the sum of all positive divisors of 360."

    assert detect_prompt_shape(mc_q) == "option_list"
    assert detect_prompt_shape(code_q) == "io_spec"
    assert detect_prompt_shape(math_q) == "symbolic_stem"

    dev_rows = [
        {"id": "m1", "domain": "math", "question": math_q, "prompt_tokens": 100, "tier": "gate"},
        {"id": "m2", "domain": "math", "question": math_q + " Show steps.", "prompt_tokens": 220, "tier": "gate"},
        {"id": "c1", "domain": "mc", "question": mc_q, "prompt_tokens": 150, "tier": "gate"},
        {"id": "c2", "domain": "mc", "question": mc_q + "\nE. Fifth", "prompt_tokens": 300, "tier": "gate"},
        {"id": "k1", "domain": "code", "question": code_q, "prompt_tokens": 250, "tier": "gate"},
        {"id": "k2", "domain": "code", "question": code_q + "\nConstraints: N <= 10", "prompt_tokens": 500, "tier": "gate"},
    ]
    specs = {scheme: fit_partition(scheme, dev_rows) for scheme in PARTITION_SCHEMES}
    assert specs["blind"].classes == ("all",)
    assert specs["domain"].classes == ("math", "mc", "code")
    assert len(specs["geometry"].classes) == 6
    assert len(specs["domain_length"].classes) == 6

    # Non-anticipation: geometry classification depends strictly on lexical text + prompt_tokens, never oracle domain.
    c_no_dom = classify_prompt(specs["geometry"], code_q, 200, domain=None)
    c_wrong_dom = classify_prompt(specs["geometry"], code_q, 200, domain="math")
    assert c_no_dom == c_wrong_dom == "io_spec:short"
    assert classify_prompt(specs["geometry"], code_q, 450) == "io_spec:long"

    assert classify_prompt(specs["domain_length"], math_q, 100, domain="math") == "math:short"
    assert classify_prompt(specs["domain_length"], math_q, 220, domain="math") == "math:long"


def test_build_write_load_panel_and_tamper_detection(tmp_path: Path) -> None:
    math_src = Source("math", "repo/math", "rev", "algebra/test.parquet", 0, "0" * 64)
    mc_src = Source("mc", "repo/mc", "rev", "data/test.parquet", 0, "0" * 64)
    code_src = Source("code", "repo/code", "rev", "test.jsonl", 0, "0" * 64)

    rows = []
    for i in range(6):
        rows.append(
            (
                math_src,
                i,
                {"problem": f"Compute {i} + 1.", "level": "Level 4", "solution": rf"\boxed{{{i + 1}}}"},
            )
        )
        rows.append(
            (
                mc_src,
                i,
                {
                    "question_id": f"mc-{i}",
                    "category": "physics",
                    "src": "stem-phys",
                    "question": f"Physics question {i}?",
                    "options": ["Opt1", "Opt2", "Opt3", "Opt4"],
                    "answer_index": i % 4,
                    "answer": "ABCD"[i % 4],
                },
            )
        )
        pub = [{"input": "0\n", "output": "0\n", "testtype": "stdin"}]
        priv = [{"input": f"{k}\n", "output": f"{k + i}\n", "testtype": "stdin"} for k in range(1, 10)]
        rows.append(
            (
                code_src,
                i,
                {
                    "platform": "atcoder",
                    "contest_date": "2025-02-01T00:00:00",
                    "question_id": f"abc_{i}",
                    "question_content": f"Add {i} to standard input integer.",
                    "metadata": "{}",
                    "starter_code": "",
                    "difficulty": "easy",
                    "public_test_cases": json.dumps(pub),
                    "private_test_cases": json.dumps(priv),
                },
            )
        )

    panel = build_panel(rows, counts={"math": 2, "mc": 2, "code": 2})
    dev_ids = {q["id"] for q in panel.questions["dev"]}
    held_ids = {q["id"] for q in panel.questions["heldout"]}
    assert len(dev_ids) == 6 and len(held_ids) == 6
    assert dev_ids.isdisjoint(held_ids)

    panel_dir = tmp_path / "panel_out"
    os.mkdir(panel_dir, 0o700)
    write_panel(panel_dir, panel)

    loaded_dev, _ = load_questions(panel_dir, heldout=False)
    loaded_held, _ = load_questions(panel_dir, heldout=True)
    assert [r["id"] for r in loaded_dev] == [r["id"] for r in panel.questions["dev"]]
    assert [r["id"] for r in loaded_held] == [r["id"] for r in panel.questions["heldout"]]
    labels_dev, _ = load_labels(panel_dir, heldout=False)
    assert set(labels_dev) == dev_ids

    # Tampering with questions.jsonl must trigger SHA-256 verification failure.
    (panel_dir / "dev" / "questions.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_questions(panel_dir, heldout=False)


def test_partition_prefers_canonical_gate_prompt() -> None:
    rows = [
        {"id": "q", "domain": "math", "question": "Solve.", "tier": tier, "cap": cap, "prompt_tokens": tokens}
        for tier, cap, tokens in (("specialist", 0, 900), ("gate", 512, 200), ("gate", 0, 100))
    ]
    for scheme in ("geometry", "domain_length"):
        for panel, expected in ((rows, 100), (rows[:2], 200)):
            for order in (panel, list(reversed(panel))):
                assert list(fit_partition(scheme, order).medians.values()) == [float(expected)]
        assert list(fit_partition(scheme, [rows[0]]).medians.values()) == [900.0]
