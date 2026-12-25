"""Unit and WASI integration tests for triage.judge."""

from __future__ import annotations

from pathlib import Path

import pytest

from triage.judge import (
    DEFAULT_RUNTIME_DIR,
    CodeScore,
    read_cell,
    runtime_checksums,
    same_stdout,
    score_code,
    usable_cpus,
    write_cell,
)


def test_atomic_cell_io_roundtrip(tmp_path: Path) -> None:
    cell_path = tmp_path / "graded" / "specialist_cap4096.jsonl.gz"
    rows = [
        {"id": "q1", "domain": "math", "correct": True, "tokens": 120},
        {"id": "q2", "domain": "code", "correct": False, "tokens": 540},
    ]
    write_cell(cell_path, rows)
    assert not cell_path.with_name(cell_path.name + ".tmp").exists()
    assert read_cell(cell_path) == rows


def test_usable_cpus_respects_cgroup_v2_and_v1_quotas(tmp_path: Path) -> None:
    cg2 = tmp_path / "cg2"
    cg2.mkdir()
    (cg2 / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    assert 1 <= usable_cpus(cg2) <= 2

    (cg2 / "cpu.max").write_text("max 100000\n", encoding="utf-8")
    assert usable_cpus(cg2) >= 1

    cg1 = tmp_path / "cg1"
    (cg1 / "cpu").mkdir(parents=True)
    (cg1 / "cpu/cpu.cfs_quota_us").write_text("100000\n", encoding="utf-8")
    (cg1 / "cpu/cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    assert usable_cpus(cg1) == 1


def test_same_stdout_exact_and_decimal_equivalence() -> None:
    assert same_stdout("42\n", "42")
    assert same_stdout(b"1.500 2.0\n", "1.5 2")
    assert not same_stdout("1.5001\n", "1.5")
    assert not same_stdout("nan\n", "NaN")
    assert not same_stdout("+Infinity\n", "inf")
    assert not same_stdout("1\n2\n", "1\n")


def test_runtime_checksums_rejects_symlinks_and_validates_files(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    rt.mkdir()
    (rt / "a.txt").write_text("alpha", encoding="utf-8")
    manifest = runtime_checksums(rt)
    assert "a.txt" in manifest

    (rt / "bad_link").symlink_to(rt / "a.txt")
    with pytest.raises(ValueError):
        runtime_checksums(rt)


def test_score_code_validation_and_wasi_execution(tmp_path: Path) -> None:
    bad_cases = score_code("print(1)\n", [], tmp_path)
    assert bad_cases.diagnostic == "invalid_cases"
    assert not bad_cases.scored

    bad_src = score_code("```javascript\nconsole.log(1)\n```", [{"input": "1\n", "output": "1\n"}], tmp_path)
    assert bad_src == CodeScore(False, False, "invalid_source", 0, 1)
    assert bad_src.scored

    missing_rt = score_code("print(1)\n", [{"input": "", "output": "1\n"}], tmp_path / "nonexistent")
    assert missing_rt.diagnostic == "infrastructure_error"
    assert not missing_rt.scored

    if not (DEFAULT_RUNTIME_DIR / "SHA256SUMS").is_file():
        pytest.skip(f"WASI judge runtime not provisioned at {DEFAULT_RUNTIME_DIR}")

    cases = [{"input": "3 4\n", "output": "7\n"}, {"input": "10 -2\n", "output": "8\n"}]
    accepted = score_code("a, b = map(int, input().split())\nprint(a + b)\n", cases, DEFAULT_RUNTIME_DIR)
    assert accepted.correct is True
    assert accepted.diagnostic == "accepted"
    assert accepted.passed_tests == 2

    wrong = score_code("```python\na, b = map(int, input().split())\nprint(a - b)\n```", cases, DEFAULT_RUNTIME_DIR)
    assert wrong.correct is False
    assert wrong.diagnostic == "wrong_answer"

    syntax = score_code("def broken(:\n    pass\n", cases, DEFAULT_RUNTIME_DIR)
    assert syntax.correct is False
    assert syntax.readable is False
    assert syntax.diagnostic == "syntax_error"
