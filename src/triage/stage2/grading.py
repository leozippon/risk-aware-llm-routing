"""Grade complete Stage 2 cells: exact math and letters on the host, code in the WASI judge."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

from . import answer


def write_cell(path: Path, rows: list[dict]) -> None:
    """Replace atomically, so a killed job leaves only whole cells."""
    temporary = path.with_name(path.name + ".tmp")
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    temporary.write_bytes(gzip.compress(data.encode()))
    temporary.replace(path)


def read_cell(path: Path) -> list[dict]:
    return [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]


KEPT = ("id", "domain", "tier", "cap", "prompt_tokens", "completion_tokens", "reasoning_tokens", "answer_tokens",
        "cue_tokens", "reasoning_truncated", "answer_window_full", "parse_status", "unresolved", "low_decile_confidence")


def grade_rows(rows: list[dict], labels: dict[str, dict], judge_dir: Path, workers: int) -> list[dict]:
    """Each code grade runs in its own judge process; a judge failure stops grading."""
    def one(row: dict) -> dict:
        result = answer.grade(row["domain"], row["parse_status"], row["answer"], labels[row["id"]], judge_dir)
        return {key: row[key] for key in KEPT if key in row} | result

    with ThreadPoolExecutor(workers, thread_name_prefix="judge") as pool:
        return list(pool.map(one, rows))


def grade_cells(run_dir: Path, labels: dict[str, dict], judge_dir: Path, workers: int) -> int:
    """Grade every complete raw cell that has no graded file yet. Returns the number graded."""
    graded = 0
    for raw in sorted((run_dir / "cells").glob("*.jsonl.gz")):
        target = run_dir / "graded" / raw.name
        if target.exists():
            continue
        write_cell(target, grade_rows(read_cell(raw), labels, judge_dir, workers))
        graded += 1
    return graded
