"""Three-domain benchmark panel, forced-answer parsing, exact grading, and zero-ML prompt partitions."""

from __future__ import annotations

import base64
import binascii
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import stat
from statistics import median
from typing import Any, BinaryIO
import unicodedata
import zlib

from .judge import read_cell, same_stdout, score_code, write_cell

DOMAINS = ("math", "mc", "code")
SPLITS = ("dev", "heldout")
PARTITION_SCHEMES = ("blind", "geometry", "domain", "domain_length")
PROMPT_SHAPES = ("option_list", "io_spec", "symbolic_stem")

SALT = "routing-stage2-panel-v1"
COUNTS = {"math": 150, "mc": 150, "code": 120}
QUESTION_MAX_UTF8_BYTES = 3700
MATH_LEVELS = ("4", "5")
MC_CATEGORIES = ("physics", "chemistry", "engineering")
MC_LETTERS = "ABCDEFGHIJ"
CODE_DIFFICULTIES = ("easy", "medium")
CODE_MIN_CASES = 8
CODE_MAX_CASES = 16
CODE_MAX_CASE_BYTES = 64 * 1024
QUESTION_FIELDS = {"id", "domain", "question"}

INSTRUCTIONS = {
    "math": (
        "Solve the problem. End your response with the final answer alone on the last line as <answer>N</answer>, "
        "where N is one number: an integer, a decimal or a fraction such as 3/4, with no units or words."
    ),
    "mc": (
        "Answer the multiple-choice question. End your response with the letter of the correct option alone "
        "on the last line as <answer>X</answer>."
    ),
    "code": (
        "Solve the programming problem with a Python 3 program that reads standard input and writes standard "
        "output. End your response with the complete program in one ```python fenced block and write nothing after it."
    ),
}
OPEN = {"math": "<answer", "mc": "<answer", "code": "```python\n"}
CLOSE = {"math": "</answer>", "mc": "</answer>", "code": "\n```"}
ANSWER_TOKENS = {"math": 64, "mc": 64, "code": 1024}
PARSE_STATUSES = ("valid", "invalid", "unclosed")

KEPT_GRADED_FIELDS = (
    "id",
    "domain",
    "tier",
    "cap",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "answer_tokens",
    "cue_tokens",
    "reasoning_truncated",
    "answer_window_full",
    "parse_status",
    "unresolved",
    "low_decile_confidence",
)

_MAX_CASE_JSON_BYTES = 64 * 1024 * 1024
_MAX_ROW_BYTES = 128 * 1024 * 1024
_ROOT = Path(__file__).resolve().parents[2]

_TEX_TOKEN = re.compile(r"\\(?:[A-Za-z]+|[^\n])|[{}]")
_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
_SCALAR = re.compile(_NUMBER)
_SLASH = re.compile(rf"({_NUMBER})\s*/\s*({_NUMBER})")
_LATEX_FRACTION = re.compile(r"([+-]?)\s*\\(?:frac|dfrac|tfrac)\s*")
_MATH_DELIMITERS = (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"))
_BOXED = re.compile(r"\\boxed\s*\{(.*)\}", re.S)
_LETTER = re.compile(r"\(?([A-J])\)?\.?")

_OPTION_LINE = re.compile(r"(?m)^[A-J]\.\s+\S")
_IO_SPEC = re.compile(
    r"(?is)(\bstandard input\b|\bstdin\b|\bsample input\b|\binput format\b|\bconstraints\b[\s\S]{0,600}\binput\b)"
)

_MULTI_OR_SPECIAL = re.compile(
    r"\b(?:interactive|output[- ]only|special judge|floating[- ]point)\b"
    r"|\b(?:absolute|relative) (?:or (?:absolute|relative) )?error\b"
    r"|\b(?:if (?:there (?:are|is) )?(?:multiple|several)|if there (?:are|is) (?:more than one|many))"
    r" (?:[a-z]+ ){0,3}(?:answers?|solutions?|outputs?)\b"
    r"|\b(?:in any order|any of them|one of them|not unique|any (?:valid|correct|possible) (?:answer|solution|output))\b"
    r"|\b(?:print|output) any\b"
)


@dataclass(frozen=True)
class Question:
    """Arrival-visible request payload; labels and counterfactual lengths are never attached."""

    id: str
    domain: str
    question: str
    prompt_tokens: tuple[int, int] | None = None


@dataclass(frozen=True)
class PartitionSpec:
    """Zero-ML arrival-time class partition (Proposition 9)."""

    scheme: str
    medians: Mapping[str, float]
    classes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.scheme not in PARTITION_SCHEMES:
            raise ValueError(f"unknown partition scheme: {self.scheme!r}")
        if not self.classes:
            raise ValueError("PartitionSpec.classes must be nonempty")


def detect_prompt_shape(question: str) -> str:
    """Deterministic O(1) lexical shape detector using only observable prompt formatting."""
    if len(_OPTION_LINE.findall(question)) >= 4:
        return "option_list"
    if _IO_SPEC.search(question):
        return "io_spec"
    return "symbolic_stem"


def _prompt_row_priority(row: Mapping[str, Any]) -> tuple[int, int, int]:
    """Prefer gate cap 0, then the smallest available gate cap."""
    if row.get("tier") != "gate":
        return (1, 0, 0)
    cap = row.get("cap")
    if cap is None:
        return (0, 2, 0)
    cap = int(cap)
    return (0, 0 if cap == 0 else 1, cap)


def fit_partition(scheme: str, dev_rows: Sequence[Mapping[str, Any]]) -> PartitionSpec:
    """Calibrate deterministic prompt-length medians on dev rows only (zero neural weights)."""
    if scheme not in PARTITION_SCHEMES:
        raise ValueError(f"unknown partition scheme {scheme!r}; expected one of {PARTITION_SCHEMES}")
    if scheme == "blind":
        return PartitionSpec("blind", {}, ("all",))
    if scheme == "domain":
        present = tuple(d for d in DOMAINS if any(r.get("domain") == d for r in dev_rows)) or DOMAINS
        return PartitionSpec("domain", {}, present)

    if not dev_rows:
        raise ValueError(f"fit_partition({scheme!r}) requires nonempty dev rows")

    by_id: dict[str, tuple[str, int]] = {}
    priorities: dict[str, tuple[int, int, int]] = {}
    for row in dev_rows:
        qid = str(row["id"])
        pt = row.get("prompt_tokens")
        if isinstance(pt, (list, tuple)):
            p_val = int(pt[0])
        elif type(pt) is int and pt >= 0:
            p_val = pt
        else:
            raise ValueError(f"row {qid!r} missing valid prompt_tokens for partition calibration")
        if scheme == "geometry":
            text = row.get("question")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"row {qid!r} missing question text for geometry partition")
            group = detect_prompt_shape(text)
        else:
            domain = row.get("domain")
            if domain not in DOMAINS:
                raise ValueError(f"row {qid!r} has invalid domain {domain!r}")
            group = str(domain)
        priority = _prompt_row_priority(row)
        if qid not in by_id or priority < priorities[qid]:
            by_id[qid] = (group, p_val)
            priorities[qid] = priority

    buckets: dict[str, list[int]] = defaultdict(list)
    for group, p_val in by_id.values():
        buckets[group].append(p_val)

    group_order = PROMPT_SHAPES if scheme == "geometry" else DOMAINS
    medians = {g: float(median(buckets[g])) for g in group_order if buckets.get(g)}
    classes: list[str] = []
    for g in group_order:
        if g not in buckets:
            continue
        med = medians[g]
        has_short = any(p <= med for p in buckets[g])
        has_long = any(p > med for p in buckets[g])
        if has_short:
            classes.append(f"{g}:short")
        if has_long:
            classes.append(f"{g}:long")
    return PartitionSpec(scheme, medians, tuple(classes))


def classify_prompt(
    spec: PartitionSpec,
    question: str,
    prompt_tokens: int,
    *,
    domain: str | None = None,
) -> str:
    """Assign an arrival to its observable partition class."""
    if spec.scheme == "blind":
        return "all"
    if spec.scheme == "domain":
        if domain not in spec.classes:
            raise ValueError(f"domain partition requires known domain in {spec.classes}, got {domain!r}")
        return domain
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be a nonnegative integer, got {prompt_tokens!r}")
    if spec.scheme == "geometry":
        # Non-anticipating: never inspect oracle domain.
        if not isinstance(question, str) or not question.strip():
            raise ValueError("geometry partition requires nonempty question text")
        group = detect_prompt_shape(question)
    else:
        if domain not in DOMAINS:
            raise ValueError(f"domain_length partition requires valid domain, got {domain!r}")
        group = domain
    if group not in spec.medians:
        # Fall back to closest registered group if an unseen lexical shape occurs on held-out.
        group = next(iter(spec.medians))
    suffix = "short" if prompt_tokens <= spec.medians[group] else "long"
    candidate = f"{group}:{suffix}"
    if candidate in spec.classes:
        return candidate
    fallback = f"{group}:short" if suffix == "long" else f"{group}:long"
    return fallback if fallback in spec.classes else spec.classes[0]


# --- Normalization, Math Extraction, Answer Parsing & Grading ---


def normalize_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def question_id(question: str) -> str:
    normalized = normalize_question(question)
    if not normalized:
        raise ValueError("empty question")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def last_boxed(text: str) -> str | None:
    """Extract contents of the last balanced LaTeX \\boxed{...}."""
    starts: list[int | None] = []
    last: tuple[int, int] | None = None
    previous_box_end: int | None = None
    for token in _TEX_TOKEN.finditer(text):
        value = token[0]
        if value == "{":
            boxed = previous_box_end is not None and not text[previous_box_end : token.start()].strip()
            starts.append(token.end() if boxed else None)
        elif value == "}" and starts:
            start = starts.pop()
            if start is not None and (last is None or start > last[0]):
                last = (start, token.start())
        previous_box_end = token.end() if value == r"\boxed" else None
    return text[last[0] : last[1]] if last is not None else None


def _tex_operand(text: str) -> tuple[str, str]:
    text = text.lstrip()
    if text.startswith("{"):
        close = text.find("}")
        if close != -1:
            return text[1:close].strip(), text[close + 1 :]
    if text and text[0] in "0123456789":
        return text[0], text[1:]
    return "", text


def parse_math_answer(text: str) -> Fraction | None:
    """Parse an exact isolated rational literal (integer, decimal, slash fraction, or LaTeX frac)."""
    text = text.strip()
    if not text or len(text) > 256:
        return None
    for opening, closing in _MATH_DELIMITERS:
        if len(text) >= len(opening) + len(closing) and text.startswith(opening) and text.endswith(closing):
            text = text[len(opening) : -len(closing)].strip()
            break
    text = text.replace("−", "-").replace("{,}", ",")
    try:
        if _SCALAR.fullmatch(text):
            return Fraction(text.replace(",", ""))
        slash = _SLASH.fullmatch(text)
        if slash is not None:
            numerator, denominator = slash.groups()
            sign = 1
        else:
            latex = _LATEX_FRACTION.match(text)
            if latex is None:
                return None
            sign = -1 if latex[1] == "-" else 1
            numerator, tail = _tex_operand(text[latex.end() :])
            denominator, tail = _tex_operand(tail)
            if tail.strip() or not (_SCALAR.fullmatch(numerator) and _SCALAR.fullmatch(denominator)):
                return None
        return sign * Fraction(numerator.replace(",", "")) / Fraction(denominator.replace(",", ""))
    except ZeroDivisionError:
        return None


def cue(domain: str, cap: int) -> str:
    """Forced answer-opening string; omits trailing '>' so Qwen3 BPE merges '>A', '>-' naturally."""
    return OPEN[domain] if cap == 0 else "\n\n" + OPEN[domain]


def closed(domain: str, content: str) -> bool:
    return CLOSE[domain] in OPEN[domain][-1] + content


def parse_answer(domain: str, content: str) -> tuple[str, str | None]:
    """Strictly parse text written after the forced answer opening."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain: {domain!r}")
    text = OPEN[domain][-1] + content
    end = text.find(CLOSE[domain])
    if end < 0:
        return "unclosed", None
    body, rest = text[1:end], text[end + len(CLOSE[domain]) :]
    if rest.strip():
        return "invalid", None
    if domain == "code":
        return ("valid", body) if body.strip() else ("invalid", None)
    if not body.startswith(">"):
        return "invalid", None
    body = body[1:].strip()
    if domain == "mc":
        letter = _LETTER.fullmatch(body)
        return ("valid", letter[1]) if letter else ("invalid", None)
    if (boxed := _BOXED.fullmatch(body)) is not None:
        body = boxed[1]
    value = parse_math_answer(body)
    return ("valid", str(value)) if value is not None else ("invalid", None)


# Backward-compatible alias used in tests/callers.
parse = parse_answer


def grade_answer(
    domain: str,
    status: str,
    answer: str | None,
    label: Mapping[str, Any],
    judge_dir: Path | str,
) -> dict:
    """Grade one parsed answer; unparsed answers are wrong without invoking WASI."""
    if status != "valid" or answer is None:
        return {"correct": False, "grade": "unparsed"}
    if domain == "math":
        return {"correct": Fraction(answer) == Fraction(label["answer"]), "grade": "exact"}
    if domain == "mc":
        return {"correct": answer == label["answer"], "grade": "exact"}
    if domain == "code":
        result = score_code(answer, label["cases"], judge_dir)
        if not result.scored:
            raise RuntimeError(f"code judge could not score program: {result.diagnostic}: {result.detail}")
        return {"correct": result.correct, "grade": result.diagnostic, "passed_tests": result.passed_tests}
    raise ValueError(f"unknown domain: {domain!r}")


grade = grade_answer


def grade_rows(
    rows: Sequence[Mapping[str, Any]],
    labels: Mapping[str, Mapping[str, Any]],
    judge_dir: Path | str,
    workers: int = 1,
) -> list[dict]:
    """Grade a batch of raw visit rows across parallel WASI judge processes."""
    if workers < 1:
        raise ValueError("workers must be >= 1")

    def one(row: Mapping[str, Any]) -> dict:
        scored = grade_answer(row["domain"], row["parse_status"], row.get("answer"), labels[row["id"]], judge_dir)
        return {key: row[key] for key in KEPT_GRADED_FIELDS if key in row} | scored

    if workers == 1:
        return [one(r) for r in rows]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="judge") as pool:
        return list(pool.map(one, rows))


def grade_cells(
    run_dir: Path,
    labels: Mapping[str, Mapping[str, Any]],
    judge_dir: Path | str,
    workers: int = 1,
) -> int:
    """Grade every complete raw cell in run_dir/cells missing from run_dir/graded."""
    graded = 0
    for raw_path in sorted((run_dir / "cells").glob("*.jsonl.gz")):
        target = run_dir / "graded" / raw_path.name
        if target.exists():
            continue
        write_cell(target, grade_rows(read_cell(raw_path), labels, judge_dir, workers))
        graded += 1
    return graded


# --- Pinned Public Benchmark Sources & Split Construction ---


@dataclass(frozen=True)
class Source:
    component: str
    repo: str
    revision: str
    path: str
    size: int
    sha256: str

    def url(self, endpoint: str = "https://huggingface.co") -> str:
        return f"{endpoint.rstrip('/')}/datasets/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def local_path(self) -> str:
        return f"{self.component}/{self.path}"


_MATH_REPO = ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3")
_CODE_REPO = ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505")
SOURCES = (
    *(
        Source("math", *_MATH_REPO, f"{subject}/test-00000-of-00001.parquet", size, digest)
        for subject, size, digest in (
            ("algebra", 353114, "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5"),
            ("counting_and_probability", 175032, "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966"),
            ("geometry", 263835, "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a"),
            ("intermediate_algebra", 394797, "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb"),
            ("number_theory", 182003, "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9"),
            ("prealgebra", 267729, "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc"),
            ("precalculus", 242241, "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c"),
        )
    ),
    Source(
        "aime2024",
        "math-ai/aime24",
        "83a7f387baaa524a8bda0022eac0541582297103",
        "test-00000-of-00001.parquet",
        11183,
        "2602156eb2a0ab64393dc46617a3bfee3451ae3c985a7ea6ac2b55436e094a38",
    ),
    Source(
        "aime2025",
        "math-ai/aime25",
        "563bb8404243c5f09de6ec262f2db674fe5bce9b",
        "test.jsonl",
        15813,
        "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
    ),
    Source(
        "mc",
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "data/test-00000-of-00001.parquet",
        4144185,
        "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
    ),
    *(
        Source("code", *_CODE_REPO, f"test{version}.jsonl", size, digest)
        for version, size, digest in (
            ("", 1252609773, "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f"),
            ("2", 713377060, "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3"),
            ("3", 623360766, "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79"),
            ("4", 1204644685, "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da"),
            ("5", 557699297, "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214"),
            ("6", 134303240, "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
        )
    ),
)
LICENSES = {"math": "MIT", "aime2024": "Apache-2.0", "aime2025": "Apache-2.0", "mc": "MIT", "code": "cc (dataset card)"}


def specification() -> dict:
    return {
        "protocol": SALT,
        "counts_per_split": COUNTS.copy(),
        "sources": [
            {
                "component": s.component,
                "repo": s.repo,
                "hf_commit": s.revision,
                "path": s.path,
                "bytes": s.size,
                "sha256": s.sha256,
                "license": LICENSES[s.component],
            }
            for s in SOURCES
        ],
        "selection": {
            "order": "per domain, round robin over strata ordered by salted SHA-256; within a stratum by salted SHA-256 of ID",
            "split": "held-out takes the first questions in that order unused by prior calibration; dev takes the next ones",
            "dedup": "NFKC, casefold, collapse whitespace; one question per normalized text, smallest ID",
            "max_question_utf8_bytes": QUESTION_MAX_UTF8_BYTES,
        },
    }


def _rank(kind: str, value: str) -> tuple[str, str]:
    return hashlib.sha256(f"{SALT}\0{kind}\0{value}".encode("utf-8")).hexdigest(), value


@dataclass(frozen=True)
class Item:
    id: str
    domain: str
    question: str
    stratum: tuple[str, ...]
    label: dict


class _Ineligible(ValueError):
    """Row excluded by deterministic panel eligibility rules."""


def read_rows(source: Source, file: BinaryIO) -> Iterator[dict]:
    """Yield verified source rows after checking pinned byte size and SHA-256."""
    digest = hashlib.sha256()
    if source.path.endswith(".parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        data = file.read(source.size + 1)
        if len(data) != source.size or hashlib.sha256(data).hexdigest() != source.sha256:
            raise ValueError(f"source size or SHA-256 mismatch: {source.local_path}")
        yield from pq.ParquetFile(pa.BufferReader(data)).read().to_pylist()
        return
    rows, size = [], 0
    while line := file.readline(_MAX_ROW_BYTES + 1):
        if len(line) > _MAX_ROW_BYTES:
            raise ValueError(f"source row exceeds byte limit: {source.local_path}")
        size += len(line)
        digest.update(line)
        rows.append(line)
    if size != source.size or digest.hexdigest() != source.sha256:
        raise ValueError(f"source size or SHA-256 mismatch: {source.local_path}")
    for line in rows:
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"expected JSON objects in {source.local_path}")
        yield row


def _text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _single_utf8_string(raw: bytes) -> str:
    """Safely unwrap pickle protocol 4/5 single-string frame without invoking pickle VM."""
    if raw[:2] not in (b"\x80\x04", b"\x80\x05"):
        raise ValueError("unsupported private case envelope")
    pos = 2
    if raw[pos : pos + 1] == b"\x95":
        offset = pos + 9
        if int.from_bytes(raw[pos + 1 : offset], "little") != len(raw) - offset:
            raise ValueError("invalid private case frame")
        pos = offset
    width = {b"\x8c": 1, b"X": 4, b"\x8d": 8}.get(raw[pos : pos + 1])
    if width is None:
        raise ValueError("private case envelope must contain one string")
    start = pos + 1 + width
    stop = start + int.from_bytes(raw[pos + 1 : start], "little")
    if stop + 2 != len(raw) or raw[stop:] != b"\x94.":
        raise ValueError("invalid private case envelope length or trailer")
    return raw[start:stop].decode("utf-8")


def _case_rows(field: object, *, private: bool) -> list[dict[str, str]]:
    if isinstance(field, str):
        if private and not field.lstrip().startswith("["):
            if len(field) > _MAX_ROW_BYTES:
                raise ValueError("encoded private cases too large")
            try:
                compressed = base64.b64decode(field, validate=True)
                decoder = zlib.decompressobj()
                data = decoder.decompress(compressed, _MAX_CASE_JSON_BYTES + 1)
                if len(data) > _MAX_CASE_JSON_BYTES or not decoder.eof or decoder.unused_data:
                    raise ValueError("private case data exceeds limit or incomplete stream")
                field = _single_utf8_string(data)
            except (binascii.Error, zlib.error, UnicodeError) as exc:
                raise ValueError("invalid private case data") from exc
        if len(field) > _MAX_CASE_JSON_BYTES:
            raise ValueError("case JSON exceeds limit")
        try:
            field = json.loads(field)
        except (ValueError, RecursionError):
            raise ValueError("invalid case JSON array") from None
    if not isinstance(field, list) or not field:
        raise ValueError("expected nonempty case array")
    cases: list[dict[str, str]] = []
    for entry in field:
        if not isinstance(entry, dict) or entry.get("testtype") != "stdin":
            raise ValueError("expected stdin cases")
        stdin, stdout = entry.get("input"), entry.get("output")
        if not isinstance(stdin, str) or not isinstance(stdout, str):
            raise ValueError("expected string stdin and stdout")
        cases.append({"input": stdin, "output": stdout})
    return cases


def _code_cases(public_field: object, private_field: object) -> list[dict[str, str]]:
    public = {" ".join(c["input"].split()) for c in _case_rows(public_field, private=False)}
    hidden: dict[str, dict[str, str]] = {}
    for case in _case_rows(private_field, private=True):
        if len(case["input"].encode("utf-8")) + len(case["output"].encode("utf-8")) > CODE_MAX_CASE_BYTES:
            continue
        if not case["output"].split() or "\0" in case["input"] or "\0" in case["output"]:
            continue
        key = " ".join(case["input"].split())
        if not key or key in public:
            continue
        if key in hidden and not same_stdout(case["output"], hidden[key]["output"]):
            raise ValueError("conflicting stdout for duplicate hidden input")
        hidden.setdefault(key, case)
    # Rank cases with Stage 1 salt compatibility for identical deterministic case subsets.
    case_rank = lambda k: (hashlib.sha256(f"routing-stage1-panel-v1\0case\0{k}".encode("utf-8")).hexdigest(), k)
    return [hidden[k] for k in sorted(hidden, key=case_rank)[:CODE_MAX_CASES]]


def _math_item(source: Source, index: int, row: Mapping[str, Any]) -> Item:
    question = _text(row, "problem")
    if source.component == "math":
        subject = source.path.split("/")[0]
        level = str(row.get("level")).removeprefix("Level ")
        if level not in MATH_LEVELS:
            raise _Ineligible("level")
        uid, stratum = f"math:hendrycks-test:{subject}:{index}", ("math", subject, level)
        boxed = last_boxed(_text(row, "solution"))
        value = parse_math_answer(boxed) if boxed is not None else None
        if value is None:
            raise _Ineligible("not_exact_rational")
    else:
        year = source.component.removeprefix("aime")
        uid, stratum = f"math:aime{year}:{row['id']}", ("aime", year)
        raw = last_boxed(_text(row, "solution")) if year == "2024" else str(row.get("answer"))
        value = parse_math_answer(raw) if raw is not None else None
        if value is None or value.denominator != 1 or not 0 <= value <= 999:
            raise ValueError("AIME answer is not an integer from 0 to 999")
    return Item(uid, "math", question, stratum, {"answer": str(value)})


def _mc_item(row: Mapping[str, Any]) -> Item:
    category = _text(row, "category")
    if category not in MC_CATEGORIES:
        raise _Ineligible("category")
    options = row.get("options")
    if (
        not isinstance(options, list)
        or not 4 <= len(options) <= len(MC_LETTERS)
        or any(not isinstance(x, str) or not x.strip() for x in options)
        or len({" ".join(x.split()) for x in options}) != len(options)
    ):
        raise _Ineligible("options")
    index = row.get("answer_index")
    if type(index) is not int or not 0 <= index < len(options) or row.get("answer") != MC_LETTERS[index]:
        raise ValueError("answer letter does not match answer_index")
    lines = [f"{letter}. {option.strip()}" for letter, option in zip(MC_LETTERS, options)]
    question = _text(row, "question").strip() + "\n\n" + "\n".join(lines)
    family = _text(row, "src").split("-")[0]
    return Item(f"mc:mmlu-pro:{row['question_id']}", "mc", question, (category, family), {"answer": row["answer"]})


def _code_item(row: Mapping[str, Any]) -> Item:
    if _text(row, "platform") != "atcoder":
        raise _Ineligible("non_atcoder")
    parsed = datetime.fromisoformat(_text(row, "contest_date"))
    _ = (parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed).date()
    question = _text(row, "question_content")
    if len(question.encode("utf-8")) > QUESTION_MAX_UTF8_BYTES:
        raise _Ineligible("question_too_long")
    metadata = json.loads(_text(row, "metadata"))
    if not isinstance(metadata, dict) or not isinstance(row.get("starter_code"), str):
        raise ValueError("invalid code metadata")
    if row["starter_code"].strip() or metadata.get("func_name") or _MULTI_OR_SPECIAL.search(normalize_question(question)):
        raise _Ineligible("not_fixed_stdout")
    try:
        cases = _code_cases(row.get("public_test_cases"), row.get("private_test_cases"))
    except (ValueError, RecursionError):
        raise _Ineligible("unsupported_case_data") from None
    if len(cases) < CODE_MIN_CASES:
        raise _Ineligible("insufficient_hidden_cases")
    difficulty = _text(row, "difficulty")
    if difficulty not in CODE_DIFFICULTIES:
        raise _Ineligible("difficulty")
    return Item(f"code:atcoder:{_text(row, 'question_id')}", "code", question, (difficulty,), {"cases": cases})


def item(source: Source, index: int, row: Mapping[str, Any]) -> Item:
    if source.component == "mc":
        found = _mc_item(row)
    elif source.component == "code":
        found = _code_item(row)
    else:
        found = _math_item(source, index, row)
    if len(found.question.encode("utf-8")) > QUESTION_MAX_UTF8_BYTES:
        raise _Ineligible("question_too_long")
    return found


def _ordered(items: list[Item]) -> list[Item]:
    strata: dict[tuple[str, ...], list[Item]] = defaultdict(list)
    for x in items:
        strata[x.stratum].append(x)
    groups = [
        sorted(strata[key], key=lambda x: _rank("row", x.id))
        for key in sorted(strata, key=lambda key: _rank("stratum", "\0".join(key)))
    ]
    return [x for batch in zip_longest(*groups) for x in batch if x is not None]


@dataclass
class Panel:
    questions: dict[str, list[dict]]
    labels: dict[str, dict[str, dict]]
    manifest: dict


def build_panel(
    rows: Iterable[tuple[Source, int, Mapping[str, Any]]],
    prior_rows: Iterable[Mapping[str, Any]] = (),
    counts: Mapping[str, int] = COUNTS,
) -> Panel:
    """Build strictly disjoint heldout and dev splits from verified public source rows."""
    prior_ids, prior_text = set(), set()
    for row in prior_rows:
        prior_ids.add(_text(row, "id"))
        prior_text.add(normalize_question(_text(row, "question")))
    rejected: Counter[str] = Counter()
    by_id: dict[str, Item] = {}
    for source, index, row in rows:
        try:
            found = item(source, index, row)
        except _Ineligible as exc:
            rejected[f"{source.component}/{exc}"] += 1
            continue
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source.local_path} row {index}: {exc}") from None
        if by_id.setdefault(found.id, found) != found:
            raise ValueError(f"conflicting rows for source ID {found.id}")
    pools: dict[str, list[Item]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for found in sorted(by_id.values(), key=lambda x: x.id):
        key = (found.domain, normalize_question(found.question))
        if key in seen:
            rejected[f"{found.domain}/duplicate_question"] += 1
            continue
        seen.add(key)
        pools[found.domain].append(found)

    chosen: dict[str, list[Item]] = {split: [] for split in SPLITS}
    used_by_prior: Counter[str] = Counter()
    for domain in DOMAINS:
        order = _ordered(pools[domain])
        old = {x.id for x in order if x.id in prior_ids or normalize_question(x.question) in prior_text}
        used_by_prior[domain] = len(old)
        heldout = [x for x in order if x.id not in old][: counts[domain]]
        taken = {x.id for x in heldout}
        dev = [x for x in order if x.id not in taken][: counts[domain]]
        if len(heldout) < counts[domain] or len(dev) < counts[domain]:
            raise ValueError(f"{domain}: {len(order)} eligible questions cannot fill both splits")
        chosen["heldout"] += heldout
        chosen["dev"] += dev

    manifest = specification()
    manifest["exclusions"] = dict(sorted(rejected.items()))
    manifest["stage1"] = {
        "questions": len(prior_text),
        "in_eligible_pool": dict(used_by_prior),
        "in_dev": sum(x.id in prior_ids or normalize_question(x.question) in prior_text for x in chosen["dev"]),
    }
    manifest["splits"] = {
        split: {"ids": [x.id for x in split_rows], "strata": dict(Counter("/".join(x.stratum) for x in split_rows))}
        for split, split_rows in chosen.items()
    }
    questions = {
        split: [{"id": x.id, "domain": x.domain, "question": x.question} for x in split_rows]
        for split, split_rows in chosen.items()
    }
    labels = {split: {x.id: x.label for x in split_rows} for split, split_rows in chosen.items()}
    return Panel(questions, labels, manifest)


def _encode_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _private_dir(path: Path, *, create: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError("refusing symlinked private directory")
    path = path.resolve()
    if path == _ROOT or _ROOT in path.parents:
        raise ValueError("keep benchmark artifacts outside the Git checkout")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError(f"private directory must be owned by current user with mode 0700: {path}")
    return path


def write_panel(directory: Path, panel: Panel, prior_files: Mapping[str, bytes] = {}) -> Path:
    """Atomically materialize dev/ and heldout/ splits and commit manifest.json last."""
    directory = _private_dir(directory, create=True)
    if any(directory.iterdir()):
        raise ValueError("panel directory is not empty; refusing to overwrite existing panel")
    inventory = {}
    for split in SPLITS:
        _private_dir(directory / split, create=True)
        for name, data in (
            (f"{split}/questions.jsonl", b"".join(map(_encode_json, panel.questions[split]))),
            (f"{split}/labels.json", _encode_json(panel.labels[split])),
        ):
            fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            inventory[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = dict(panel.manifest, files=inventory)
    manifest["stage1"] = dict(
        manifest["stage1"],
        files={name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()} for name, raw in prior_files.items()},
    )
    fd = os.open(directory / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(_encode_json(manifest))
        file.flush()
        os.fsync(file.fileno())
    return directory / "manifest.json"


def _split_file(panel_dir: Path, name: str, *, heldout: bool) -> tuple[bytes, str, dict]:
    split = "heldout" if heldout else "dev"
    directory = _private_dir(panel_dir)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("protocol") != SALT:
        raise ValueError("panel manifest protocol mismatch")
    path = directory / split / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular panel file {split}/{name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if manifest["files"].get(f"{split}/{name}") != {"bytes": len(raw), "sha256": digest}:
        raise ValueError(f"panel file {split}/{name} failed SHA-256 verification against manifest.json")
    return raw, digest, manifest


def load_questions(panel_dir: Path, *, heldout: bool = False) -> tuple[list[dict], str]:
    """Load dev questions, or heldout questions ONLY when heldout=True."""
    raw, digest, manifest = _split_file(panel_dir, "questions.jsonl", heldout=heldout)
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = [row.get("id") for row in rows]
    expected_ids = manifest["splits"]["heldout" if heldout else "dev"]["ids"]
    if (
        any(
            not isinstance(row, dict)
            or row.keys() != QUESTION_FIELDS
            or row["domain"] not in DOMAINS
            or not all(isinstance(row[k], str) and row[k].strip() for k in QUESTION_FIELDS)
            for row in rows
        )
        or ids != expected_ids
    ):
        raise ValueError("panel questions do not match schema or manifest split order")
    return rows, digest


def load_labels(panel_dir: Path, *, heldout: bool = False) -> tuple[dict[str, dict], str]:
    raw, digest, manifest = _split_file(panel_dir, "labels.json", heldout=heldout)
    labels = json.loads(raw)
    expected_ids = manifest["splits"]["heldout" if heldout else "dev"]["ids"]
    if not isinstance(labels, dict) or sorted(labels) != sorted(expected_ids):
        raise ValueError("panel labels do not match manifest split IDs")
    return labels, digest
