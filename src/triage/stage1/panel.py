"""Pinned Stage 1 inputs and pure math/stdout comparators; never run generated code."""

from __future__ import annotations

import base64
import binascii
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
from itertools import zip_longest
import json
import re
from typing import BinaryIO, ContextManager, Literal, TypedDict
import unicodedata
import zlib

Split = Literal["train", "calibration", "test"]
Domain = Literal["math", "code"]
SPLITS: tuple[Split, ...] = ("train", "calibration", "test")
DOMAINS: tuple[Domain, ...] = ("math", "code")
COUNTS: dict[Split, int] = {"train": 24, "calibration": 24, "test": 32}
PROBE_COUNT = 8  # Per domain, in calibration file order.
QUESTION_MAX_UTF8_BYTES = 3700
PROMPT_MAX_TOKENS = 4096
SALT = "routing-stage1-panel-v1"


class Question(TypedDict):
    id: str
    split: Split
    domain: Domain
    question: str


class Case(TypedDict):
    input: str
    output: str


class MathLabel(TypedDict):
    answer: str


class CodeLabel(TypedDict):
    cases: list[Case]
    case_source: Literal["livecodebench_private"]


Label = MathLabel | CodeLabel


@dataclass(frozen=True)
class Source:
    component: Literal["math_train", "math_test", "code"]
    repo: str
    revision: str
    path: str
    size: int
    expected_sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def local_path(self) -> str:
        return f"{self.component}/{self.path}"


SOURCES = (
    *(Source("math_train", "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3",
             f"{topic}/train-00000-of-00001.parquet", size, digest)
      for topic, size, digest in (
          ("algebra", 505186, "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f"),
          ("counting_and_probability", 329354, "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31"),
          ("geometry", 549388, "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f"),
          ("intermediate_algebra", 575154, "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6"),
          ("number_theory", 308653, "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4"),
          ("prealgebra", 383626, "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc"),
          ("precalculus", 353745, "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e"),
      )),
    Source("math_test", "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
           "test.jsonl", 446564, "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    *(Source("code", "livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
             f"test{version}.jsonl", size, digest)
      for version, size, digest in (
          (3, 623360766, "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79"),
          (4, 1204644685, "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da"),
          (5, 557699297, "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214"),
          (6, 134303240, "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
      )),
)

CODE_CAL_START = date(2024, 10, 1)
CODE_TEST_START = date(2025, 2, 1)
CODE_MIN_CASES = 8
CODE_MAX_CASES = 16
CODE_MAX_CASE_BYTES = 64 * 1024  # UTF-8 bytes of stdin plus expected stdout.
_MAX_CASE_JSON_BYTES = 64 * 1024 * 1024
_MAX_SOURCE_ROW_BYTES = 128 * 1024 * 1024
_MATH_LEVELS = (4, 5)
_MULTI_OR_SPECIAL = re.compile(
    r"\b(?:interactive|output[- ]only|special judge|floating[- ]point)\b"
    r"|\b(?:absolute|relative) (?:or (?:absolute|relative) )?error\b"
    r"|\b(?:if (?:there (?:are|is) )?(?:multiple|several)|if there (?:are|is) (?:more than one|many))"
    r" (?:[a-z]+ ){0,3}(?:answers?|solutions?|outputs?)\b"
    r"|\b(?:in any order|any of them|one of them|not unique|any (?:valid|correct|possible) (?:answer|solution|output))\b"
    r"|\b(?:print|output) any\b"
)


def specification() -> dict:
    """Protocol and source pins, without opening any source rows or split artifacts."""
    return {
        "protocol": SALT,
        "counts_per_domain": COUNTS.copy(),
        "calibration_probe_per_domain": PROBE_COUNT,
        "sources": [
            {"component": s.component, "repo": s.repo, "hf_commit": s.revision, "path": s.path,
             "bytes": s.size, "expected_sha256": s.expected_sha256, "url": s.url, "cache_path": s.local_path}
            for s in SOURCES
        ],
        "selection": {
            "ordering": "round robin strata ordered by salted SHA-256; within stratum, salted SHA-256 of ID",
            "dedup": "NFKC, casefold, collapse whitespace; repeated IDs must agree; smallest eligible ID within pool",
            "question_limit": {
                "max_utf8_bytes_before_selection": QUESTION_MAX_UTF8_BYTES,
                "max_prompt_tokens_including_full_native_template": PROMPT_MAX_TOKENS,
                "preflight": "tokenize the complete native prompt separately; fail on any overflow, no truncation or redraw",
            },
            "math": {
                "levels": list(_MATH_LEVELS),
                "answer": "exact scalar rational; last balanced boxed in train solution, answer field in MATH-500",
                "strata": ["subject", "level"],
                "splits": "first 24 and next 24 from official train; 32 from MATH-500 only",
                "overlap": "any MATH-500 normalized question excludes overlapping train rows before eligibility",
            },
            "code": {
                "platform": "atcoder",
                "split_windows_utc": {"train_before": CODE_CAL_START.isoformat(),
                                      "calibration_before": CODE_TEST_START.isoformat(),
                                      "test_from": CODE_TEST_START.isoformat()},
                "strata": ["difficulty"],
                "eligibility": "no starter code or function name; stdin tests; exclude marked special, interactive, "
                               "tolerance, and nonunique-output tasks by statement (conservative heuristic)",
                "excluded_statement_regex": _MULTI_OR_SPECIAL.pattern,
                "overlap": "discard normalized questions occurring in more than one code window",
                "cases": {"source": "private only; JSON or strictly recognized serialized single UTF-8 string",
                          "min": CODE_MIN_CASES, "max": CODE_MAX_CASES, "max_case_bytes": CODE_MAX_CASE_BYTES,
                          "order": "salted SHA-256 of normalized input; remove public and duplicate inputs",
                          "coverage": "hidden subset, not the entire official suite or public sample scoring",
                          "comparison": "same line count after outer trim; trimmed lines match literally or as "
                                        "equal sequences of finite exact Decimal tokens, without tolerance"},
            },
        },
    }


def normalize_question(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _rank(kind: str, value: str) -> tuple[str, str]:
    return (hashlib.sha256(f"{SALT}\0{kind}\0{value}".encode()).hexdigest(), value)


_TEX_TOKEN = re.compile(r"\\(?:[A-Za-z]+|[^\n])|[{}]")


def last_boxed(text: str) -> str | None:
    """Return the contents of the last balanced LaTeX \\boxed, ignoring escaped braces."""
    starts: list[int | None] = []
    last: tuple[int, int] | None = None
    previous_box_end: int | None = None
    for token in _TEX_TOKEN.finditer(text):
        value = token[0]
        if value == "{":
            boxed = previous_box_end is not None and not text[previous_box_end:token.start()].strip()
            starts.append(token.end() if boxed else None)
        elif value == "}" and starts:
            start = starts.pop()
            if start is not None and (last is None or start > last[0]):
                last = (start, token.start())
        previous_box_end = token.end() if value == r"\boxed" else None
    return text[last[0]:last[1]] if last is not None else None


_NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
_SCALAR = re.compile(_NUMBER)
_SLASH = re.compile(rf"({_NUMBER})\s*/\s*({_NUMBER})")
_LATEX_FRACTION = re.compile(r"([+-]?)\s*\\(?:frac|dfrac|tfrac)\s*")
_MATH_DELIMITERS = (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"))


def _tex_operand(text: str) -> tuple[str, str]:
    text = text.lstrip()
    if text.startswith("{"):
        close = text.find("}")
        if close != -1:
            return text[1:close].strip(), text[close + 1:]
    if text and text[0] in "0123456789":
        return text[0], text[1:]
    return "", text


def parse_math_answer(text: str) -> Fraction | None:
    """Parse an isolated rational literal, not expressions, units, or approximate values."""
    text = text.strip()
    if len(text) > 256:
        return None
    for opening, closing in _MATH_DELIMITERS:
        if len(text) >= len(opening) + len(closing) and text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)].strip()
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
            numerator, tail = _tex_operand(text[latex.end():])
            denominator, tail = _tex_operand(tail)
            if tail.strip() or not (_SCALAR.fullmatch(numerator) and _SCALAR.fullmatch(denominator)):
                return None
        return sign * Fraction(numerator.replace(",", "")) / Fraction(denominator.replace(",", ""))
    except ZeroDivisionError:
        return None


def extract_math_answer(response: str) -> Fraction | None:
    """Use the last balanced box, a final Answer: line, or a standalone scalar."""
    if (boxed := last_boxed(response)) is not None:
        return parse_math_answer(boxed)
    if (scalar := parse_math_answer(response)) is not None:
        return scalar
    lines = response.strip().splitlines()
    line = re.fullmatch(r"(?:final\s+)?answer:\s*(.+)", lines[-1].strip(), re.IGNORECASE) if lines else None
    return parse_math_answer(line[1]) if line else None


def score_math(response: str, answer: str) -> bool:
    expected = parse_math_answer(answer)
    if expected is None:
        raise ValueError("invalid math label")
    return extract_math_answer(response) == expected


def score_stdout(observed: str, expected: str) -> bool:
    """Compare stdout text using the Stage 1 judge's linewise exact-match rule."""
    actual_lines, expected_lines = observed.strip().split("\n"), expected.strip().split("\n")
    if len(actual_lines) != len(expected_lines):
        return False
    for actual, target in zip(actual_lines, expected_lines, strict=True):
        if actual.strip() == target.strip():
            continue
        try:
            a, b = ([Decimal(token) for token in line.split()] for line in (actual, target))
            if not all(token.is_finite() for token in a + b) or a != b:
                return False
        except (InvalidOperation, ValueError):
            return False
    return True


def score_code_outputs(outputs: Sequence[str], cases: Sequence[Case]) -> bool:
    """Compare stdout already obtained elsewhere, in case order; never execute code."""
    return bool(cases) and not isinstance(outputs, str) and len(outputs) == len(cases) and all(
        score_stdout(stdout, case["output"]) for stdout, case in zip(outputs, cases, strict=True)
    )


def _single_utf8_string(raw: bytes) -> str:
    """Recognize only protocol 4/5, optional frame, one string, MEMOIZE, STOP.

    These bytes are checked as a fixed data envelope, never passed to a VM or unpickler.
    There are no object, callable, import, extension, reference, or persistent-ID operations.
    """
    if raw[:2] not in (b"\x80\x04", b"\x80\x05"):
        raise ValueError("unsupported private case envelope")
    pos = 2
    if raw[pos:pos + 1] == b"\x95":
        offset = pos + 9
        if int.from_bytes(raw[pos + 1:offset], "little") != len(raw) - offset:
            raise ValueError("invalid private case frame")
        pos = offset
    width = {b"\x8c": 1, b"X": 4, b"\x8d": 8}.get(raw[pos:pos + 1])
    if width is None:
        raise ValueError("private case envelope must contain one string")
    start = pos + 1 + width
    stop = start + int.from_bytes(raw[pos + 1:start], "little")
    if stop + 2 != len(raw) or raw[stop:] != b"\x94.":
        raise ValueError("invalid private case envelope length or trailer")
    return raw[start:stop].decode("utf-8")


def _case_rows(field: object, *, private: bool) -> list[Case]:
    if isinstance(field, str):
        if private and not field.lstrip().startswith("["):
            if len(field) > _MAX_SOURCE_ROW_BYTES:
                raise ValueError("encoded private cases too large")
            try:
                compressed = base64.b64decode(field, validate=True)
                decoder = zlib.decompressobj()
                data = decoder.decompress(compressed, _MAX_CASE_JSON_BYTES + 1)
                if len(data) > _MAX_CASE_JSON_BYTES or not decoder.eof or decoder.unused_data:
                    raise ValueError("private case data exceeds limit or is not one complete zlib stream")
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
    cases: list[Case] = []
    for item in field:
        if not isinstance(item, dict) or item.get("testtype") != "stdin":
            raise ValueError("expected stdin cases")
        stdin, stdout = item.get("input"), item.get("output")
        if not isinstance(stdin, str) or not isinstance(stdout, str):
            raise ValueError("expected literal string stdin and stdout")
        cases.append({"input": stdin, "output": stdout})
    return cases


def _input_key(case: Case) -> str:
    return " ".join(case["input"].split())


def _code_cases(public_field: object, private_field: object) -> list[Case]:
    public = {_input_key(case) for case in _case_rows(public_field, private=False)}
    hidden: dict[str, Case] = {}
    for case in _case_rows(private_field, private=True):
        if len(case["input"].encode()) + len(case["output"].encode()) > CODE_MAX_CASE_BYTES:
            continue
        if not case["output"].split() or "\0" in case["input"] or "\0" in case["output"]:
            continue
        key = _input_key(case)
        if not key or key in public:
            continue
        if key in hidden and not score_stdout(case["output"], hidden[key]["output"]):
            raise ValueError("conflicting stdout for duplicate hidden input")
        hidden.setdefault(key, case)
    return [hidden[key] for key in sorted(hidden, key=lambda key: _rank("case", key))[:CODE_MAX_CASES]]


@dataclass(frozen=True)
class _Item:
    id: str
    domain: Domain
    pool: str
    question: str
    stratum: tuple[str, ...]
    label: Label | None
    contest_date: date | None = None


class _Ineligible(ValueError):
    """A known non-panel row, not a corrupt source."""


def _text(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _math_item(row: dict, source: Source, index: int, rejected: Counter) -> _Item:
    train = source.component == "math_train"
    pool = "math_dev" if train else "test"
    uid = (f"hendrycks:{source.path.split('/')[0]}:{index}" if train
           else f"math500:{_text(row, 'unique_id')}")
    level = str(row.get("level")).removeprefix("Level ")
    subject = normalize_question(_text(row, "type" if train else "subject")).replace(" ", "_")
    question = _text(row, "problem")
    label: MathLabel | None = None
    if len(question.encode()) > QUESTION_MAX_UTF8_BYTES:
        rejected[f"math/{pool}/question_too_long"] += 1
    elif level not in {str(value) for value in _MATH_LEVELS}:
        rejected[f"math/{pool}/level"] += 1
    else:
        answer = last_boxed(_text(row, "solution")) if train else _text(row, "answer")
        rational = parse_math_answer(answer) if answer is not None else None
        if rational is None:
            rejected[f"math/{pool}/not_exact_rational"] += 1
        else:
            label = {"answer": str(rational)}
    return _Item(f"math:{uid}", "math", pool, question, (subject, level), label)


def _code_item(row: dict, rejected: Counter) -> _Item | None:
    if _text(row, "platform") != "atcoder":
        rejected["code/non_atcoder"] += 1
        return None
    parsed = datetime.fromisoformat(_text(row, "contest_date"))
    day = (parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else parsed).date()
    split = "test" if day >= CODE_TEST_START else "calibration" if day >= CODE_CAL_START else "train"
    question = _text(row, "question_content")
    label: CodeLabel | None = None
    try:
        if len(question.encode()) > QUESTION_MAX_UTF8_BYTES:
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
        label = {"cases": cases, "case_source": "livecodebench_private"}
    except _Ineligible as exc:
        rejected[f"code/{split}/{exc}"] += 1
    return _Item(f"code:atcoder:{_text(row, 'question_id')}", "code", split, question,
                 (_text(row, "difficulty"),), label, day)


def _source_rows(source: Source, file: BinaryIO, checksums: dict[str, str]) -> Iterator[dict]:
    sha256 = hashlib.sha256()
    size = 0

    def track(data: bytes) -> None:
        nonlocal size
        size += len(data)
        if size > source.size:
            raise ValueError(f"source exceeds pinned size: {source.local_path}")
        sha256.update(data)

    def verify() -> None:
        digest = sha256.hexdigest()
        if size != source.size or digest != source.expected_sha256:
            raise ValueError(f"source size or SHA-256 mismatch: {source.local_path}")
        checksums[source.local_path] = digest

    if source.component == "math_train":
        import pyarrow as pa
        import pyarrow.parquet as pq

        data = file.read(source.size + 1)
        track(data)
        verify()
        for batch in pq.ParquetFile(pa.BufferReader(data)).iter_batches(columns=["problem", "level", "type", "solution"]):
            for row in batch.to_pylist():
                yield row
        return

    while (line := file.readline(_MAX_SOURCE_ROW_BYTES + 1)):
        if len(line) > _MAX_SOURCE_ROW_BYTES:
            raise ValueError(f"source JSONL row exceeds byte limit: {source.local_path}")
        track(line)
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            raise ValueError(f"malformed source JSONL: {source.local_path}") from None
        if not isinstance(row, dict):
            raise ValueError(f"expected object in source JSONL: {source.local_path}")
        yield row
    verify()


def _eligible(items: list[_Item], rejected: Counter) -> dict[tuple[Domain, str], list[_Item]]:
    by_id: dict[str, _Item] = {}
    occurrences: dict[tuple[Domain, str], set[str]] = defaultdict(set)
    for item in items:
        key = (item.domain, normalize_question(item.question))
        occurrences[key].add(item.pool)
        previous = by_id.setdefault(item.id, item)
        if previous != item:
            raise ValueError(f"conflicting rows for source ID: {item.id}")
        if previous is not item:
            rejected[f"{item.domain}/{item.pool}/duplicate_id"] += 1

    selected: dict[tuple[Domain, str], list[_Item]] = defaultdict(list)
    seen: set[tuple[Domain, str, str]] = set()
    for item in sorted(by_id.values(), key=lambda item: item.id):
        if item.label is None:
            continue
        question = normalize_question(item.question)
        pools = occurrences[item.domain, question]
        if len(pools) > 1 and (item.domain == "code" or item.pool != "test"):
            rejected[f"{item.domain}/{item.pool}/cross_split_question"] += 1
            continue
        fingerprint = (item.domain, item.pool, question)
        if fingerprint in seen:
            rejected[f"{item.domain}/{item.pool}/duplicate_question"] += 1
            continue
        seen.add(fingerprint)
        selected[item.domain, item.pool].append(item)
    return selected


def _ordered(items: list[_Item]) -> list[_Item]:
    strata: dict[tuple[str, ...], list[_Item]] = defaultdict(list)
    for item in items:
        strata[item.stratum].append(item)
    groups = [sorted(strata[key], key=lambda item: _rank("row", item.id))
              for key in sorted(strata, key=lambda key: _rank("stratum", "\0".join(key)))]
    return [item for batch in zip_longest(*groups) for item in batch if item is not None]


def _choose(items: list[_Item], rejected: Counter, counts: dict[Split, int]) -> dict[Split, list[_Item]]:
    eligible = _eligible(items, rejected)
    math_dev = _ordered(eligible.get(("math", "math_dev"), []))
    chosen: dict[Split, list[_Item]] = {}
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    for split, count in counts.items():
        math_pool = (math_dev if split == "train" else math_dev[counts["train"]:] if split == "calibration"
                     else _ordered(eligible.get(("math", "test"), [])))
        code_pool = _ordered(eligible.get(("code", split), []))
        if len(math_pool) < count or len(code_pool) < count:
            raise ValueError(f"{split} quota {count} per domain not met (available math={len(math_pool)}, code={len(code_pool)})")
        chosen[split] = math_pool[:count] + code_pool[:count]
        for item in chosen[split]:
            question = normalize_question(item.question)
            if item.id in seen_ids or question in seen_questions:
                raise ValueError("duplicate ID or normalized question in final panel")
            seen_ids.add(item.id)
            seen_questions.add(question)
    return chosen


@dataclass
class Panel:
    questions: dict[Split, list[Question]]
    labels: dict[Split, dict[str, Label]]
    manifest: dict


def build_panel(open_source: Callable[[Source], ContextManager[BinaryIO]]) -> Panel:
    """Build exactly the frozen panel from pinned byte streams, or raise without publishing."""
    items: list[_Item] = []
    checksums: dict[str, str] = {}
    rejected: Counter = Counter()
    for source in SOURCES:
        with open_source(source) as file:
            for index, row in enumerate(_source_rows(source, file, checksums)):
                try:
                    item = _code_item(row, rejected) if source.component == "code" else _math_item(row, source, index, rejected)
                except ValueError as exc:
                    raise ValueError(f"{source.local_path} row {index}: {exc}") from None
                if item is not None:
                    items.append(item)
    selected = _choose(items, rejected, COUNTS)
    manifest = specification()
    for entry in manifest["sources"]:
        entry["sha256"] = checksums[entry["cache_path"]]
    manifest["exclusions"] = dict(rejected)
    manifest["splits"] = {}
    questions: dict[Split, list[Question]] = {}
    labels: dict[Split, dict[str, Label]] = {}
    for split, rows in selected.items():
        questions[split] = [{"id": x.id, "split": split, "domain": x.domain, "question": x.question} for x in rows]
        labels[split] = {x.id: x.label for x in rows if x.label is not None}
        math = [x for x in rows if x.domain == "math"]
        code = [x for x in rows if x.domain == "code"]
        diversity = {
            "math_subject_level": Counter(f"{x.stratum[0]}/{x.stratum[1]}" for x in math),
            "code_difficulty": Counter(x.stratum[0] for x in code),
            "code_contest_month_utc": Counter(x.contest_date.strftime("%Y-%m") for x in code if x.contest_date),
            "code_private_case_count": Counter(str(len(label["cases"])) for label in labels[split].values() if "cases" in label),
        }
        manifest["splits"][split] = {
            "ids": [x.id for x in rows],
            "diversity": diversity,
            "question_lengths": {
                domain: {
                    "max_utf8_bytes": max(len(x.question.encode()) for x in group),
                    "max_chars": max(len(x.question) for x in group),
                }
                for domain, group in (("math", math), ("code", code))
            },
        }
        if split == "calibration":
            manifest["splits"][split]["development_probe_ids"] = {
                "math": [x.id for x in math[:PROBE_COUNT]], "code": [x.id for x in code[:PROBE_COUNT]],
            }
    return Panel(questions, labels, manifest)
