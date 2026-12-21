"""Stage 2 panel: pinned public sources, eligibility, and a seeded split into dev and held-out.

Three domains with deterministic grading: math with exact rational answers, multiple
choice with one letter, and Python programs judged on hidden stdin/stdout cases.
Each domain's eligible pool is ordered by a salted SHA-256, round robin over strata.
The held-out split takes the first questions that Stage 1 never used and the dev
split the next ones, so Stage 1 questions can only ever be development data.

The held-out files sit in their own directory. load_questions and load_labels open
them only when called with heldout=True, and every read is checked against the
SHA-256 inventory in manifest.json.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import stat
from typing import BinaryIO

from ..stage1 import panel as stage1
from .answer import DOMAINS

SALT = "routing-stage2-panel-v1"
SPLITS = ("dev", "heldout")
COUNTS = {"math": 150, "mc": 150, "code": 120}  # Per split; code is limited by eligible supply.
QUESTION_MAX_UTF8_BYTES = stage1.QUESTION_MAX_UTF8_BYTES
MATH_LEVELS = ("4", "5")
MC_CATEGORIES = ("physics", "chemistry", "engineering")
MC_LETTERS = "ABCDEFGHIJ"
CODE_DIFFICULTIES = ("easy", "medium")
QUESTION_FIELDS = {"id", "domain", "question"}
_MAX_ROW_BYTES = 128 * 1024 * 1024
_ROOT = Path(__file__).resolve().parents[3]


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


_MATH = "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"
_CODE = "livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
SOURCES = (
    *(Source("math", *_MATH, f"{subject}/test-00000-of-00001.parquet", size, digest) for subject, size, digest in (
        ("algebra", 353114, "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5"),
        ("counting_and_probability", 175032, "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966"),
        ("geometry", 263835, "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a"),
        ("intermediate_algebra", 394797, "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb"),
        ("number_theory", 182003, "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9"),
        ("prealgebra", 267729, "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc"),
        ("precalculus", 242241, "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c"),
    )),
    Source("aime2024", "math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103", "test-00000-of-00001.parquet",
           11183, "2602156eb2a0ab64393dc46617a3bfee3451ae3c985a7ea6ac2b55436e094a38"),
    Source("aime2025", "math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test.jsonl", 15813,
           "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331"),
    Source("mc", "TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet",
           4144185, "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"),
    *(Source("code", *_CODE, f"test{version}.jsonl", size, digest) for version, size, digest in (
        ("", 1252609773, "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f"),
        ("2", 713377060, "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3"),
        ("3", 623360766, "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79"),
        ("4", 1204644685, "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da"),
        ("5", 557699297, "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214"),
        ("6", 134303240, "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"),
    )),
)
LICENSES = {"math": "MIT", "aime2024": "Apache-2.0", "aime2025": "Apache-2.0", "mc": "MIT", "code": "cc (dataset card)"}


def specification() -> dict:
    """Pins and selection rules, without opening any source rows."""
    return {
        "protocol": SALT, "counts_per_split": COUNTS.copy(),
        "sources": [{"component": s.component, "repo": s.repo, "hf_commit": s.revision, "path": s.path, "bytes": s.size,
                     "sha256": s.sha256, "license": LICENSES[s.component]} for s in SOURCES],
        "selection": {
            "order": "per domain, round robin over strata ordered by salted SHA-256; within a stratum by salted SHA-256 of ID",
            "split": "held-out takes the first questions in that order that Stage 1 never used; dev takes the next ones",
            "stage1": "a question is a Stage 1 question if its ID or normalized text matches any supplied Stage 1 row",
            "dedup": "NFKC, casefold, collapse whitespace; one question per normalized text, smallest ID",
            "max_question_utf8_bytes": QUESTION_MAX_UTF8_BYTES,
            "math": {"MATH test": f"levels {', '.join(MATH_LEVELS)}; answer is the last boxed solution value, an exact "
                                  "rational", "AIME": "2024 and 2025, integer answers 0 to 999",
                     "strata": "MATH subject and level; AIME year"},
            "mc": {"MMLU-Pro test": f"categories {', '.join(MC_CATEGORIES)}; 4 to 10 distinct options lettered A to J",
                   "strata": "category and source family"},
            "code": {"LiveCodeBench": f"AtCoder stdin problems of difficulty {', '.join(CODE_DIFFICULTIES)}; Stage 1 "
                                      "eligibility and hidden-case rules", "strata": "difficulty"},
        },
    }


def _rank(kind: str, value: str) -> tuple[str, str]:
    return hashlib.sha256(f"{SALT}\0{kind}\0{value}".encode()).hexdigest(), value


@dataclass(frozen=True)
class Item:
    id: str
    domain: str
    question: str
    stratum: tuple[str, ...]
    label: dict


class _Ineligible(ValueError):
    """A known non-panel row, not a corrupt source."""


def read_rows(source: Source, file: BinaryIO) -> Iterator[dict]:
    """Yield source rows; the byte count and SHA-256 must match the pin before any row is used."""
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
            raise ValueError(f"source row exceeds the byte limit: {source.local_path}")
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


def _text(row: Mapping, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _math_item(source: Source, index: int, row: Mapping) -> Item:
    question = _text(row, "problem")
    if source.component == "math":
        subject = source.path.split("/")[0]
        level = str(row.get("level")).removeprefix("Level ")
        if level not in MATH_LEVELS:
            raise _Ineligible("level")
        uid, stratum = f"math:hendrycks-test:{subject}:{index}", ("math", subject, level)
        boxed = stage1.last_boxed(_text(row, "solution"))
        value = stage1.parse_math_answer(boxed) if boxed is not None else None
        if value is None:
            raise _Ineligible("not_exact_rational")
    else:
        year = source.component.removeprefix("aime")
        uid, stratum = f"math:aime{year}:{row['id']}", ("aime", year)
        raw = stage1.last_boxed(_text(row, "solution")) if year == "2024" else str(row.get("answer"))
        value = stage1.parse_math_answer(raw) if raw is not None else None
        if value is None or value.denominator != 1 or not 0 <= value <= 999:
            raise ValueError("AIME answer is not an integer from 0 to 999")
    return Item(uid, "math", question, stratum, {"answer": str(value)})


def _mc_item(row: Mapping) -> Item:
    category = _text(row, "category")
    if category not in MC_CATEGORIES:
        raise _Ineligible("category")
    options = row.get("options")
    if (not isinstance(options, list) or not 4 <= len(options) <= len(MC_LETTERS)
            or any(not isinstance(x, str) or not x.strip() for x in options)
            or len({" ".join(x.split()) for x in options}) != len(options)):
        raise _Ineligible("options")
    index = row.get("answer_index")
    if type(index) is not int or not 0 <= index < len(options) or row.get("answer") != MC_LETTERS[index]:
        raise ValueError("answer letter does not match answer_index")
    lines = [f"{letter}. {option.strip()}" for letter, option in zip(MC_LETTERS, options)]
    question = _text(row, "question").strip() + "\n\n" + "\n".join(lines)
    family = _text(row, "src").split("-")[0]
    return Item(f"mc:mmlu-pro:{row['question_id']}", "mc", question, (category, family), {"answer": row["answer"]})


def _code_item(row: Mapping) -> Item:
    rejected = Counter()
    found = stage1._code_item(dict(row), rejected)
    if found is None or found.label is None:
        reason, = rejected
        raise _Ineligible(reason.rsplit("/", 1)[-1])
    if found.stratum[0] not in CODE_DIFFICULTIES:
        raise _Ineligible("difficulty")
    return Item(found.id, "code", found.question, found.stratum, {"cases": found.label["cases"]})


def item(source: Source, index: int, row: Mapping) -> Item:
    """One eligible panel item, or _Ineligible for a known exclusion."""
    if source.component == "mc":
        found = _mc_item(row)
    elif source.component == "code":
        found = _code_item(row)
    else:
        found = _math_item(source, index, row)
    if len(found.question.encode()) > QUESTION_MAX_UTF8_BYTES:
        raise _Ineligible("question_too_long")
    return found


def _ordered(items: list[Item]) -> list[Item]:
    strata: dict[tuple[str, ...], list[Item]] = defaultdict(list)
    for x in items:
        strata[x.stratum].append(x)
    groups = [sorted(strata[key], key=lambda x: _rank("row", x.id))
              for key in sorted(strata, key=lambda key: _rank("stratum", "\0".join(key)))]
    return [x for batch in zip_longest(*groups) for x in batch if x is not None]


@dataclass
class Panel:
    questions: dict[str, list[dict]]
    labels: dict[str, dict[str, dict]]
    manifest: dict


def build_panel(rows: Iterable[tuple[Source, int, Mapping]], stage1_rows: Iterable[Mapping],
                counts: Mapping[str, int] = COUNTS) -> Panel:
    """Select both splits from verified source rows, or raise without a partial panel."""
    stage1_ids, stage1_text = set(), set()
    for row in stage1_rows:
        stage1_ids.add(_text(row, "id"))
        stage1_text.add(stage1.normalize_question(_text(row, "question")))
    rejected: Counter = Counter()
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
        key = (found.domain, stage1.normalize_question(found.question))
        if key in seen:
            rejected[f"{found.domain}/duplicate_question"] += 1
            continue
        seen.add(key)
        pools[found.domain].append(found)

    chosen: dict[str, list[Item]] = {split: [] for split in SPLITS}
    used_by_stage1: Counter = Counter()
    for domain in DOMAINS:
        order = _ordered(pools[domain])
        old = {x.id for x in order if x.id in stage1_ids or stage1.normalize_question(x.question) in stage1_text}
        used_by_stage1[domain] = len(old)
        heldout = [x for x in order if x.id not in old][:counts[domain]]
        taken = {x.id for x in heldout}
        dev = [x for x in order if x.id not in taken][:counts[domain]]
        if len(heldout) < counts[domain] or len(dev) < counts[domain]:
            raise ValueError(f"{domain}: {len(order)} eligible questions cannot fill both splits")
        chosen["heldout"] += heldout
        chosen["dev"] += dev

    manifest = specification()
    manifest["exclusions"] = dict(sorted(rejected.items()))
    manifest["stage1"] = {"questions": len(stage1_text), "in_eligible_pool": dict(used_by_stage1),
                          "in_dev": sum(x.id in stage1_ids or stage1.normalize_question(x.question) in stage1_text
                                        for x in chosen["dev"])}
    manifest["splits"] = {split: {"ids": [x.id for x in rows], "strata": dict(Counter("/".join(x.stratum) for x in rows))}
                          for split, rows in chosen.items()}
    questions = {split: [{"id": x.id, "domain": x.domain, "question": x.question} for x in rows]
                 for split, rows in chosen.items()}
    labels = {split: {x.id: x.label for x in rows} for split, rows in chosen.items()}
    return Panel(questions, labels, manifest)


def _encode(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _private_dir(path: Path, *, create: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError("refusing a symlinked private directory")
    path = path.resolve()
    if path == _ROOT or _ROOT in path.parents:
        raise ValueError("keep the Stage 2 panel outside the Git checkout")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError(f"private directory must be owned by you with mode 0700: {path}")
    return path


def write_panel(directory: Path, panel: Panel, stage1_files: Mapping[str, bytes]) -> Path:
    """Write both splits once. The manifest is written last and marks a complete panel."""
    directory = _private_dir(directory, create=True)
    if any(directory.iterdir()):
        raise ValueError("the panel directory is not empty; a built panel is never overwritten")
    inventory = {}
    for split in SPLITS:
        _private_dir(directory / split, create=True)
        for name, data in ((f"{split}/questions.jsonl", b"".join(map(_encode, panel.questions[split]))),
                           (f"{split}/labels.json", _encode(panel.labels[split]))):
            fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            inventory[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = dict(panel.manifest, files=inventory)
    manifest["stage1"] = dict(manifest["stage1"], files={name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                                                          for name, raw in stage1_files.items()})
    fd = os.open(directory / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(_encode(manifest))
        file.flush()
        os.fsync(file.fileno())
    return directory / "manifest.json"


def _split_file(panel_dir: Path, name: str, *, heldout: bool) -> tuple[bytes, str, dict]:
    split = "heldout" if heldout else "dev"
    directory = _private_dir(panel_dir)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.get("protocol") != SALT:
        raise ValueError("the panel manifest is not a Stage 2 panel")
    path = directory / split / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular panel file {split}/{name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if manifest["files"].get(f"{split}/{name}") != {"bytes": len(raw), "sha256": digest}:
        raise ValueError(f"panel file {split}/{name} does not match the manifest inventory")
    return raw, digest, manifest


def load_questions(panel_dir: Path, *, heldout: bool = False) -> tuple[list[dict], str]:
    """Return (questions, SHA-256) of dev, or of held-out only when heldout=True."""
    raw, digest, manifest = _split_file(panel_dir, "questions.jsonl", heldout=heldout)
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = [row.get("id") for row in rows]
    if (any(not isinstance(row, dict) or row.keys() != QUESTION_FIELDS or row["domain"] not in DOMAINS
            or not all(isinstance(row[k], str) and row[k].strip() for k in QUESTION_FIELDS) for row in rows)
            or ids != manifest["splits"]["heldout" if heldout else "dev"]["ids"]):
        raise ValueError("panel questions do not match the schema or the manifest split")
    return rows, digest


def load_labels(panel_dir: Path, *, heldout: bool = False) -> tuple[dict[str, dict], str]:
    raw, digest, manifest = _split_file(panel_dir, "labels.json", heldout=heldout)
    labels = json.loads(raw)
    if not isinstance(labels, dict) or sorted(labels) != sorted(manifest["splits"]["heldout" if heldout else "dev"]["ids"]):
        raise ValueError("panel labels do not match the manifest split")
    return labels, digest
