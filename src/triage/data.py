"""Pinned GSM8K main source, deterministic partitions and numerical scoring."""

import hashlib
import json
import re
import shutil
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
SOURCE_SHA256 = {
    "train": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    "test": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
}
SPLIT_RULE = "nfkc-casefold-whitespace/sha256/test-wins/train-low/calibration-high/v1"
DEFAULT_COUNTS = {"train": 96, "calibration": 96, "test": 96}
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"


@dataclass(frozen=True)
class Row:
    id: str
    split: str
    question: str
    gold: str


def correct(answer: str, gold: str) -> bool:
    """Compare two isolated decimal numbers, without tolerances or prose fallback."""
    a, g = answer.strip(), gold.strip()
    if not (re.fullmatch(NUMBER, a) and re.fullmatch(NUMBER, g)):
        return False
    return Decimal(a.replace(",", "")) == Decimal(g.replace(",", ""))


def question_id(question: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    if not normalized:
        raise ValueError("empty GSM8K question")
    return hashlib.sha256(normalized.encode()).hexdigest()


def _unique(rows: Iterable[Mapping[str, str]], excluded: set[str]) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for row in rows:
        question = row["question"]
        key = question_id(question)
        if key in excluded:
            continue
        _, marker, final = row["answer"].rpartition("####")
        if not marker or not re.fullmatch(NUMBER, final.strip()):
            raise ValueError("GSM8K answer does not contain a numerical #### final")
        pair = question, final.strip().replace(",", "")
        previous = found.get(key)
        if previous is not None and not correct(previous[1], pair[1]):
            raise ValueError("duplicate GSM8K question has conflicting numerical finals")
        found[key] = min(previous, pair) if previous is not None else pair
    return found


def select_rows(
    official_train: Iterable[Mapping[str, str]],
    official_test: Iterable[Mapping[str, str]],
    *,
    train: int = DEFAULT_COUNTS["train"],
    calibration: int = DEFAULT_COUNTS["calibration"],
    test: int = DEFAULT_COUNTS["test"],
) -> list[Row]:
    """Keep all official test IDs out of development, even unselected ones."""
    if any(type(n) is not int or n < 0 for n in (train, calibration, test)):
        raise ValueError("split sizes must be non-negative integers")
    test_pool = _unique(official_test, set())
    train_pool = _unique(official_train, set(test_pool))
    if train + calibration > len(train_pool) or test > len(test_pool):
        raise ValueError("requested sizes exceed the deduplicated official split capacity")
    train_ids = sorted(train_pool)
    parts = (
        ("train", train_pool, train_ids[:train]),
        ("calibration", train_pool, train_ids[len(train_ids) - calibration :]),
        ("test", test_pool, sorted(test_pool)[:test]),
    )
    return [Row(key, split, *pool[key]) for split, pool, ids in parts for key in ids]


def source_manifest() -> dict:
    return {
        "dataset": DATASET,
        "config": "main",
        "revision": REVISION,
        "files": {str(_relative(split)): {"sha256": digest} for split, digest in SOURCE_SHA256.items()},
    }


def _relative(split: str) -> Path:
    return Path("main") / f"{split}-00000-of-00001.parquet"


def _verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"GSM8K SHA-256 mismatch: {path.name}")


def stage_source(destination: Path, from_dir: Path | None = None) -> None:
    """Copy a local HF snapshot or download the pinned bytes; never display rows."""
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    for split, digest in SOURCE_SHA256.items():
        relative = _relative(split)
        target = destination / relative
        if target.exists():
            _verify(target, digest)
            continue
        target.parent.mkdir(mode=0o700, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as outfile:
                temporary = Path(outfile.name)
                if from_dir is None:
                    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{relative.as_posix()}"
                    with urlopen(url, timeout=60) as infile:
                        shutil.copyfileobj(infile, outfile)
                else:
                    with (from_dir / relative).open("rb") as infile:
                        shutil.copyfileobj(infile, outfile)
            _verify(temporary, digest)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    (destination / "source.json").write_text(json.dumps(source_manifest(), indent=2) + "\n")


def load_rows(source: Path, *, train: int, calibration: int, test: int) -> list[Row]:
    """Read either the staged source or matching files in the original HF snapshot."""
    from pyarrow.parquet import ParquetFile

    def read_split(split: str) -> Iterable[Mapping[str, str]]:
        path = source / _relative(split)
        _verify(path, SOURCE_SHA256[split])
        for batch in ParquetFile(path).iter_batches(columns=["question", "answer"]):
            yield from batch.to_pylist()

    return select_rows(read_split("train"), read_split("test"), train=train, calibration=calibration, test=test)
