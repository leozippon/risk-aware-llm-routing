#!/usr/bin/env python3
"""Fetch pinned benchmark sources, build dev/heldout 3-domain splits, and verify integrity.

Examples:
    python3 scripts/build-benchmark.py fetch [--endpoint https://hf-mirror.com]
    python3 scripts/build-benchmark.py build [--exclude-jsonl FILE ...]
    python3 scripts/build-benchmark.py verify --panel-dir ~/.local/state/routing/stage2/panel
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import benchmark  # noqa: E402

DEFAULT_STATE_DIR = Path.home() / ".local/state/routing/stage2"


def _valid_source(path: Path, source) -> bool:
    if not path.is_file() or path.stat().st_size != source.size:
        return False
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() == source.sha256


def cmd_fetch(sources_dir: Path, endpoint: str) -> None:
    sources = getattr(benchmark, "SOURCES", None)
    if not sources:
        raise RuntimeError("triage.benchmark does not expose pinned SOURCES metadata")
    for source in sources:
        path = sources_dir / source.local_path
        if _valid_source(path, source):
            print(f"ok (cached) {source.local_path}")
            continue
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with urlopen(source.url(endpoint), timeout=90) as stream, part.open("wb") as out:
            while chunk := stream.read(1 << 20):
                out.write(chunk)
        if not _valid_source(part, source):
            part.unlink(missing_ok=True)
            raise ValueError(f"size or SHA-256 mismatch: {source.local_path}")
        part.replace(path)
        print(f"fetched {source.local_path}")


def cmd_build(sources_dir: Path, panel_dir: Path, exclude_files: list[Path]) -> Path:
    sources = getattr(benchmark, "SOURCES", None)
    read_rows = getattr(benchmark, "read_rows", None)
    if not sources or read_rows is None:
        raise RuntimeError("triage.benchmark must expose SOURCES and read_rows to build from raw sources")

    raw_exclusions = {p.name: p.read_bytes() for p in exclude_files}
    if len(raw_exclusions) != len(exclude_files):
        raise ValueError("--exclude-jsonl files must have distinct basenames")
    excluded_rows = [json.loads(line) for blob in raw_exclusions.values() for line in blob.splitlines() if line.strip()]

    def iter_rows():
        for source in sources:
            src_path = sources_dir / source.local_path
            if not _valid_source(src_path, source):
                raise FileNotFoundError(f"missing or corrupted source file: {src_path} (run fetch first)")
            with src_path.open("rb") as fh:
                for index, row in enumerate(read_rows(source, fh)):
                    yield source, index, row

    panel = benchmark.build_panel(iter_rows(), excluded_rows)
    return benchmark.write_panel(panel_dir, panel, raw_exclusions)


def _unpack_loaded(result):
    """Handle (data, sha256) tuple or plain object from load_questions/load_labels."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], str):
        return result[0], result[1]
    return result, None


def cmd_verify(panel_dir: Path) -> None:
    manifest_path = panel_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing panel manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_ids: dict[str, set[str]] = {}
    summary: dict[str, dict] = {}
    for split in benchmark.SPLITS:
        heldout = split == "heldout"
        questions, q_sha = _unpack_loaded(benchmark.load_questions(panel_dir, heldout=heldout))
        labels, l_sha = _unpack_loaded(benchmark.load_labels(panel_dir, heldout=heldout))
        ids = [q["id"] if isinstance(q, dict) else q.id for q in questions]
        domains = Counter(q["domain"] if isinstance(q, dict) else q.domain for q in questions)
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate question IDs in {split} split")
        if set(ids) != set(labels.keys()):
            raise ValueError(f"question/label ID mismatch in {split} split")
        unknown_domains = set(domains.keys()) - set(benchmark.DOMAINS)
        if unknown_domains:
            raise ValueError(f"unexpected domains in {split}: {sorted(unknown_domains)}")
        split_ids[split] = set(ids)
        summary[split] = {
            "total": len(ids),
            "by_domain": {d: domains.get(d, 0) for d in benchmark.DOMAINS},
            "questions_sha256": q_sha,
            "labels_sha256": l_sha,
        }
    overlap = split_ids.get("dev", set()) & split_ids.get("heldout", set())
    if overlap:
        raise ValueError(f"dev/heldout contamination detected: {len(overlap)} shared IDs")

    out = {
        "panel_dir": str(panel_dir.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_keys": sorted(manifest.keys()),
        "splits": summary,
        "disjoint": True,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR, help="base directory holding sources/ and panel/")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download and SHA-256 verify pinned benchmark sources")
    p_fetch.add_argument("--endpoint", default="https://huggingface.co", help="Hugging Face base URL or mirror")

    p_build = sub.add_parser("build", help="build dev and heldout benchmark splits once")
    p_build.add_argument("--panel-dir", type=Path, default=None, help="override output panel directory")
    p_build.add_argument(
        "--exclude-jsonl",
        action="append",
        default=[],
        type=Path,
        help="prior question JSONL files excluded from heldout split (repeatable)",
    )

    p_verify = sub.add_parser("verify", help="verify existing dev and heldout splits and disjointness")
    p_verify.add_argument("--panel-dir", type=Path, default=None, help="panel directory to verify")

    args = parser.parse_args(argv)
    os.umask(0o077)
    state_dir = args.state_dir.expanduser().resolve()
    try:
        if args.command == "fetch":
            cmd_fetch(state_dir / "sources", args.endpoint)
        elif args.command == "build":
            panel_dir = (args.panel_dir or (state_dir / "panel")).expanduser().resolve()
            manifest = cmd_build(state_dir / "sources", panel_dir, [p.expanduser().resolve() for p in args.exclude_jsonl])
            cmd_verify(manifest.parent)
        else:
            panel_dir = (args.panel_dir or (state_dir / "panel")).expanduser().resolve()
            cmd_verify(panel_dir)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"build-benchmark: {exc}\n")


if __name__ == "__main__":
    main()
