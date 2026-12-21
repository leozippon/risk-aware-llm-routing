#!/usr/bin/env python3
"""Fetch the pinned Stage 2 sources and build the private panel with its held-out split.

    python3 scripts/stage2-panel.py fetch [--endpoint https://hf-mirror.com]
    python3 scripts/stage2-panel.py build --stage1 FILE [--stage1 FILE ...]

Sources go to ~/.local/state/routing/stage2/sources and the panel to
~/.local/state/routing/stage2/panel (manifest.json, dev/, heldout/). Every source is
checked against its pinned size and SHA-256, so a mirror endpoint is safe. Each
--stage1 file is JSONL whose rows carry the id and question of a Stage 1 question;
those questions never enter the held-out split. Building needs pyarrow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage.stage2 import panel  # noqa: E402

STATE = Path.home() / ".local/state/routing/stage2"


def _valid(path: Path, source: panel.Source) -> bool:
    if not path.is_file() or path.stat().st_size != source.size:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == source.sha256


def fetch(endpoint: str) -> None:
    for source in panel.SOURCES:
        path = STATE / "sources" / source.local_path
        if _valid(path, source):
            continue
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with urlopen(source.url(endpoint), timeout=90) as stream, partial.open("wb") as file:
            while chunk := stream.read(1 << 20):
                file.write(chunk)
        if not _valid(partial, source):
            partial.unlink()
            raise ValueError(f"size or SHA-256 mismatch: {source.local_path}")
        partial.replace(path)
        print(f"fetched {source.local_path}")


def build(stage1_files: list[Path]) -> Path:
    raw = {path.name: path.read_bytes() for path in stage1_files}
    if len(raw) != len(stage1_files):
        raise ValueError("Stage 1 files need distinct names")
    stage1_rows = [json.loads(line) for data in raw.values() for line in data.splitlines()]

    def rows():
        for source in panel.SOURCES:
            with (STATE / "sources" / source.local_path).open("rb") as file:
                for index, row in enumerate(panel.read_rows(source, file)):
                    yield source, index, row

    result = panel.build_panel(rows(), stage1_rows)
    return panel.write_panel(STATE / "panel", result, raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch", help="download and verify the pinned sources")
    get.add_argument("--endpoint", default="https://huggingface.co", help="Hugging Face endpoint or mirror")
    make = commands.add_parser("build", help="build manifest.json, dev/ and heldout/ once")
    make.add_argument("--stage1", action="append", required=True, type=Path, help="JSONL rows of Stage 1 questions")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command == "fetch":
            fetch(args.endpoint)
        else:
            manifest = build(args.stage1)
            splits = json.loads(manifest.read_bytes())["splits"]
            print(manifest, {split: len(value["ids"]) for split, value in splits.items()})
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f"stage2-panel: {exc}\n")


if __name__ == "__main__":
    main()
