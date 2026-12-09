#!/usr/bin/env python3
"""Describe pinned Stage 1 sources or build the private panel after protocol freeze."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage.stage1 import panel  # noqa: E402


def _encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def _write(path: Path, chunks: Iterable[bytes]) -> dict:
    checksum = hashlib.sha256()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        for chunk in chunks:
            checksum.update(chunk)
            file.write(chunk)
        file.flush()
        os.fsync(file.fileno())
        size = file.tell()
    return {"sha256": checksum.hexdigest(), "bytes": size}


@contextmanager
def _locked_directory():
    path = Path.home() / ".local/state/routing/stage1/panel"
    if path.resolve() != path or path == ROOT or ROOT in path.parents:
        raise ValueError("the fixed Stage 1 state path must not resolve through symlinks or into Git")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError("panel directory must be owned by you with permissions 0700")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another panel build holds the lock") from None
        yield path, fd
    finally:
        os.close(fd)


def _publish(path: Path, fd: int, result: panel.Panel) -> None:
    # Manifest is the commit marker; consumers must not use an incomplete directory.
    with TemporaryDirectory(prefix=".build-", dir=path) as temporary:
        staging = Path(temporary)
        inventory = {}
        for split in panel.SPLITS:
            question_file = f"{split}.questions.jsonl"
            label_file = f"{split}.labels.json"
            inventory[question_file] = _write(staging / question_file, map(_encoded, result.questions[split]))
            inventory[label_file] = _write(staging / label_file, [_encoded(result.labels[split])])
        result.manifest["files"] = inventory
        _write(staging / "manifest.json", [_encoded(result.manifest)])
        for filename in inventory:
            (staging / filename).replace(path / filename)
        os.fsync(fd)
        (staging / "manifest.json").replace(path / "manifest.json")
        os.fsync(fd)


def _build(cached: bool) -> Path:
    with _locked_directory() as (path, fd):
        if any(entry.name.endswith((".questions.jsonl", ".labels.json")) or entry.name == "manifest.json"
               for entry in path.iterdir()):
            raise ValueError("panel artifacts already exist (possibly partial); do not overwrite a frozen panel")

        @contextmanager
        def open_source(source: panel.Source):
            if cached:
                with (path / "sources" / source.local_path).open("rb") as file:
                    yield file
            else:
                with urlopen(source.url, timeout=90) as stream:
                    yield stream

        _publish(path, fd, panel.build_panel(open_source))
        return path / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("sources", help="show pins and recipe without opening dataset rows")
    build = subcommands.add_parser("build", help="materialize the frozen panel and private labels")
    mode = build.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cached", action="store_true", help="read pinned files under panel/sources; no network")
    mode.add_argument("--allow-large-download", action="store_true", help="stream about 2.52 GB from pinned HF URLs")
    args = parser.parse_args()
    if args.command == "sources":
        sys.stdout.buffer.write(_encoded(panel.specification()))
        return
    try:
        manifest = _build(args.cached)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"stage1-panel: {exc}\n")
    print(manifest)


if __name__ == "__main__":
    main()
