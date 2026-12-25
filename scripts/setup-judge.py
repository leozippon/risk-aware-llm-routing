#!/usr/bin/env python3
"""Provision and verify the offline Linux x86_64 CPython WASI + Wasmtime code judge.

Examples:
    python3 scripts/setup-judge.py
    python3 scripts/setup-judge.py --runtime-dir ~/.local/state/routing/stage1/judge --verify-only
    python3 scripts/setup-judge.py --sources-dir /path/to/pinned-archives --runtime-dir /path/to/judge
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import judge  # noqa: E402

CPYTHON_VERSION = getattr(judge, "CPYTHON_VERSION", "3.13.17")
WASMTIME_VERSION = getattr(judge, "WASMTIME_VERSION", "51.0.0")
DEFAULT_RUNTIME_DIR = Path(
    getattr(judge, "DEFAULT_RUNTIME_DIR", Path.home() / ".local/state/routing/stage1/judge")
)

PYTHON_ARCHIVE = f"python-{CPYTHON_VERSION}-wasi_sdk-24.zip"
WASMTIME_WHEEL = f"wasmtime-{WASMTIME_VERSION}-py3-none-manylinux1_x86_64.whl"
SOURCES = {
    PYTHON_ARCHIVE: (
        f"https://github.com/brettcannon/cpython-wasi-build/releases/download/v{CPYTHON_VERSION}/{PYTHON_ARCHIVE}",
        "ceec2512d4bf2d2377a4791603e9879329c9b6aa0e7514a19ef827cdefe3b274",
    ),
    WASMTIME_WHEEL: (
        f"https://files.pythonhosted.org/packages/37/86/b15ec450e98047a9a468f6c883ebe3fba259ea6ddd2503f20aa450c3e957/{WASMTIME_WHEEL}",
        "cb4a48bae3de3c0ca99a67e05debbe4bfe48bea7f25ac71ee42fb3fd681ef93c",
    ),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def run_smoke(runtime: Path) -> None:
    cases = [{"input": "17 25\n", "output": "42\n", "testtype": "stdin"}]
    result = judge.score_code("print(sum(map(int, input().split())))", cases, runtime)
    if not result.correct:
        raise RuntimeError(f"judge smoke failed: {result.diagnostic}: {result.detail or 'no detail'}")


def verify_runtime(runtime: Path) -> None:
    if not runtime.is_dir():
        raise FileNotFoundError(f"runtime directory not found: {runtime}")
    for name, (_, expected_sha) in SOURCES.items():
        archive = runtime / "sources" / name
        if not archive.is_file():
            raise FileNotFoundError(f"missing pinned source archive: {archive}")
        if sha256_file(archive) != expected_sha:
            raise ValueError(f"upstream SHA-256 mismatch for {name}")
    manifest = runtime / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing checksum manifest: {manifest}")
    actual = judge.runtime_checksums(runtime)
    if manifest.read_text(encoding="utf-8") != actual:
        raise ValueError("SHA256SUMS mismatch inside judge runtime (stale __pycache__ or modified files?)")
    run_smoke(runtime)


def install_runtime(runtime: Path, sources_dir: Path | None = None) -> None:
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".judge-install-", dir=runtime.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir(mode=0o700)
        sources = stage / "sources"
        sources.mkdir()
        for name, (url, expected_sha) in SOURCES.items():
            target = sources / name
            if sources_dir is None:
                with urlopen(url, timeout=45) as resp, target.open("wb") as out:
                    shutil.copyfileobj(resp, out)
            else:
                shutil.copyfile(sources_dir / name, target)
            if sha256_file(target) != expected_sha:
                raise ValueError(f"upstream SHA-256 mismatch: {name}")

        with ZipFile(sources / WASMTIME_WHEEL) as wheel:
            wheel.extractall(stage / "bindings")

        with ZipFile(sources / PYTHON_ARCHIVE) as archive:
            py_mm = ".".join(CPYTHON_VERSION.split(".")[:2])
            prefix = f"lib/python{py_mm}/"
            guest_lib = stage / "stdlib" / prefix
            guest_lib.mkdir(parents=True)
            (stage / "python.wasm").write_bytes(archive.read("python.wasm"))
            for member in archive.namelist():
                if member.startswith(prefix) and not member.endswith("/"):
                    rel = PurePosixPath(member[len(prefix) :])
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError(f"unsafe stdlib path: {member}")
                    out_file = guest_lib / rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(archive.read(member))
                elif "/" not in member and (member.startswith("LICENSE") or member == "NOTICE"):
                    (stage / member).write_bytes(archive.read(member))

        (stage / "SHA256SUMS").write_text(judge.runtime_checksums(stage), encoding="utf-8")
        run_smoke(stage)
        stage.rename(runtime)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR, help="target WASI runtime directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify SHA256SUMS and run CPU smoke test only")
    mode.add_argument("--sources-dir", type=Path, help="install offline from pre-downloaded pinned archives")
    args = parser.parse_args(argv)

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.exit(1, "setup-judge: requires Linux x86_64.\n")

    runtime = args.runtime_dir.expanduser().resolve()
    try:
        if args.verify_only or runtime.exists():
            verify_runtime(runtime)
        else:
            install_runtime(runtime, args.sources_dir.expanduser().resolve() if args.sources_dir else None)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"setup-judge: failed: {exc}\n")

    print(f"Verified CPython {CPYTHON_VERSION} WASI + Wasmtime {WASMTIME_VERSION} at {runtime}")
    for name, (_, sha) in SOURCES.items():
        print(f"  {sha}  sources/{name}")


if __name__ == "__main__":
    main()
