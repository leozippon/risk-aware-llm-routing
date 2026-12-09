#!/usr/bin/env python3
"""Provision the Linux x86_64 Stage 1 WASI judge and run a trusted CPU smoke.

    python scripts/stage1-judge-setup.py
    python scripts/stage1-judge-setup.py --verify-only
    (cd ~/.local/state/routing/stage1/judge && sha256sum -c SHA256SUMS)

Only the two pinned public artifacts are needed (no Docker, pip, or GPU).
The private runtime directory can be copied to another Linux x86_64 host.
"""

import argparse
import hashlib
import importlib
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
judge = importlib.import_module("triage.stage1.judge")

# The CPython WASI archive digest is from the GitHub release asset's `digest`.
# The Wasmtime wheel digest is from PyPI's 51.0.0 release metadata.
PYTHON_ARCHIVE = f"python-{judge.CPYTHON_VERSION}-wasi_sdk-24.zip"
WASMTIME_WHEEL = f"wasmtime-{judge.WASMTIME_VERSION}-py3-none-manylinux1_x86_64.whl"
SOURCES = {
    PYTHON_ARCHIVE: (
        f"https://github.com/brettcannon/cpython-wasi-build/releases/download/v{judge.CPYTHON_VERSION}/{PYTHON_ARCHIVE}",
        "ceec2512d4bf2d2377a4791603e9879329c9b6aa0e7514a19ef827cdefe3b274",
    ),
    WASMTIME_WHEEL: (
        f"https://files.pythonhosted.org/packages/37/86/b15ec450e98047a9a468f6c883ebe3fba259ea6ddd2503f20aa450c3e957/{WASMTIME_WHEEL}",
        "cb4a48bae3de3c0ca99a67e05debbe4bfe48bea7f25ac71ee42fb3fd681ef93c",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(runtime: Path, sources_dir: Path | None = None) -> None:
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".judge-install-", dir=runtime.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir(mode=0o700)
        sources = stage / "sources"
        sources.mkdir()
        for name, (url, sha256) in SOURCES.items():
            path = sources / name
            if sources_dir is None:
                with urlopen(url, timeout=40) as response, path.open("wb") as out:
                    shutil.copyfileobj(response, out)
            else:
                shutil.copyfile(sources_dir / name, path)
            if digest(path) != sha256:
                raise ValueError(f"upstream SHA-256 mismatch: {name}")

        with ZipFile(sources / WASMTIME_WHEEL) as wheel:
            wheel.extractall(stage / "bindings")  # Exact, hash-verified wheel; no install hooks.
        with ZipFile(sources / PYTHON_ARCHIVE) as archive:
            version = ".".join(judge.CPYTHON_VERSION.split(".")[:2])
            prefix = f"lib/python{version}/"
            guest_lib = stage / "stdlib" / prefix
            guest_lib.mkdir(parents=True)
            (stage / "python.wasm").write_bytes(archive.read("python.wasm"))
            for name in archive.namelist():
                if name.startswith(prefix) and not name.endswith("/"):
                    relative = PurePosixPath(name[len(prefix):])
                    if relative.is_absolute() or ".." in relative.parts:
                        raise ValueError(f"invalid stdlib member: {name}")
                    # Unpacked read-only sources avoid repeated WASI zip-import scans.
                    path = guest_lib / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(name))
            for name in archive.namelist():
                if "/" not in name and (name.startswith("LICENSE") or name == "NOTICE"):
                    (stage / name).write_bytes(archive.read(name))

        manifest = stage / "SHA256SUMS"
        manifest.write_text(judge.runtime_checksums(stage), encoding="utf-8")
        smoke(stage)
        stage.rename(runtime)


def smoke(runtime: Path) -> None:
    cases = [{"input": "17 25\n", "output": "42\n", "testtype": "stdin"}]
    result = judge.score_code("print(sum(map(int, input().split())))", cases, runtime)
    if not result.correct:
        raise RuntimeError(f"judge smoke failed: {result.diagnostic}: {result.detail or 'no detail'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-dir", type=Path, default=judge.DEFAULT_RUNTIME_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="verify checksums and smoke without downloading")
    mode.add_argument("--sources-dir", type=Path, help="install offline from the two pinned archives in this directory")
    args = parser.parse_args()
    runtime = args.runtime_dir.expanduser().absolute()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.exit(1, "Stage 1 judge setup requires Linux x86_64.\n")
    try:
        if args.verify_only or runtime.exists():
            for name, (_, sha256) in SOURCES.items():
                if digest(runtime / "sources" / name) != sha256:
                    raise ValueError(f"upstream SHA-256 mismatch: {name}")
            smoke(runtime)
        else:
            install(runtime, args.sources_dir)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Stage 1 judge setup failed: {exc}\n")
    print(f"Verified: CPython {judge.CPYTHON_VERSION} WASI + Wasmtime {judge.WASMTIME_VERSION}: {runtime}")
    for name, (_, sha256) in SOURCES.items():
        print(f"{sha256}  sources/{name}")


if __name__ == "__main__":
    main()
