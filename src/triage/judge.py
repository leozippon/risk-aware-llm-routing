"""Capability-isolated CPython WASI code judge and atomic compressed cell I/O.

Candidate Python programs execute inside a fresh Wasmtime guest with bounded memory,
instruction fuel, wall-clock alarm, and read-only stdlib, without host network,
credentials, or mutable directories.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import errno
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
from types import ModuleType
from typing import Any

DEFAULT_RUNTIME_DIR = Path.home() / ".local/state/routing/stage1/judge"
CPYTHON_VERSION = "3.13.17"
WASMTIME_VERSION = "51.0.0"
MAX_SOURCE_BYTES = 64 * 1024
MAX_STREAM_BYTES = 1024 * 1024
MAX_CASES = 512
MAX_CASE_BYTES = 16 * 1024 * 1024
MEMORY_BYTES = 256 * 1024 * 1024
FUEL = 2_000_000_000
CASE_WALL_SECONDS = 5
STARTUP_WALL_SECONDS = 45

_FENCE = re.compile(r"(?m)^[ \t]*(`{3,}|~{3,})([^\n]*)\n?")
_GUEST_FLAGS = ("-B", "-S", "-s", "-P", "-X", "utf8", "-c")
_PROBE = f"""
import sys
from collections import deque
from math import isqrt
assert sys.version_info[:3] == {tuple(map(int, CPYTHON_VERSION.split('.')))}
print(isqrt(int(input())) + deque([1]).pop())
"""
_PARSE = """
import sys
try:
    source = sys.argv[1]
    if all(not line.strip() or line.lstrip().startswith('#') for line in source.splitlines()):
        sys.exit(2)
    compile(source, '<candidate>', 'exec', dont_inherit=True)
except (SyntaxError, ValueError):
    sys.exit(2)
except (MemoryError, RecursionError, OverflowError):
    sys.exit(3)
"""


@dataclass(frozen=True)
class CodeScore:
    correct: bool
    readable: bool | None
    diagnostic: str
    passed_tests: int
    total: int
    detail: str | None = None

    @property
    def scored(self) -> bool:
        """Exclude infrastructure and invalid benchmark case errors from accuracy denominators."""
        return self.diagnostic not in {"infrastructure_error", "invalid_cases"}


def write_cell(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Atomically write gzipped JSONL rows so preempted jobs never leave partial cells."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    data = "".join(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    temporary.write_bytes(gzip.compress(data.encode("utf-8")))
    temporary.replace(path)


def read_cell(path: Path) -> list[dict]:
    """Read a gzipped JSONL cell, verifying its gzip CRC."""
    return [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines() if line.strip()]


def usable_cpus(cgroup: Path = Path("/sys/fs/cgroup")) -> int:
    """Return process CPU affinity capped by cgroup v2/v1 CPU quota."""
    cpus = len(os.sched_getaffinity(0))
    if (cgroup / "cpu.max").is_file():
        quota, period = (cgroup / "cpu.max").read_text(encoding="utf-8").split()
    elif (cgroup / "cpu/cpu.cfs_quota_us").is_file():
        quota = (cgroup / "cpu/cpu.cfs_quota_us").read_text(encoding="utf-8").strip()
        period = (cgroup / "cpu/cpu.cfs_period_us").read_text(encoding="utf-8").strip()
    else:
        return cpus
    return cpus if quota in ("max", "-1") else max(1, min(cpus, int(quota) // int(period)))


def runtime_checksums(runtime: Path) -> str:
    """Build SHA-256 checksum manifest for all files in the WASI judge directory."""
    checks = []
    for path in sorted(runtime.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink in WASI runtime: {path}")
        if path.is_file() and path != runtime / "SHA256SUMS":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            checks.append(f"{digest}  {path.relative_to(runtime).as_posix()}\n")
    return "".join(checks)


def _extract_source(text: str) -> str | None:
    if not isinstance(text, str) or len(text) > MAX_SOURCE_BYTES:
        return None
    text = text.replace("\r\n", "\n")
    fences = list(_FENCE.finditer(text))
    if fences:
        if len(fences) != 2:
            return None
        opening, closing = fences
        if (
            opening[2].strip().lower() not in {"python", "py"}
            or closing[1][0] != opening[1][0]
            or len(closing[1]) < len(opening[1])
            or closing[2].strip()
        ):
            return None
        text = text[opening.end() : closing.start()]
    if not text.strip() or "\x00" in text:
        return None
    try:
        return text if len(text.encode("utf-8")) <= MAX_SOURCE_BYTES else None
    except UnicodeError:
        return None


def _validate_cases(cases: Sequence[Mapping[str, object]]) -> list[tuple[str, str]]:
    if not 0 < len(cases) <= MAX_CASES:
        raise ValueError(f"expected 1..{MAX_CASES} stdin cases")
    size = 0
    result = []
    for case in cases:
        if not isinstance(case, Mapping) or case.get("testtype", "stdin") != "stdin":
            raise ValueError("only stdin/stdout cases are supported")
        stdin, expected = case.get("input"), case.get("output")
        if not isinstance(stdin, str) or not isinstance(expected, str):
            raise ValueError("case input and output must be strings")
        for stream in (stdin, expected):
            byte_count = len(stream.encode("utf-8"))
            if byte_count > MAX_STREAM_BYTES:
                raise ValueError("case stream exceeds byte limit")
            size += byte_count
        if size > MAX_CASE_BYTES:
            raise ValueError("combined cases exceed byte limit")
        result.append((stdin, expected))
    return result


def same_stdout(actual: bytes | str, expected: str) -> bool:
    """Linewise exact or finite Decimal-token equality comparator."""
    try:
        decoded = actual.decode("utf-8") if isinstance(actual, bytes) else actual
    except UnicodeError:
        return False
    lines = decoded.strip().split("\n")
    target = expected.strip().split("\n")
    if len(lines) != len(target):
        return False
    for got, want in zip(lines, target, strict=True):
        if got.strip() == want.strip():
            continue
        try:
            a, b = ([Decimal(token) for token in line.split()] for line in (got, want))
            if a != b or not all(token.is_finite() for token in a + b):
                return False
        except (InvalidOperation, ValueError):
            return False
    return True


def score_code(text: str, cases: Sequence[Mapping[str, object]], runtime_dir: str | Path) -> CodeScore:
    """Grade one Python stdin/stdout program inside an isolated WASI worker process."""
    total = len(cases)
    try:
        checked = _validate_cases(cases)
    except ValueError as exc:
        return CodeScore(False, None, "invalid_cases", 0, total, str(exc))
    source = _extract_source(text)
    if source is None:
        return CodeScore(False, False, "invalid_source", 0, total)
    if sys.platform != "linux":
        return CodeScore(False, None, "infrastructure_error", 0, total, "Linux WASI worker required")

    try:
        runtime = Path(runtime_dir).expanduser().resolve(strict=True)
        if not runtime.is_dir():
            raise NotADirectoryError(runtime)
        if (runtime / "SHA256SUMS").read_text(encoding="utf-8") != runtime_checksums(runtime):
            raise RuntimeError("runtime files do not match SHA256SUMS")
        with tempfile.TemporaryDirectory(prefix="routing-wasi-") as temp:
            worker = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(runtime),
                    str(Path(temp) / "stdin"),
                ],
                input=json.dumps((source, checked), ensure_ascii=False).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env={},
                close_fds=True,
                timeout=STARTUP_WALL_SECONDS + total * CASE_WALL_SECONDS,
                check=False,
            )
        if worker.returncode == -signal.SIGALRM and not worker.stdout.strip(b"."):
            return CodeScore(False, True, "time_limit", len(worker.stdout), total)
        if worker.returncode != 0:
            raise RuntimeError(f"judge worker exited with status {worker.returncode}")
        return CodeScore(**json.loads(worker.stdout.lstrip(b".")))
    except subprocess.TimeoutExpired:
        return CodeScore(False, None, "infrastructure_error", 0, total, "judge watchdog expired")
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        return CodeScore(False, None, "infrastructure_error", 0, total, str(exc))


class _WasiPython:
    def __init__(self, wasm: ModuleType, runtime: Path) -> None:
        self.wasm = wasm
        config = wasm.Config()
        config.consume_fuel = True
        config.parallel_compilation = False
        self.engine = wasm.Engine(config)
        self.module = wasm.Module.from_file(self.engine, runtime / "python.wasm")
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()
        self.stdlib = runtime / "stdlib"

    def run(self, argv: list[str], stdin: str, input_file: Path, *, candidate: bool = False) -> tuple[str, bytes]:
        input_file.write_bytes(stdin.encode("utf-8"))
        stdout = bytearray()
        output_size = 0
        overflow = False

        def capture(chunk: bytes, buffer: bytearray | None = None) -> int:
            nonlocal output_size, overflow
            output_size += len(chunk)
            if output_size > MAX_STREAM_BYTES:
                overflow = True
                return -errno.ENOSPC
            if buffer is not None:
                buffer.extend(chunk)
            return len(chunk)

        wasm = self.wasm
        with wasm.Store(self.engine) as store:
            store.set_limits(memory_size=MEMORY_BYTES, instances=1, memories=1)
            store.set_fuel(FUEL)
            wasi = wasm.WasiConfig()
            wasi.argv = ["python.wasm", *_GUEST_FLAGS, *argv]
            wasi.env = [("PYTHONHOME", "/stdlib"), ("PYTHONHASHSEED", "0"), ("TZ", "UTC")]
            wasi.preopen_dir(str(self.stdlib), "/stdlib", fs_mutable=False)
            wasi.stdin_file = input_file
            wasi.stdout_custom = lambda data: capture(data, stdout)
            wasi.stderr_custom = capture
            store.set_wasi(wasi)
            run = self.linker.instantiate(store, self.module).exports(store)["_start"]
            status = "ok"
            try:
                if candidate:
                    signal.setitimer(signal.ITIMER_REAL, CASE_WALL_SECONDS)
                run(store)
            except wasm.ExitTrap as exc:
                if not candidate and exc.code in (2, 3):
                    status = "syntax_error" if exc.code == 2 else "parse_limit"
                elif exc.code:
                    status = "runtime_error"
            except wasm.Trap as exc:
                status = "time_limit" if exc.trap_code == wasm.TrapCode.OUT_OF_FUEL else "runtime_error"
            finally:
                if candidate:
                    signal.setitimer(signal.ITIMER_REAL, 0)
        return ("output_limit" if overflow else status), bytes(stdout)


def _score_worker(source: str, cases: list[tuple[str, str]], runtime: Path, stdin_file: Path) -> CodeScore:
    total = len(cases)
    passed = 0
    readable = None
    try:
        binding = runtime / "bindings"
        if not (binding / "wasmtime/__init__.py").is_file():
            raise RuntimeError("pinned Wasmtime bindings are missing; run setup-judge.py")
        sys.path.insert(0, str(binding))
        runner = _WasiPython(importlib.import_module("wasmtime"), runtime)
        status, output = runner.run([_PROBE], "81\n", stdin_file)
        if status != "ok" or output != b"10\n":
            raise RuntimeError("CPython WASI startup probe failed")
        status, _ = runner.run([_PARSE, source], "", stdin_file)
        if status == "syntax_error":
            return CodeScore(False, False, status, 0, total)
        if status in {"time_limit", "parse_limit"}:
            return CodeScore(False, None, status, 0, total)
        if status != "ok":
            raise RuntimeError("CPython WASI syntax checker failed")
        readable = True
        for stdin, expected in cases:
            status, output = runner.run([source], stdin, stdin_file, candidate=True)
            if status != "ok":
                return CodeScore(False, True, status, passed, total)
            if not same_stdout(output, expected):
                return CodeScore(False, True, "wrong_answer", passed, total)
            passed += 1
            sys.stdout.buffer.write(b".")
            sys.stdout.buffer.flush()
        return CodeScore(True, True, "accepted", passed, total)
    except Exception as exc:
        detail = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        return CodeScore(False, readable, "infrastructure_error", passed, total, detail)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        sys.exit("Use triage.judge.score_code; provision runtime with scripts/setup-judge.py.")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        program, test_cases = json.load(sys.stdin.buffer)
    except (OSError, ValueError):
        sys.exit("Invalid judge worker request.")
    result = _score_worker(program, test_cases, Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(asdict(result)), flush=True)
    # Bypass interpreter teardown so background Wasmtime Tokio threads cannot SIGABRT after stdout flush.
    os._exit(0)
