"""Grade one Python stdin/stdout answer with a provisioned CPython WASI runtime.

Only trusted judge code runs in the host worker (`python -I -S -B judge.py`). The
WASI guest gets fresh memory, stdin, bounded stdout/stderr and a read-only
stdlib; there are no inherited environment variables, directories or sockets.
The runtime directory must be provisioned by a trusted operator, not supplied
by a candidate. See scripts/stage1-judge-setup.py for the pinned artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import errno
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
    readable: bool | None  # None means syntax could not be checked in the sandbox.
    diagnostic: str
    passed_tests: int
    total: int
    detail: str | None = None

    @property
    def scored(self) -> bool:
        """Exclude infrastructure and unusable benchmark data from accuracy."""
        return self.diagnostic not in {"infrastructure_error", "invalid_cases"}


def _extract(text: str) -> str | None:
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


def _cases(cases: Sequence[Mapping[str, object]]) -> list[tuple[str, str]]:
    if not 0 < len(cases) <= MAX_CASES:
        raise ValueError(f"expected 1–{MAX_CASES} stdin cases")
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
                raise ValueError("case stream exceeds the byte limit")
            size += byte_count
        if size > MAX_CASE_BYTES:
            raise ValueError("combined cases exceed the byte limit")
        result.append((stdin, expected))
    return result


def _same_output(actual: bytes, expected: str) -> bool:
    try:
        lines = actual.decode("utf-8").strip().split("\n")
    except UnicodeError:
        return False
    target = expected.strip().split("\n")
    if len(lines) != len(target):
        return False
    for got, want in zip(lines, target):
        if got.strip() == want.strip():
            continue
        # LiveCodeBench stdin grading also accepts equal numeric tokens on a line.
        try:
            a, b = ([Decimal(token) for token in line.split()] for line in (got, want))
            if a != b or not all(token.is_finite() for token in a):
                return False
        except (InvalidOperation, ValueError):
            return False
    return True


def runtime_checksums(runtime: Path) -> str:
    """Build the installed-file checksum manifest, excluding the manifest itself."""
    checks = []
    for path in sorted(runtime.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink in runtime: {path}")
        if path.is_file() and path != runtime / "SHA256SUMS":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            checks.append(f"{digest}  {path.relative_to(runtime).as_posix()}\n")
    return "".join(checks)


def score_code(text: str, cases: Sequence[Mapping[str, object]], runtime_dir: str | Path) -> CodeScore:
    """Grade LCB case mappings {'input': str, 'output': str, 'testtype': 'stdin'}.

    One labelled Python fence (optionally surrounded by prose) or a raw Python
    program is accepted. Only the supplied benchmark cases are used, in order;
    grading stops at the first failure. Infrastructure/data errors are not
    measurements: check `scored` before using `correct` in any denominator.
    """
    total = len(cases)
    try:
        checked = _cases(cases)
    except ValueError as exc:
        return CodeScore(False, None, "invalid_cases", 0, total, str(exc))
    source = _extract(text)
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
        # This subprocess runs only this trusted file; all candidate execution
        # (including syntax checking) is through Wasmtime inside it.
        # The parent owns the stdin staging directory so a wall-time kill
        # cannot leave a private test input behind in the worker's temp files.
        with tempfile.TemporaryDirectory(prefix="routing-wasi-") as temp:
            worker = subprocess.run(
                [
                    sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
                    "--worker", str(runtime), str(Path(temp) / "stdin"),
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
            # The worker arms SIGALRM only around the candidate's WASM execution.
            # Each dot is a comparison already completed in the trusted host.
            return CodeScore(False, True, "time_limit", len(worker.stdout), total)
        if worker.returncode != 0:
            raise RuntimeError(f"judge worker exited with status {worker.returncode}")
        return CodeScore(**json.loads(worker.stdout.lstrip(b".")))
    except subprocess.TimeoutExpired:
        return CodeScore(False, None, "infrastructure_error", 0, total, "judge watchdog expired")
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        return CodeScore(False, None, "infrastructure_error", 0, total, str(exc))


class _WasiPython:
    def __init__(self, wasm: ModuleType, runtime: Path):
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
            raise RuntimeError("pinned Wasmtime bindings are missing; run stage1-judge-setup.py")
        sys.path.insert(0, str(binding))  # Only the isolated host worker imports this native dependency.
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
            if not _same_output(output, expected):
                return CodeScore(False, True, "wrong_answer", passed, total)
            passed += 1
            sys.stdout.buffer.write(b".")
            sys.stdout.buffer.flush()
        return CodeScore(True, True, "accepted", passed, total)
    except Exception as exc:
        # Wasmtime initialization/linking and host I/O errors invalidate the
        # measurement. Do not forward native exception messages or guest output.
        detail = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        return CodeScore(False, readable, "infrastructure_error", passed, total, detail)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        sys.exit("Use triage.stage1.judge.score_code; install with scripts/stage1-judge-setup.py.")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        program, test_cases = json.load(sys.stdin.buffer)
    except (OSError, ValueError):
        sys.exit("Invalid judge worker request.")
    result = _score_worker(program, test_cases, Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(asdict(result)), flush=True)
    # Skip interpreter teardown: a Wasmtime tokio thread can panic during it and abort
    # the worker (SIGABRT) after the result is already written.
    os._exit(0)
