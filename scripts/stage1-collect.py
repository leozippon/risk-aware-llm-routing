#!/usr/bin/env python3
"""Collect private Stage 1 responses, without opening labels or scoring output."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
from tempfile import NamedTemporaryFile, mkdtemp
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage.stage1 import inference  # noqa: E402

PHASE_SPLITS = {"pilot": ("calibration",), "dev": ("train", "calibration"), "test": ("test",)}
PILOT_PER_DOMAIN = 8
PANEL_FIELDS = {"id", "domain", "question", "split"}


def _encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _decode(data):
    try:
        return json.loads(data)
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("invalid private UTF-8 JSON") from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_lines(path: Path, rows):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            for row in rows:
                file.write(_encode(row) + "\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _outside_checkout(path: Path) -> Path:
    path = path.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("put private Stage 1 inputs and artifacts outside the Git checkout")
    return path


def _private_dir(path: Path, *, create=False) -> Path:
    path = _outside_checkout(path)
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError("Stage 1 private directory must be owned by you and mode 0700")
    return path


@contextmanager
def _locked(run: Path):
    with (run / ".stage1-collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another Stage 1 collection command is using this run directory") from None
        yield


def _read_phase(questions: Path, phase: str) -> tuple[list[dict], dict]:
    rows, hashes = [], {}
    ids, normalized = set(), set()
    for split in PHASE_SPLITS[phase]:
        path = questions / f"{split}.questions.jsonl"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular question file: {path.name}")
        raw = path.read_bytes()
        hashes[split] = _sha(raw)
        counts = dict.fromkeys(inference.FINAL_TOKENS, 0)
        for line in raw.splitlines():
            row = _decode(line)
            if (not isinstance(row, dict) or row.keys() != PANEL_FIELDS
                    or any(not isinstance(value, str) or not value.strip() for value in row.values())
                    or row["split"] != split or row["domain"] not in counts):
                raise ValueError(f"invalid schema in {path.name}; expected only id, domain, question, split")
            norm = " ".join(unicodedata.normalize("NFKC", row["question"]).casefold().split())
            if row["id"] in ids or norm in normalized:
                raise ValueError("duplicate question ID or normalized question in this phase")
            ids.add(row["id"])
            normalized.add(norm)
            domain = row["domain"]
            counts[domain] += 1
            if phase != "pilot" or counts[domain] <= PILOT_PER_DOMAIN:
                rows.append(row)
        if min(counts.values()) < (PILOT_PER_DOMAIN if phase == "pilot" else 1):
            raise ValueError(f"not enough questions per domain in {path.name}")
    return rows, hashes


def _settings(args) -> dict:
    raw = args.physics_report.read_bytes()
    report = _decode(raw)
    models = {tier: inference.model_manifest(getattr(args, f"{tier}_weights")) for tier in inference.TIERS}
    engines = {tier: inference.physics_tier(report, model, tier) for tier, model in models.items()}
    return {
        "protocol": inference.protocol_manifest(), "models": models, "physics_sha256": _sha(raw),
        "engines": engines, "max_prompt_tokens": report["max_prompt_tokens"], "pilot_per_domain": PILOT_PER_DOMAIN,
    }


def _check_frozen(run: Path, phase: str, settings: dict) -> str | None:
    path = run / "frozen.json"
    if phase != "test":
        if path.exists():
            raise ValueError("development collection is closed after freeze")
        return None
    header = run / "policy.header.json"
    if not path.is_file() or not header.is_file():
        raise ValueError("test collection requires freeze with a policy header before reading held-out questions")
    raw = path.read_bytes()
    marker = _decode(raw)
    if (not isinstance(marker, dict) or marker.get("schema") != 1 or marker.get("settings") != settings
            or marker.get("policy_header_sha256") != _sha(header.read_bytes())
            or not isinstance(marker.get("dev_responses_sha256"), str)):
        raise ValueError("frozen marker, policy header, or collection settings mismatch")
    return _sha(raw)


def _bind(db, key: str, value):
    text = _encode(value)
    db.execute("INSERT OR IGNORE INTO bindings VALUES (?, ?)", (key, text))
    if db.execute("SELECT value FROM bindings WHERE key = ?", (key,)).fetchone() != (text,):
        raise ValueError(f"checkpoint binding changed ({key}); use the original inputs or a separate run directory")


@contextmanager
def _session(args, run: Path):
    settings = _settings(args)
    frozen_sha = _check_frozen(run, args.phase, settings)
    rows, hashes = _read_phase(_private_dir(args.questions_dir), args.phase)
    name = "heldout" if args.phase == "test" else "development"
    with closing(sqlite3.connect(run / f"{name}.sqlite3")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS bindings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT NOT NULL, tier TEXT NOT NULL, depth INTEGER NOT NULL, result TEXT NOT NULL, PRIMARY KEY (id, tier, depth))")
            _bind(db, "settings", settings)
            if frozen_sha is not None:
                _bind(db, "freeze_sha256", frozen_sha)
            for split, digest in hashes.items():
                _bind(db, f"questions.{split}.sha256", digest)
        yield rows, hashes, settings, db


def _conditions(tier):
    return (0,) if tier == "gate" else inference.DEPTHS


def _pending(db, rows, tier):
    seen = set(db.execute("SELECT id, depth FROM responses WHERE tier = ?", (tier,)))
    return [(row, depth) for row in rows for depth in _conditions(tier) if (row["id"], depth) not in seen]


def _preflight(tier, prompt, rows, max_model_len):
    # All positive depths have identical prompts; the largest tests the context reserve.
    depths = (0,) if tier == "gate" else (0, inference.DEPTHS[-1])
    for index, row in enumerate(rows, start=1):
        for depth in depths:
            try:
                inference._request(prompt, row["question"], row["domain"], tier, depth, max_model_len=max_model_len)
            except (ValueError, inference.ProtocolError) as exc:
                raise ValueError(f"{tier} {row['split']} {row['domain']} row {index}, depth {depth}: {exc}") from None


def _check_http_version(reported, measured):
    # The image's package metadata includes +cu129, whereas /version can return
    # the public release alone. _serve separately checks the exact package build.
    if measured is not None and reported not in (measured, measured.partition('+')[0]):
        raise inference.ProtocolError(f"HTTP vLLM {reported!r} does not match the measured build {measured!r}")


def _collect(args, db, rows, settings):
    pending = _pending(db, rows, args.tier)
    if not pending:
        return
    weights = getattr(args, f"{args.tier}_weights").resolve()
    engine = settings["engines"][args.tier]
    prompt = inference.QwenPrompt.load(weights)
    _preflight(args.tier, prompt, rows, engine["max_model_len"])
    client = inference.Generator(args.base_url, weights, args.tier, prompt, max_model_len=engine["max_model_len"])
    version_string = client.check_server()
    _check_http_version(version_string, engine["vllm_version"])
    with db:
        _bind(db, f"{args.tier}.vllm", version_string)
    probe = client.probe()
    with db:
        _bind(db, f"{args.tier}.probe.{args.phase}", probe)

    def generate(row, depth, batch_size):
        result = client.generate(row["question"], depth, domain=row["domain"])
        return row["id"], args.tier, depth, _encode({
            **result, "capture_phase": args.phase, "timing_mode": "batch" if args.workers > 1 else "isolated",
            "submitted_batch_size": batch_size,
        })

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for start in range(0, len(pending), args.workers):
            batch = pending[start:start + args.workers]
            futures = [executor.submit(generate, row, depth, len(batch)) for row, depth in batch]
            first_error = None
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception as err:
                    first_error = first_error or err
                    continue  # Keep successful siblings even if this condition failed.
                with db:
                    db.execute("INSERT INTO responses VALUES (?, ?, ?, ?)", result)
            if first_error is not None:
                raise first_error


def _merge(phase, db, rows, hashes, settings, run):
    results = {(key, tier, depth): _decode(data) for key, tier, depth, data in db.execute("SELECT * FROM responses")}

    def paired():
        for row in rows:
            key = row["id"]
            try:
                gate = results[key, "gate", 0]
                specialist = {str(depth): results[key, "specialist", depth] for depth in inference.DEPTHS}
            except KeyError:
                raise ValueError("incomplete capture; resume both tiers before merge") from None
            yield {**row, "gate": gate, "specialist": specialist}

    output = run / f"{phase}.responses.jsonl"
    _atomic_lines(output, paired())
    bindings = {key: _decode(data) for key, data in db.execute("SELECT key, value FROM bindings")}
    _atomic_lines(run / f"{phase}.manifest.json", [{
        "phase": phase, "settings": settings, "question_sha256": hashes, "response_sha256": _sha(output.read_bytes()),
        "rows": len(rows), "scored": False, "bindings": bindings,
    }])


def _freeze(run: Path, policy: Path):
    header = _decode(policy.read_bytes())
    if not isinstance(header, dict) or not header:
        raise ValueError("policy header must be a nonempty JSON object")
    dev = _decode((run / "dev.manifest.json").read_bytes())
    digest = _sha((run / "dev.responses.jsonl").read_bytes())
    if dev.get("phase") != "dev" or digest != dev.get("response_sha256") or dev["settings"]["protocol"] != inference.protocol_manifest():
        raise ValueError("freeze requires a complete, matching development export")
    canonical_header = (_encode(header) + "\n").encode()
    marker = {"schema": 1, "settings": dev["settings"], "dev_responses_sha256": digest,
              "policy_header_sha256": _sha(canonical_header)}
    path = run / "frozen.json"
    header_path = run / "policy.header.json"
    if path.exists():
        if _decode(path.read_bytes()) != marker or header_path.read_bytes() != canonical_header:
            raise ValueError("cannot replace an existing freeze")
    else:
        _atomic_lines(header_path, [header])
        _atomic_lines(path, [marker])  # Marker written last; incomplete freezes cannot unlock test.


def _engine(args, model):
    if args.physics_report is not None:
        return inference.physics_tier(_decode(args.physics_report.read_bytes()), model, args.tier)
    # An explicit unmeasured context is only for standalone synthetic probes.
    return {"max_model_len": args.max_model_len, "vllm_version": None,
            "engine_args": inference.engine_args(model["family"], args.max_model_len)}


def _serve(args):
    installed = version("vllm")
    if installed.partition("+")[0] != inference.VLLM_VERSION:
        raise ValueError(f"install vLLM {inference.VLLM_VERSION}")
    weights = args.weights.resolve()
    engine = _engine(args, inference.model_manifest(weights))
    if engine["vllm_version"] not in (None, installed):
        raise ValueError("installed vLLM build differs from the measured physical report")
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights),
        "--served-model-name", inference.served_name(args.tier), "--host", "127.0.0.1", "--port", str(args.port),
        *engine["engine_args"], "--safetensors-load-strategy", "prefetch", "--enable-prompt-tokens-details",
        "--logprobs-mode", "raw_logprobs", "--logits-processors", inference.PROCESSOR,
        "--reasoning-parser", "qwen3", "--reasoning-config", _encode(inference.REASONING_CONFIG),
    ]
    env = {**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    local = env.get("STAGE1_LOCAL_SCRATCH")
    if local is None:
        local = mkdtemp(prefix="routing-stage1-", dir="/tmp")  # Direct live serve: container lifetime.
    scratch = _private_dir(Path(local))
    if scratch.parent != Path("/tmp").resolve():
        raise ValueError("STAGE1_LOCAL_SCRATCH must be a private directory directly under container /tmp")
    for key, name in {
        "XDG_CACHE_HOME": "xdg", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HUGGINGFACE_HUB_CACHE": "hf/hub",
        "TRANSFORMERS_CACHE": "hf/hub", "VLLM_CACHE_ROOT": "vllm", "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "inductor", "TORCH_HOME": "torch", "CUDA_CACHE_PATH": "cuda",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer", "TMPDIR": "tmp",
    }.items():
        os.environ[key] = env[key] = str(scratch / name)
        (scratch / name).mkdir(parents=True, exist_ok=True)
    os.chdir(scratch)
    # Avoid a second transformers initialization ahead of the server. The client
    # validates the native template before its first probe or benchmark request.
    os.execvpe(command[0], command, env)


def _positive(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="bind a fixed policy header to the completed dev capture before test")
    default_run = os.environ.get("ROUTING_RUN_DIR")
    freeze.add_argument("--run-dir", default=default_run, required=not default_run, type=Path)
    freeze.add_argument("--policy-header", required=True, type=Path)
    serve = sub.add_parser("serve", help="serve one local model on loopback in an existing allocation")
    probe = sub.add_parser("probe", help="check native boundaries using only a synthetic question")
    for cmd in (serve, probe):
        cmd.add_argument("tier", choices=inference.TIERS)
        cmd.add_argument("--weights", required=True, type=Path)
        engine = cmd.add_mutually_exclusive_group(required=True)
        engine.add_argument("--physics-report", type=Path, help="use measured engine settings")
        engine.add_argument("--max-model-len", type=_positive, help="explicit context for standalone synthetic probe only")
    serve.add_argument("--port", type=int, default=8000)
    probe.add_argument("--base-url", default="http://127.0.0.1:8000")
    modes = {
        "prepare": "validate selected-phase inputs and bind restartable checkpoints",
        "pending": "print the number of missing conditions for one tier",
        "capture": "verify synthetic boundaries, then resume one tier",
        "merge": "join raw responses; does not open labels or execute code",
    }
    for command, help_text in modes.items():
        cmd = sub.add_parser(command, help=help_text)
        cmd.add_argument("phase", choices=PHASE_SPLITS)
        cmd.add_argument("--run-dir", default=default_run, required=not default_run, type=Path)
        cmd.add_argument("--questions-dir", required=True, type=Path)
        cmd.add_argument("--physics-report", required=True, type=Path)
        for tier in inference.TIERS:
            cmd.add_argument(f"--{tier}-weights", required=True, type=Path)
        if command in ("pending", "capture"):
            cmd.add_argument("tier", choices=inference.TIERS)
        if command == "capture":
            cmd.add_argument("--base-url", default="http://127.0.0.1:8000")
            cmd.add_argument("--workers", type=int, choices=range(1, inference.MAX_NUM_SEQS + 1), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command == "serve":
            _serve(args)
            return
        if args.command == "probe":
            engine = _engine(args, inference.model_manifest(args.weights))
            client = inference.Generator(args.base_url, args.weights, args.tier, inference.QwenPrompt.load(args.weights),
                                         max_model_len=engine["max_model_len"])
            observed = client.check_server()
            _check_http_version(observed, engine["vllm_version"])
            print(_encode({"vllm": observed, "tier": args.tier, "probe": client.probe()}))
            return
        run = _private_dir(args.run_dir, create=args.command == "prepare")
        with _locked(run):
            if args.command == "freeze":
                _freeze(run, args.policy_header)
            else:
                with _session(args, run) as (rows, hashes, settings, db):
                    if args.command == "pending":
                        print(len(_pending(db, rows, args.tier)))
                        return
                    if args.command == "capture":
                        _collect(args, db, rows, settings)
                    elif args.command == "merge":
                        _merge(args.phase, db, rows, hashes, settings, run)
    except (ImportError, KeyError, OSError, TypeError, ValueError, inference.ProtocolError, sqlite3.Error) as exc:
        parser.exit(1, f"stage1-collect {args.command}: {exc}\n")
    print(f"stage1-collect {args.command}: complete")


if __name__ == "__main__":
    main()
