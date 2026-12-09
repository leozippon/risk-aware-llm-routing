#!/usr/bin/env python3
"""Stage GSM8K, checkpoint one tier at a time, and score private potential outcomes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from triage import data, inference  # type: ignore[import-not-found]  # noqa: E402


def private_dir(path: Path) -> Path:
    path = path.resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("put experiment artifacts outside the Git checkout")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("artifact directory must be owned by you with permissions 0700")
    return path


@contextmanager
def locked(path: Path):
    with (path / ".collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another collection command is using this directory") from None
        yield


def encoded(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def decoded(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise ValueError(f"invalid private JSON at line {err.lineno}") from None


def atomic_lines(path: Path, rows):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            for row in rows:
                file.write(encoded(row) + "\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args, path: Path):
    spec = {
        "source": data.source_manifest(),
        "split_rule": data.SPLIT_RULE,
        "counts": {key: getattr(args, key) for key in data.DEFAULT_COUNTS},
        "inference": inference.protocol_manifest(),
    }
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        previous = load_manifest(path)
        if previous["spec"] != spec:
            raise ValueError("existing run has a different specification; use a new run directory")
        return
    if any(path.glob("*.sqlite3")):
        raise ValueError("run manifest missing for existing checkpoints")
    rows = data.load_rows(args.source_dir, **spec["counts"])
    if not rows:
        raise ValueError("select at least one question")
    atomic_lines(path / "questions.jsonl", ({"id": r.id, "split": r.split, "question": r.question} for r in rows))
    atomic_lines(path / "gold.json", [{r.id: r.gold for r in rows}])
    atomic_lines(manifest_path, [{
        "spec": spec,
        "questions_sha256": digest(path / "questions.jsonl"),
        "gold_sha256": digest(path / "gold.json"),
    }])


def load_manifest(path: Path):
    manifest = decoded((path / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["spec"]["inference"] != inference.protocol_manifest()
            or manifest["spec"]["source"] != data.source_manifest()
            or manifest["spec"]["split_rule"] != data.SPLIT_RULE
            or manifest["questions_sha256"] != digest(path / "questions.jsonl")):
        raise ValueError("run differs from the current specification or question file checksum")
    return manifest


def questions(path: Path, development_only: bool):
    with (path / "questions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = decoded(line)
            if not development_only or row["split"] != "test":
                yield row


def open_checkpoint(path: Path, tier: str, config: dict):
    db = sqlite3.connect(path / f"{tier}.sqlite3")
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT NOT NULL, cap INTEGER NOT NULL, result TEXT NOT NULL, PRIMARY KEY (id, cap))")
            for key, value in config.items():
                db.execute("INSERT OR IGNORE INTO config VALUES (?, ?)", (key, encoded(value)))
            stored = dict(db.execute("SELECT key, value FROM config"))
            if stored != {key: encoded(value) for key, value in config.items()}:
                raise ValueError(f"{tier} checkpoint has a different configuration; use a new run directory")
        return db
    except BaseException:
        db.close()
        raise


def collect(args, path: Path):
    if args.workers < 1:
        raise ValueError("workers must be positive")
    load_manifest(path)
    tier = args.command
    model = args.model or inference.MODEL_REVISIONS[tier][0]
    client = inference.Generator(args.base_url, model, tier)
    config = {
        "run_sha256": digest(path / "manifest.json"),
        "workers": args.workers,
        "served_model": model,
        "vllm_version": client.check_server(),
    }
    caps = (0,) if tier == "gate" else inference.CAPS
    with closing(open_checkpoint(path, tier, config)) as db:
        done = set(db.execute("SELECT id, cap FROM responses"))
        pending = [(row, cap) for row in questions(path, args.development_only) for cap in caps if (row["id"], cap) not in done]
        if not pending:
            return
        timing_mode = "isolated" if args.workers == 1 else "batch"

        def generate(job):
            row, cap = job
            outcome = client.generate(row["question"], cap or None)
            return row["id"], cap, encoded({**outcome, "timing_mode": timing_mode})

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for start in range(0, len(pending), args.workers):
                for key, cap, result in executor.map(generate, pending[start : start + args.workers]):
                    with db:
                        db.execute("INSERT INTO responses (id, cap, result) VALUES (?, ?, ?)", (key, cap, result))


def read_checkpoint(path: Path, tier: str):
    file = path / f"{tier}.sqlite3"
    if not file.is_file():
        raise ValueError(f"missing {tier} checkpoint")
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        binding = db.execute("SELECT value FROM config WHERE key = 'run_sha256'").fetchone()
        if binding != (encoded(digest(path / "manifest.json")),):
            raise ValueError(f"{tier} checkpoint belongs to a different run")
        return {(key, cap): decoded(result) for key, cap, result in db.execute("SELECT id, cap, result FROM responses")}


def merge(args, path: Path):
    manifest = load_manifest(path)
    if manifest["gold_sha256"] != digest(path / "gold.json"):
        raise ValueError("gold file checksum mismatch")
    gold = decoded((path / "gold.json").read_text(encoding="utf-8"))
    gate = read_checkpoint(path, "gate")
    specialist = read_checkpoint(path, "specialist")

    def score(result, expected):
        return {**result, "correct": data.correct(result["answer"], expected)}

    def rows():
        for question in questions(path, args.development_only):
            key = question["id"]
            if (key, 0) not in gate or any((key, cap) not in specialist for cap in inference.CAPS):
                raise ValueError("missing tier responses; run both collection commands before merge")
            answer = gold[key]
            yield {
                **question,
                "gold": answer,
                "gate": score(gate[key, 0], answer),
                "specialist": {str(cap): score(specialist[key, cap], answer) for cap in inference.CAPS},
            }

    name = "development.jsonl" if args.development_only else "responses.jsonl"
    atomic_lines(path / name, rows())


def serve(args):
    from importlib.metadata import version

    if not inference.supported_vllm(version("vllm")):
        raise ValueError(f"install a supported vLLM release: {', '.join(inference.VLLM_VERSIONS)}")
    model, revision = inference.MODEL_REVISIONS[args.tier]
    weights = args.weights.resolve() if args.weights else None
    if weights is not None and not weights.is_dir():
        raise ValueError("local weights directory does not exist")
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights) if weights else model,
        "--served-model-name", model,
        "--host", args.host, "--port", str(args.port),
        "--dtype", "bfloat16", "--max-model-len", "4096", "--generation-config", "vllm",
        "--no-enable-prefix-caching", "--enable-prompt-tokens-details", "--no-enable-log-requests",
        "--logprobs-mode", "raw_logprobs", "--logits-processors", inference.PROCESSOR,
    ]
    if weights is None:
        command += ["--revision", revision, "--tokenizer-revision", revision]
    if args.tier == "specialist":
        command += ["--reasoning-parser", "qwen3", "--reasoning-config", encoded(inference.REASONING_CONFIG)]
    env = {**os.environ, "VLLM_USE_V2_MODEL_RUNNER": "0"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    os.execvpe(command[0], command, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("source", help="stage verified bytes for transfer or offline use")
    source.add_argument("--source-dir", type=Path, required=True)
    source.add_argument("--from-dir", type=Path, help="pinned HF snapshot containing main/ (otherwise download)")
    prep = sub.add_parser("prepare", help="pin counts and separate questions from gold in a new run")
    prep.add_argument("--source-dir", type=Path, required=True)
    for split, default in data.DEFAULT_COUNTS.items():
        prep.add_argument(f"--{split}", type=int, default=default)
    for tier in inference.MODEL_REVISIONS:
        cmd = sub.add_parser(tier, help=f"resume question-only {tier} inference")
        cmd.add_argument("--base-url", default="http://127.0.0.1:8000", help="trusted vLLM HTTP base URL")
        cmd.add_argument("--model", help="server alias for the same pinned weights")
        cmd.add_argument("--workers", type=int, default=1, help="concurrent HTTP requests; default records isolated timing")
    sub.add_parser("merge", help="score the paired responses and write responses.jsonl")
    server = sub.add_parser("serve", help="run one protocol-compatible vLLM server")
    server.add_argument("tier", choices=inference.MODEL_REVISIONS)
    server.add_argument("--weights", type=Path, help="local copy of the pinned model revision")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    probe = sub.add_parser("probe", help="verify the decoder on synthetic input before any collection")
    probe.add_argument("tier", choices=inference.MODEL_REVISIONS)
    probe.add_argument("--base-url", default="http://127.0.0.1:8000")
    probe.add_argument("--model", help="server alias for the same pinned weights")
    for name in ("prepare", "gate", "specialist", "merge"):
        sub.choices[name].add_argument("--run-dir", type=Path, required=True)
        if name != "prepare":
            sub.choices[name].add_argument("--development-only", action="store_true", help="exclude official test rows")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command == "serve":
            serve(args)
        elif args.command == "probe":
            client = inference.Generator(args.base_url, args.model or inference.MODEL_REVISIONS[args.tier][0], args.tier)
            client.check_server()
            client.probe()
        elif args.command == "source":
            path = private_dir(args.source_dir)
            with locked(path):
                data.stage_source(path, args.from_dir)
        else:
            path = private_dir(args.run_dir)
            with locked(path):
                {"prepare": prepare, "gate": collect, "specialist": collect, "merge": merge}[args.command](args, path)
    except (ImportError, OSError, ValueError, inference.ProtocolError, sqlite3.Error) as err:
        parser.exit(1, f"collect {args.command}: {err}\n")
    print(f"collect {args.command}: complete")


if __name__ == "__main__":
    main()
