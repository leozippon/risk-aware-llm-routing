#!/usr/bin/env python3
"""Probe vLLM V1 KV block slope, token-proportional prefill law, and batch decode StepLaw.

Run inside an allocated single-GPU Zenith job (or local GPU) via:
    scripts/zenith-job.sh start -- scripts/probe-physics.py --max-prompt-tokens 4096

Writes `physics.json` (plus per-tier raw allocator traces under `physics-raw/`) to
`--out-dir` (default: `$ROUTING_RUN_DIR`). Output is directly consumable by
`triage.physics.TierPhysics.from_probe(...)`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import monotonic, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import physics as ph  # noqa: E402
from triage import serving  # noqa: E402

PORT = 8013
URL = f"http://{serving.HOST}:{PORT}"
SCHEDULER_CLS = "triage.physics.AllocatorObserverScheduler"
DISCOVERY_BYTES = 16 * 2**30
FULL_OUTPUT = 4096 + 1024 + 32
REPEATS = 2


def _save_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _model_meta(weights: Path, tier: str) -> dict:
    cfg_path = weights / "config.json"
    raw = cfg_path.read_bytes()
    cfg = json.loads(raw)
    if not any(weights.glob("*.safetensors")):
        raise ValueError(f"no safetensors found under {weights}")
    return {
        "tier": tier,
        "model": weights.name,
        "model_type": cfg.get("model_type"),
        "weights": str(weights.resolve()),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
    }


def _engine_args(max_model_len: int, kv_bytes: int, max_num_seqs: int) -> list[str]:
    return [
        "--dtype", "bfloat16",
        "--kv-cache-dtype", "auto",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--kv-cache-memory-bytes", str(kv_bytes),
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--enforce-eager",
        "--no-enable-log-requests",
    ]


@asynccontextmanager
async def _serve_tier(session, dest: Path, weights: Path, served_name: str, extra_args: list[str], startup: float):
    import aiohttp

    serving.check_port(PORT)
    dest.mkdir(parents=True, exist_ok=True)
    trace_path = dest / "allocator.jsonl"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(weights),
        "--served-model-name", served_name,
        "--host", serving.HOST,
        "--port", str(PORT),
        *extra_args,
        "--scheduler-cls", SCHEDULER_CLS,
    ]
    env = {
        **os.environ,
        ph.ALLOCATOR_TRACE_ENV: str(trace_path),
        ph.LEGACY_ALLOCATOR_TRACE_ENV: str(trace_path),
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_HOST_IP": serving.HOST,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    _save_json(dest / "command.json", {"command": cmd})
    with (dest / "server.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(cmd, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = monotonic() + startup
        while True:
            if os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                raise RuntimeError(f"{served_name} vLLM exited during startup; see {dest / 'server.log'}")
            try:
                async with session.get(f"{URL}/health", timeout=aiohttp.ClientTimeout(total=2)) as resp:
                    if resp.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            if monotonic() >= deadline:
                raise TimeoutError(f"{served_name} did not become ready within {startup}s")
            await asyncio.sleep(0.4)
        if not trace_path.is_file():
            raise RuntimeError(f"scheduler {SCHEDULER_CLS} did not emit allocator trace {trace_path}")
        with trace_path.open("r", encoding="utf-8") as reader:
            header = json.loads(reader.readline())
            yield reader, header
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                sleep(3)
        child.wait(timeout=15)


async def _stream_completion(session, served_name: str, prompt_len: int, max_tokens: int, slot: int, gate: asyncio.Event) -> dict:
    import aiohttp

    body = {
        "model": served_name,
        "prompt": [100 + slot] * prompt_len,
        "add_special_tokens": False,
        "temperature": 0.0,
        "ignore_eos": True,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    await gate.wait()
    sent = monotonic()
    first = None
    count = 0
    usage = None
    done = False
    async with session.post(f"{URL}/v1/completions", json=body, timeout=aiohttp.ClientTimeout(total=180)) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:400]}")
        async for raw in resp.content:
            line = raw.strip()
            if not line:
                continue
            if line == b"data: [DONE]":
                done = True
                break
            if not line.startswith(b"data: "):
                continue
            evt = json.loads(line[6:])
            for ch in evt.get("choices", []):
                toks = ch.get("token_ids") or []
                if toks and first is None:
                    first = monotonic()
                count += len(toks)
            if evt.get("usage"):
                usage = evt["usage"]
    finished = monotonic()
    if not done or first is None or count != max_tokens or usage is None:
        raise RuntimeError(f"synthetic completion mismatch: done={done} count={count}/{max_tokens}")
    return {
        "slot": slot,
        "prompt_tokens": prompt_len,
        "output_tokens": count,
        "sent": sent,
        "ttft": first - sent,
        "decode_seconds": finished - first,
        "wall_seconds": finished - sent,
    }


async def _run_wave(session, reader, served_name: str, batch: int, prompt_len: int, out_tokens: int) -> tuple[list[dict], list[dict]]:
    start_evt = asyncio.Event()
    begin = monotonic()
    tasks = [
        asyncio.create_task(_stream_completion(session, served_name, prompt_len, out_tokens, i, start_evt))
        for i in range(batch)
    ]
    try:
        await asyncio.sleep(0)
        start_evt.set()
        clients = await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    rows = []
    for line in reader.readlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("t", 0.0) >= begin:
                rows.append(rec)
    return rows, clients


def _fit_kv_growth(pool: dict, observations: list[tuple[int, int]]) -> dict:
    block_tokens = int(pool.get("block_tokens") or pool["groups"][0]["block_tokens"])
    block_mib = float(pool["bytes_per_block"]) / ph.MIB
    xs = np.array([math.ceil(p / block_tokens) * block_tokens for p, _ in observations], dtype=float)
    ys = np.array([blocks * block_mib for _, blocks in observations], dtype=float)
    X = np.column_stack([np.ones_like(xs), xs])
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    fixed_mib = max(0.0, float(coef[0]))
    gamma = float(coef[1])
    pred_blocks = np.round((fixed_mib + gamma * xs) / block_mib)
    max_res_blocks = float(np.max(np.abs(pred_blocks - np.array([b for _, b in observations], dtype=float))))
    return {
        "gamma_mib_per_token": gamma,
        "fixed_mib_per_sequence": fixed_mib,
        "block_tokens": block_tokens,
        "capacity_mib": float(pool["allocatable_blocks"]) * block_mib,
        "max_rounded_residual_blocks": max_res_blocks,
    }


def _fit_prefill_law(ttft_points: list[tuple[int, float]]) -> dict:
    xs = np.array([p for p, _ in ttft_points], dtype=float)
    ys = np.array([t for _, t in ttft_points], dtype=float)
    X = np.column_stack([np.ones_like(xs), xs])
    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
    t0 = max(1e-4, float(coef[0]))
    slope_s_per_tok = max(1e-7, float(coef[1]))
    prefill_rate = 1.0 / slope_s_per_tok
    return {
        "setup_seconds": t0,
        "prefill_rate": prefill_rate,
        "prefill_seconds_per_token": slope_s_per_tok,
        "ttft_observations": [{"prompt_tokens": int(p), "ttft_seconds": float(t)} for p, t in ttft_points],
    }


def _fit_step_law(measured_rates: dict[int, float]) -> dict:
    ns = np.array(sorted(measured_rates.keys()), dtype=float)
    inv_r = np.array([1.0 / measured_rates[int(n)] for n in ns], dtype=float)
    X = np.column_stack([np.ones_like(ns), ns])
    coef, *_ = np.linalg.lstsq(X, inv_r, rcond=None)
    step = max(1e-6, float(coef[0]))
    slope = max(0.0, float(coef[1]))
    law = ph.StepLaw(step=step, slope=slope)
    return {
        "step_law": {"step": law.step, "slope": law.slope},
        "measured_rates": {str(k): float(v) for k, v in sorted(measured_rates.items())},
        "rate_by_batch": {str(n): float(law(n)) for n in range(1, int(max(ns)) + 1)},
    }


async def _probe_tier(session, raw_root: Path, tier: str, weights: Path, max_prompt: int, batches: list[int], startup: float) -> dict:
    info = _model_meta(weights, tier)
    context = max_prompt + FULL_OUTPUT
    max_seqs = max(batches)
    tier_dir = raw_root / tier
    tier_dir.mkdir(parents=True, exist_ok=True)
    served = f"probe-{tier}"

    # 1. Discovery pass: measure single full-context high-water blocks and size a 2-context constrained pool.
    async with _serve_tier(session, tier_dir / "discovery", weights, served, _engine_args(context, DISCOVERY_BYTES, max_seqs), startup) as (reader, disc_pool):
        singleton_blocks = []
        for _ in range(REPEATS):
            rows, _ = await _run_wave(session, reader, served, 1, context - 32, 32)
            singleton_blocks.append(max((r["used"] for r in rows), default=0))
        block_bytes = int(disc_pool["bytes_per_block"])
        target_blocks = max(2 * max(singleton_blocks), 64)
        budget_bytes = int(target_blocks * block_bytes * 1.05)

    # 2. Calibration pass: KV slope, prefill rate, and batch decode StepLaw.
    async with _serve_tier(session, tier_dir / "calibration", weights, served, _engine_args(context, budget_bytes, max_seqs), startup) as (reader, pool):
        block_tokens = int(pool.get("block_tokens") or pool["groups"][0]["block_tokens"])
        prompt_grid = sorted({
            block_tokens - 1, block_tokens, block_tokens + 1,
            2 * block_tokens, 4 * block_tokens,
            max_prompt // 4, max_prompt // 2, max_prompt,
        })
        prompt_grid = [p for p in prompt_grid if 1 <= p <= context - 64]

        kv_obs: list[tuple[int, int]] = []
        ttft_obs: list[tuple[int, float]] = []
        for _ in range(REPEATS):
            for p_len in prompt_grid:
                rows, clients = await _run_wave(session, reader, served, 1, p_len, 32)
                # Initial prefill occupancy = first active step's used blocks.
                active = [r["used"] for r in rows if r.get("running", 0) >= 1]
                if active:
                    kv_obs.append((p_len, active[0]))
                ttft_obs.append((p_len, clients[0]["ttft"]))

        rates_by_n: dict[int, list[float]] = {b: [] for b in batches}
        for _ in range(REPEATS):
            for b in batches:
                _, clients = await _run_wave(session, reader, served, b, 32, 128)
                per_stream = [c["output_tokens"] / max(c["decode_seconds"], 1e-6) for c in clients]
                rates_by_n[b].append(float(median(per_stream)))

        measured_rates = {b: float(median(vals)) for b, vals in rates_by_n.items()}
        # Bounded pressure check
        stress_rows, _ = await _run_wave(session, reader, served, min(max_seqs, 8), max_prompt // 2, 128)
        peak_kv = max((r["used"] for r in stress_rows), default=0) / max(1, int(pool["allocatable_blocks"]))
        denials = sum(int(r.get("denials", 0)) for r in stress_rows)
        preemptions = sum(int(r.get("preemptions", 0)) for r in stress_rows)

        result = {
            **info,
            **_fit_kv_growth(pool, kv_obs),
            **_fit_prefill_law(ttft_obs),
            **_fit_step_law(measured_rates),
            "max_num_seqs": max_seqs,
            "max_model_len": context,
            "kv_cache_memory_bytes": budget_bytes,
            "pool": pool,
            "pressure": {
                "peak_kv_fraction": peak_kv,
                "allocation_denials": denials,
                "preemptions": preemptions,
            },
        }
        _save_json(tier_dir / "tier.json", result)
        return result


async def _run(args: argparse.Namespace) -> None:
    import aiohttp

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw_root = out_dir / "physics-raw"
    raw_root.mkdir(mode=0o700, exist_ok=True)

    vllm_ver = version("vllm")
    if not args.allow_any_vllm and vllm_ver.split("+")[0] != serving.VLLM_VERSION:
        raise RuntimeError(f"expected vLLM {serving.VLLM_VERSION}, found {vllm_ver} (pass --allow-any-vllm to override)")

    gpu_name = subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"],
        text=True,
        timeout=30,
    ).strip()

    report: dict = {
        "compatible": False,
        "vllm_version": vllm_ver,
        "hardware": gpu_name,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_model_len": args.max_prompt_tokens + FULL_OUTPUT,
        "batches": args.batches,
        "tiers": {},
    }
    _save_json(out_dir / "physics.json", report)

    weights_map = {"gate": args.gate_weights.expanduser().resolve(), "specialist": args.specialist_weights.expanduser().resolve()}
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=30)) as session:
        for tier in ph.TIERS:
            report["tiers"][tier] = await _probe_tier(
                session, raw_root, tier, weights_map[tier], args.max_prompt_tokens, args.batches, args.startup_timeout
            )
            _save_json(out_dir / "physics.json", report)

    report["compatible"] = len(report["tiers"]) == len(ph.TIERS)
    _save_json(out_dir / "physics.json", report)
    print(f"probe-physics: wrote {out_dir / 'physics.json'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--gate-weights",
        type=Path,
        default=Path(os.environ.get("ROUTING_GATE_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/gate")),
    )
    parser.add_argument(
        "--specialist-weights",
        type=Path,
        default=Path(os.environ.get("ROUTING_SPECIALIST_WEIGHTS", "/personal_fast_storage/routing-stage0-20261209/models/specialist")),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("ROUTING_RUN_DIR", ".")),
        help="output artifact directory (default: $ROUTING_RUN_DIR)",
    )
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--allow-any-vllm", action="store_true")
    args = parser.parse_args(argv)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _: (_ for _ in ()).throw(SystemExit(128 + s)))
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
