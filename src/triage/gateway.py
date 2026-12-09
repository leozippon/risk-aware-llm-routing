"""Single-active FIFO tiers and the Linux supervisor for the local vLLM pair."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import http.client
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol
import xml.etree.ElementTree as ET


if TYPE_CHECKING:
    from .simulation import ReplayModel


TIERS = ("gate", "specialist")
HOST = "127.0.0.1"


class Generator(Protocol):
    def generate(self, question: str, cap: int | None = None) -> dict: ...


@dataclass
class _Request:
    question: str
    prompt_tokens: tuple[int, int]
    arrival: float
    decision: float
    mode: str
    cap: int
    waits: tuple[float, float]
    counts: tuple[int, int]
    loads: tuple[float, float]
    hops: list[dict] = field(default_factory=list)
    answer: str = ""
    complete: float = 0.0


@dataclass
class _Hop:
    request: _Request
    queued: float
    estimate: float
    load: float
    submitted: float = 0.0


def run_fifo(
    arrivals: list[tuple[float, str, tuple[int, int]]], model: "ReplayModel", policy: str,
    generators: tuple[Generator, Generator], *, timeout: float,
) -> list[dict]:
    """Run fixed arrivals, given cold input lengths for the two model prompts.

    The dispatcher owns both queues. At most one generation call per tier is
    submitted at a time. Timeout stops admissions; already submitted calls must
    finish or hit the transport's own timeout before the worker threads can exit.
    """
    from .control import CAPS, GATE_CAP
    from .inference import FINAL_TOKENS
    from .simulation import SPECIALIST_DELIMITER_TOKENS

    offsets = [offset for offset, _, _ in arrivals]
    if (
        not math.isfinite(timeout) or timeout <= 0
        or any(not math.isfinite(t) or not 0 <= t < timeout for t in offsets)
        or offsets != sorted(offsets)
    ):
        raise ValueError("arrivals must be sorted nonnegative offsets before the timeout")

    if any(not math.isfinite(value) or value <= 0 for value in (*model.capacity, *model.gamma)):
        raise ValueError("KV capacities and per-token footprints must be positive and finite")
    queues: tuple[deque[_Hop], deque[_Hop]] = (deque(), deque())
    active: list[_Hop | None] = [None, None]
    completed: Queue[tuple[int, float, float, dict | Exception]] = Queue()
    requests: list[_Request] = []
    start = monotonic()
    deadline = start + timeout

    def generate(tier: int, request: _Request) -> None:
        began = monotonic()
        try:
            result = (generators[tier].generate(request.question, request.cap) if tier
                      else generators[tier].generate(request.question))
        except Exception as exc:
            completed.put((tier, began, monotonic(), exc))
        else:
            completed.put((tier, began, monotonic(), result))

    def dispatch(tier: int) -> None:
        if active[tier] is None and queues[tier] and monotonic() < deadline:
            hop = queues[tier].popleft()
            hop.submitted = monotonic()
            active[tier] = hop
            executor.submit(generate, tier, hop.request)

    def enqueue(tier: int, request: _Request) -> None:
        cap = request.cap if tier else GATE_CAP
        output_limit = cap + FINAL_TOKENS + SPECIALIST_DELIMITER_TOKENS if tier else cap
        prompt = request.prompt_tokens[tier]
        if type(prompt) is not int or prompt < 0:
            raise ValueError("cold prompt length must be a nonnegative integer")
        load = ((prompt + output_limit) * model.gamma[tier]) / model.capacity[tier]
        if load > 1:
            raise ValueError(f"{TIERS[tier]} KV reservation exceeds configured capacity")
        estimate = model.expected_seconds(tier, request.question, cap)
        if not math.isfinite(estimate) or estimate <= 0:
            raise ValueError(f"invalid service estimate for {TIERS[tier]}: {estimate!r}")
        queues[tier].append(_Hop(request, monotonic(), estimate, load))
        dispatch(tier)

    def snapshot(tier: int, now: float) -> tuple[float, int, float]:
        hop = active[tier]
        elapsed = now - hop.submitted if hop is not None else 0.0
        remaining = max(0.0, hop.estimate - elapsed) if hop is not None else 0.0
        wait = remaining + sum(queued.estimate for queued in queues[tier])
        # Like replay, use the active reservation, not realized output length or GPU telemetry.
        return wait, (hop is not None) + len(queues[tier]), hop.load if hop is not None else 0.0

    def admit(index: int) -> None:
        offset, question, prompt_tokens = arrivals[index]
        now = monotonic()
        w0, n0, l0 = snapshot(0, now)
        w1, n1, l1 = snapshot(1, now)
        waits, counts, loads = (w0, w1), (n0, n1), (l0, l1)
        mode, cap = model.choose(policy, question, waits, counts, loads)
        if type(cap) is not int or not ((mode == "G" and cap == GATE_CAP) or (mode in ("R", "S") and cap in CAPS)):
            raise ValueError(f"invalid routing decision: {(mode, cap)!r}")
        request = _Request(question, prompt_tokens, offset, now - start, mode, cap, waits, counts, loads)
        requests.append(request)
        enqueue(int(mode == "S"), request)

    def finish(completion: tuple[int, float, float, dict | Exception]) -> bool:
        tier, began, ended, result = completion
        hop = active[tier]
        assert hop is not None  # A completion exists only for the submitted head.
        request = hop.request
        if isinstance(result, Exception):
            raise RuntimeError(f"{TIERS[tier]} generation failed for arrival at {request.arrival:.3f}s") from result
        if ended > deadline:
            raise TimeoutError("live run exceeded its deadline")
        if result["prompt_tokens"] != request.prompt_tokens[tier]:
            raise ValueError(f"{TIERS[tier]} prompt count differs from the collected cold input")
        request.hops.append({
            "tier": TIERS[tier], "queued": hop.queued - start,
            "started": began - start, "completed": ended - start,
            "queue_seconds": began - hop.queued, "service_seconds": ended - began,
            "generator_seconds": result["seconds"], "tokens": result["tokens"],
            "prompt_tokens": result["prompt_tokens"],
        })
        active[tier] = None
        dispatch(tier)
        if tier == 0:
            request.hops[-1]["unresolved"] = result["unresolved"]
            if request.mode == "R" and result["unresolved"]:
                enqueue(1, request)
                return False
        request.answer = result["answer"]
        request.complete = ended - start
        return True

    next_arrival = drained = 0
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="tier") as executor:
        while drained < len(arrivals):
            now = monotonic()
            if now >= deadline:
                raise TimeoutError("live run exceeded its deadline")
            wake = min(deadline, start + offsets[next_arrival]) if next_arrival < len(arrivals) else deadline
            try:
                completion = completed.get(timeout=max(0.0, wake - now))
            except Empty:
                if next_arrival < len(arrivals) and monotonic() < deadline:
                    admit(next_arrival)
                    next_arrival += 1
            else:
                drained += finish(completion)

    return [{
        "arrival": req.arrival, "decision": req.decision,
        "dispatch_lag": req.decision - req.arrival, "completed": req.complete,
        "delay": req.complete - req.arrival, "mode": req.mode, "cap": req.cap,
        "waits": req.waits, "counts": req.counts, "loads": req.loads,
        "hops": req.hops, "answer": req.answer,
    } for req in requests]


def _idle_gpu(index: int) -> str:
    """Return the hardware UUID only if every idle indicator is readable and zero."""
    result = subprocess.run(
        ["nvidia-smi", "-i", str(index), "-q", "-x"], check=True, timeout=5,
        capture_output=True, env={**os.environ, "LC_ALL": "C"},
    )
    root = ET.fromstring(result.stdout)
    devices = root.findall("gpu")
    if root.tag != "nvidia_smi_log" or len(devices) != 1:
        raise RuntimeError(f"GPU {index}: expected one physical GPU in nvidia-smi output")
    gpu = devices[0]
    uuid = (gpu.findtext("uuid") or "").strip()
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
        raise RuntimeError(f"GPU {index}: missing or invalid GPU UUID")
    mig = (gpu.findtext("mig_mode/current_mig") or "").strip()
    if mig not in {"Disabled", "N/A", "[N/A]"}:
        raise RuntimeError(f"GPU {index}: MIG enabled or status unavailable ({mig!r})")
    processes = gpu.find("processes")
    if processes is None or len(processes) or (processes.text or "").strip():
        raise RuntimeError(f"GPU {index}: active processes or process query unavailable")
    for key, unit in (("fb_memory_usage/used", "MiB"), ("utilization/gpu_util", "%"),
                      ("utilization/memory_util", "%")):
        value = (gpu.findtext(key) or "").strip()
        if not re.fullmatch(rf"0\s+{unit}", value):
            raise RuntimeError(f"GPU {index}: {key} must be zero, got {value!r}")
    return uuid


def _check_port(port: int) -> None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, port))
    except OSError as exc:
        raise RuntimeError(f"cannot bind {HOST}:{port}: {exc}") from exc


def _ready(port: int, tier: str, timeout: float) -> bool:
    from .inference import VLLM_VERSION

    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        connection.request("GET", "/health")
        health = connection.getresponse()
        health.read()
        if health.status != 200:
            return False
        connection.request("GET", "/version")
        version = connection.getresponse()
        if version.status != 200 or json.load(version)["version"] != VLLM_VERSION:
            return False
        connection.request("GET", "/v1/models")
        models = connection.getresponse()
        return models.status == 200 and [item["id"] for item in json.load(models)["data"]] == [tier]
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError):
        return False
    finally:
        connection.close()


def _start(tier: str, uuid: str, model: Path, port: int) -> subprocess.Popen:
    from .inference import PROCESSOR, REASONING_CONFIG

    command = [
        str(Path(sys.executable).with_name("vllm")), "serve", str(model),
        "--host", HOST, "--port", str(port), "--served-model-name", tier,
        "--no-enable-prefix-caching", "--max-num-seqs", "1", "--api-server-count", "1",
        "--dtype", "bfloat16", "--max-model-len", "4096", "--generation-config", "vllm",
        "--gpu-memory-utilization", "0.85", "--enable-prompt-tokens-details", "--no-enable-log-requests",
        "--logprobs-mode", "raw_logprobs", "--logits-processors", PROCESSOR,
    ]
    if tier == "specialist":
        command += ["--reasoning-parser", "qwen3", "--reasoning-config", json.dumps(REASONING_CONFIG)]
    # V1 is the installed vLLM engine. Do not inherit vLLM settings for another deployment.
    env = {key: value for key, value in os.environ.items() if not key.startswith("VLLM_")}
    env.update(CUDA_VISIBLE_DEVICES=uuid, VLLM_HOST_IP=HOST, VLLM_USE_V2_MODEL_RUNNER="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return subprocess.Popen(command, env=env, start_new_session=True)


def _clean_up(servers: list[subprocess.Popen]) -> None:
    # The group leaders remain unreaped until after both signals. Their PGIDs
    # cannot be recycled to unrelated groups while we still use them.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in servers:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        if servers and sig == signal.SIGTERM:
            sleep(3)
    for process in servers:
        process.wait(timeout=5)


def serve_local() -> int:
    from .inference import VLLM_VERSION

    parser = argparse.ArgumentParser(description="Run the loopback vLLM V1 pair until stopped or timed out.")
    for tier, port in zip(TIERS, (8001, 8002), strict=True):
        parser.add_argument(f"--{tier}-gpu", required=True, type=int, help="physical nvidia-smi GPU index")
        parser.add_argument(f"--{tier}-model", required=True, type=Path, help="local model directory")
        parser.add_argument(f"--{tier}-port", type=int, default=port)
    parser.add_argument("--startup-timeout", type=float, default=240, help="seconds to wait for both servers")
    parser.add_argument("--run-timeout", type=float, default=900, help="maximum lifetime in seconds after readiness")
    args = parser.parse_args()
    indices = args.gate_gpu, args.specialist_gpu
    ports = args.gate_port, args.specialist_port
    models = tuple(model.resolve() for model in (args.gate_model, args.specialist_model))
    if min(indices) < 0 or len(set(indices)) != 2:
        parser.error("specify two distinct nonnegative physical GPU indices")
    if len(set(ports)) != 2 or any(not 1 <= port <= 65535 for port in ports):
        parser.error("specify two distinct ports in 1–65535")
    if len(set(models)) != 2 or any(not (model / "config.json").is_file() for model in models):
        parser.error("specify two distinct local model directories with config.json")
    if any(not math.isfinite(t) or t <= 0 for t in (args.startup_timeout, args.run_timeout)):
        parser.error("timeouts must be positive and finite")

    stop_signal = 0

    def stop(signum: int, _frame: object) -> None:
        nonlocal stop_signal
        stop_signal = signum

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    servers: list[subprocess.Popen] = []
    try:
        for port in ports:
            _check_port(port)
        if version("vllm") != VLLM_VERSION:
            raise RuntimeError(f"expected vLLM {VLLM_VERSION} in the local environment")
        uuids = tuple(_idle_gpu(index) for index in indices)
        if len(set(uuids)) != 2:
            raise RuntimeError("both GPU indices resolved to the same UUID")
        # These checks are snapshots, not a GPU reservation. Use an exclusive allocation.
        deadline = monotonic() + args.startup_timeout
        for tier, uuid, model, port in zip(TIERS, uuids, models, ports, strict=True):
            if stop_signal:
                return 128 + stop_signal
            servers.append(_start(tier, uuid, model, port))

        ready = False
        while not stop_signal:
            for tier, process in zip(TIERS, servers, strict=True):
                status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if status is not None:
                    raise RuntimeError(f"{tier} vLLM exited ({status.si_status}); see its logs above")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("server lifetime expired" if ready else "vLLM startup timed out")
            if not ready and all(_ready(port, tier, min(0.5, remaining / 4))
                                 for port, tier in zip(ports, TIERS, strict=True)):
                ready = True
                deadline = monotonic() + args.run_timeout
                for tier, port in zip(TIERS, ports, strict=True):
                    print(f"{tier}: http://{HOST}:{port}/v1", flush=True)
            sleep(min(0.25, remaining))
        return 128 + stop_signal
    except (OSError, RuntimeError, subprocess.SubprocessError, ET.ParseError) as exc:
        print(f"serve-local: {exc}", file=sys.stderr)
        return 1
    finally:
        _clean_up(servers)


if __name__ == "__main__":
    raise SystemExit(serve_local())
