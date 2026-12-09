#!/usr/bin/env bash
# Custom zenith-entry.sh workload for an already allocated zone 5 A100-80GB-2 job.
set +x
set -euo pipefail
umask 077

usage() {
    printf '%s\n' 'Usage: bash scripts/live-zenith.sh PRIOR_ARTIFACTS_DIR' \
        'Use the completed A100 collection artifact directory on personal GPFS (responses.jsonl and sim/manifest.json).' \
        'Under zenith-entry.sh, write only to the new ROUTING_RUN_DIR; no allocation or data download is performed.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# != 1 ]]; then usage >&2; exit 2; fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
unset VLLM_API_KEY

# Keep process-group leaders unreaped until teardown, so their IDs cannot be
# recycled while cleanup can still signal them. Do not use global GPU/PID lists.
exec "${PYTHON:-python3}" - "$1" <<'PY'
import hashlib
import http.client
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic, sleep

from scripts.live import REGISTERED_LOAD, SERVING_VLLM, registered_setting
from triage.gateway import HOST, TIERS, _check_port, _clean_up

SEED, REQUESTS = 1, 12
POLICIES = ("space-time", "static-cascade", "mean-cmu")
PORTS = (8001, 8002)
LIVE_SECONDS = 100
started = monotonic()
children = []
servers = []
stop_signal = 0


def stop(signum, _frame):
    global stop_signal
    stop_signal = signum


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, stop)


def check_deadline(deadline, label):
    if stop_signal:
        raise SystemExit(128 + stop_signal)
    if monotonic() >= min(started + 540, deadline):
        raise TimeoutError(f"{label} timed out")


def private_dir(path, runs):
    path = path.resolve(strict=True)
    info = path.stat()
    if not path.is_dir() or not path.is_relative_to(runs) or info.st_uid != os.getuid() or info.st_mode & 0o777 != 0o700:
        raise ValueError("artifact directories must be owned, private (0700), and under the staged GPFS runs directory")
    return path


def no_reap(child):
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def check_servers():
    for tier, child in servers:
        status = no_reap(child)
        if status is not None:
            raise RuntimeError(f"{tier} vLLM exited ({status.si_status}); see its private log")


def launch(args, **kwargs):
    check_deadline(float("inf"), "job")
    child = subprocess.Popen([sys.executable, *args], start_new_session=True, **kwargs)
    children.append(child)
    return child


def run_checked(args, label, seconds):
    child = launch(args)
    deadline = monotonic() + seconds
    while True:
        check_deadline(deadline, label)
        check_servers()
        if no_reap(child) is not None:
            rc = child.wait()
            children.remove(child)
            if rc:
                raise RuntimeError(f"{label} failed ({rc}); see private job logs")
            return
        sleep(0.1)


def healthy(port):
    connection = http.client.HTTPConnection(HOST, port, timeout=0.5)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def audit(report, policy, setting, source_hash, baseline):
    run = report["run"]
    if (run["serving_hardware"], run["replay_empirical_timing_source"], run["policy"], run["seed"],
        run["rate_per_second"], run["input_sha256"], run["sim_manifest_sha256"]) != (
            "A100", "A100", policy, SEED, setting.rate, source_hash, setting.manifest_sha256):
        raise RuntimeError(f"{policy}: live report does not match the registered setting")
    paired = report["requests"]
    trace = [(row["id"], row["arrival"]) for row in paired]
    if len(trace) != REQUESTS or report["fidelity"]["paired_requests"] != REQUESTS or (baseline is not None and trace != baseline):
        raise RuntimeError(f"{policy}: live reports do not share the registered arrival trace")
    counts = {}
    for tier in TIERS:
        hops = sorted((hop["started"], hop["completed"]) for row in paired for hop in row["hops"] if hop["tier"] == tier)
        if any(end <= start for start, end in hops) or any(end > start for (_, end), (start, _) in zip(hops, hops[1:])):
            raise RuntimeError(f"{policy}: invalid or overlapping {tier} live visits")
        counts[tier] = len(hops)
    return trace, counts


def main():
    runs = (Path(os.environ["ROUTING_SOURCE_DIR"]).resolve().parent / "runs").resolve(strict=True)
    prior = private_dir(Path(sys.argv[1]), runs)
    output = private_dir(Path(os.environ["ROUTING_RUN_DIR"]), runs)
    if prior == output or Path.cwd().is_relative_to(output) or output.is_relative_to(Path.cwd()):
        raise ValueError("use the old collection as input and the new job artifact directory as output")
    rows, manifest = prior / "responses.jsonl", prior / "sim/manifest.json"
    if any(not path.is_file() or not path.resolve().is_relative_to(prior) for path in (rows, manifest)):
        raise ValueError("missing prior responses.jsonl or sim/manifest.json")
    source_hash = hashlib.sha256(rows.read_bytes()).hexdigest()
    setting = registered_setting(manifest, source_hash, SEED, POLICIES)
    weights = [Path(os.environ[f"ROUTING_{tier.upper()}_WEIGHTS"]).resolve(strict=True) for tier in TIERS]
    if len(set(weights)) != 2 or any(not (path / "config.json").is_file() for path in weights):
        raise ValueError("the two staged local model directories are required")
    names = [*(f"{tier}.log" for tier in TIERS), *(f"{policy}.json" for policy in POLICIES), "verification.json"]
    if any((output / name).exists() or (output / name).is_symlink() for name in names):
        raise ValueError("Zenith live outputs must not already exist")
    if version("vllm").partition("+")[0] != SERVING_VLLM["A100"]:
        raise ValueError("the A100 run requires the vLLM 0.22.0 image")
    for port in PORTS:
        _check_port(port)

    # Respect the allocation's device mask. If CUDA_VISIBLE_DEVICES is not set,
    # use container-local ordinals only after checking that exactly two are visible.
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2 or len(set(devices)) != 2 or any(
        not re.fullmatch(r"(?:0|[1-9][0-9]*|GPU-[0-9a-fA-F-]{36})", device) for device in devices
    ):
        raise ValueError("expected a two-device CUDA allocation, not a MIG or ambiguous mask")
    # Use a short-lived process so the supervisor does not retain a CUDA context.
    run_checked(["-c", """
import torch
if torch.cuda.device_count() != 2 or any(
    'A100' not in device.name or device.total_memory < 75 * 2**30
    for device in (torch.cuda.get_device_properties(i) for i in range(2))
):
    raise SystemExit('expected exactly two visible A100-80GB devices')
"""], "allocated GPU check", 20)

    for tier, device, port, path in zip(TIERS, devices, PORTS, weights, strict=True):
        with (output / f"{tier}.log").open("x") as log:
            child = launch(["scripts/collect.py", "serve", tier, "--weights", str(path),
                            "--host", HOST, "--port", str(port)],
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": device}, stdout=log, stderr=subprocess.STDOUT)
        servers.append((tier, child))
    deadline = monotonic() + 180
    while True:
        check_deadline(deadline, "two-server startup")
        check_servers()
        if all(healthy(port) for port in PORTS):
            break
        sleep(0.5)
    for tier, port in zip(TIERS, PORTS, strict=True):
        run_checked(["scripts/collect.py", "probe", tier, "--base-url", f"http://{HOST}:{port}"], f"{tier} synthetic probe", 25)

    trace = None
    visits = {}
    for policy in POLICIES:
        result = output / f"{policy}.json"
        run_checked(["scripts/live.py", str(rows), "--sim-manifest", str(manifest), "--serving-hardware", "A100",
                     "--timing-source", "A100", "--policy", policy, "--seed", str(SEED), "--requests", str(REQUESTS),
                     "--timeout", str(LIVE_SECONDS), "--gate-port", str(PORTS[0]), "--specialist-port", str(PORTS[1]),
                     "--out", str(result)], f"{policy} live run", LIVE_SECONDS + 5)
        trace, visits[policy] = audit(json.loads(result.read_bytes()), policy, setting, source_hash, trace)
    with (output / "verification.json").open("x") as file:
        json.dump({"serving_hardware": "A100", "same_hardware_type_replay": True, "synthetic_probes_passed": list(TIERS),
                   "seed": SEED, "requests_per_policy": REQUESTS, "rate_per_second": setting.rate,
                   "load_multiplier": REGISTERED_LOAD, "trace_sha256": hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                   "live_visits_per_policy": visits}, file, indent=2, allow_nan=False)
        file.write("\n")
    print("live-zenith: three paired policy runs completed; see verification.json")


try:
    main()
except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
    raise SystemExit(f"live-zenith: {exc}") from None
finally:
    _clean_up(children)
PY
