#!/usr/bin/env python3
"""Run a small open-loop two-GPU check against a matched-arrival policy replay."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from time import monotonic

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from evaluate import load_rows, metrics
else:
    from .evaluate import load_rows, metrics

from triage.control import DEFAULT_CAPACITY, DEFAULT_GAMMA, POLICIES, Model, fit
from triage.data import correct
from triage.gateway import HOST, TIERS, run_fifo
from triage.inference import CAPS, MODEL_REVISIONS, VLLM_VERSION, Generator, protocol_manifest
from triage.simulation import RequestResult, poisson_events, replay


SERVING_VLLM = {"L20": VLLM_VERSION, "A100": "0.22.0"}
REGISTERED_LOAD = 1.25


@dataclass(frozen=True)
class RegisteredSetting:
    rate: float
    capacity: tuple[float, float]
    gamma: tuple[float, float]
    manifest_sha256: str


def registered_setting(path: Path, rows_sha256: str, seed: int, policies: Sequence[str]) -> RegisteredSetting:
    """Read the prespecified load and model parameters, never simulation results."""
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("invalid simulation manifest JSON") from exc
    if manifest["input_sha256"] != rows_sha256 or manifest["collection_protocol"] != protocol_manifest():
        raise ValueError("simulation manifest does not match the input rows and collection protocol")
    if seed not in manifest["seeds"] or any(policy not in manifest["policies"] for policy in policies):
        raise ValueError("seed or policy not registered in the simulation manifest")
    loads = manifest["load_multipliers"]
    if not isinstance(loads, list) or loads.count(REGISTERED_LOAD) != 1:
        raise ValueError(f"simulation manifest needs exactly one load multiplier {REGISTERED_LOAD}")
    rate = manifest["rates_per_second"][loads.index(REGISTERED_LOAD)]
    reference = manifest["calibration_full_depth_capacity_per_second"]
    if not math.isfinite(rate) or rate <= 0 or not math.isclose(rate, reference * REGISTERED_LOAD, rel_tol=1e-12):
        raise ValueError("simulation manifest rate disagrees with calibration full-depth capacity")
    c0, c1 = manifest["kv_capacity_mib"]
    g0, g1 = manifest["kv_growth_mib_per_token"]
    if any(not math.isfinite(value) or value <= 0 for value in (c0, c1, g0, g1)):
        raise ValueError("simulation manifest needs positive finite KV parameters")
    return RegisteredSetting(rate, (c0, c1), (g0, g1), hashlib.sha256(raw).hexdigest())


def _prompt_counts(row: Mapping) -> tuple[int, int]:
    """These are prefill input lengths, fixed before generation and independent of cap."""
    counts = [row["gate"]["prompt_tokens"], *(row["specialist"][str(c)]["prompt_tokens"] for c in CAPS)]
    if any(type(count) is not int or count <= 0 for count in counts) or len(set(counts[1:])) != 1:
        raise ValueError(f"row {row['id']!r}: expected positive, cap-independent specialist prompt length")
    return counts[0], counts[1]


def _require_isolated_test_timing(test: list[dict]) -> None:
    for row in test:
        if not isinstance(row["gold"], str):
            raise ValueError("test answers must be numerical strings")
        for obs in (row["gate"], *row["specialist"].values()):
            if obs.get("timing_mode", row.get("timing_mode", "isolated")) != "isolated":
                raise ValueError("held-out replay needs isolated empirical seconds, not batched timings")
            if type(obs["seconds"]) not in (int, float) or not math.isfinite(obs["seconds"]) or obs["seconds"] <= 0:
                raise ValueError("held-out replay needs positive finite service seconds")


def _retime(
    calibration: list[dict], generators: tuple[Generator, Generator], count: int, deadline: float,
) -> tuple[list[dict], list[str | int]]:
    """Use only L20 timings to fit service; reserve other rows for paired outcomes.

    The existing fit treats `batch` observations as outcomes without usable
    isolated service seconds and imputes their cold durations from the fit.
    This marker is internal to the fit view; the empirical replay rows are untouched.
    """
    panel = {row["id"] for row in sorted(calibration, key=lambda r: str(r["id"]))[:count]}

    def outcome(generator: Generator, row: dict, old: dict, cap: int | None = None) -> dict:
        if row["id"] not in panel:
            return {**old, "timing_mode": "batch"}
        if monotonic() >= deadline:
            raise TimeoutError("L20 calibration timing exceeded the request window")
        observed = generator.generate(row["question"], cap)
        if monotonic() >= deadline:
            raise TimeoutError("L20 calibration timing exceeded the request window")
        if observed["prompt_tokens"] != old["prompt_tokens"]:
            raise ValueError(f"calibration row {row['id']!r} has a different prompt token count")
        score = correct(observed.pop("answer"), row["gold"])
        return {**observed, "correct": score, "timing_mode": "isolated"}

    gate, specialist = generators
    rows = [{
        **row, "gate": outcome(gate, row, row["gate"]),
        "specialist": {str(cap): outcome(specialist, row, row["specialist"][str(cap)], cap) for cap in CAPS},
    } for row in calibration]
    return rows, sorted(panel, key=str)


def _l20_prediction(events: Sequence[tuple[float, Mapping]], model: Model) -> list[tuple[float, dict]]:
    """Give the replay engine fitted durations conditional on held-out trace lengths."""
    def predicted(tier: int, outcome: Mapping) -> dict:
        return {**outcome, "seconds": model.duration(tier, outcome["tokens"])}

    return [(at, {
        **row, "gate": predicted(0, row["gate"]),
        "specialist": {cap: predicted(1, outcome) for cap, outcome in row["specialist"].items()},
    }) for at, row in events]


def _comparison(observed: list[dict], simulated: list[RequestResult], events: Sequence[tuple[float, Mapping]]) -> dict:
    live, paired = [], []
    for sample, expected, (at, row) in zip(observed, simulated, events, strict=True):
        if expected.id != row["id"] or expected.arrival_time != at or sample["arrival"] != at:
            raise ValueError("live and replay arrivals are not aligned")
        record = {key: value for key, value in sample.items() if key != "answer"}
        score = correct(sample["answer"], row["gold"])
        referred = record["mode"] == "R" and len(record["hops"]) == 2
        live.append(RequestResult(row["id"], at, record["completed"], record["mode"], record["cap"], score, referred))
        record.update(
            id=row["id"], correct=score, referred=referred,
            simulated={
                "delay": expected.latency, "completed": expected.completion_time,
                "mode": expected.mode, "cap": expected.cap, "correct": expected.correct,
                "referred": expected.referred,
            },
            delay_difference_seconds=record["delay"] - expected.latency,
            mode_disagreement=record["mode"] != expected.mode,
            decision_disagreement=(record["mode"], record["cap"]) != (expected.mode, expected.cap),
            path_disagreement=(referred != expected.referred or (record["mode"] == "S") != (expected.mode == "S")),
        )
        paired.append(record)
    differences = [row["delay_difference_seconds"] for row in paired]
    return {
        "observed": metrics(live), "simulated": metrics(simulated),
        "fidelity": {
            "paired_requests": len(live),
            "observed_minus_simulated_mean_seconds": fmean(differences),
            "mean_absolute_difference_seconds": fmean(abs(difference) for difference in differences),
            "mode_disagreements": sum(row["mode_disagreement"] for row in paired),
            "decision_disagreements": sum(row["decision_disagreement"] for row in paired),
            "path_disagreements": sum(row["path_disagreement"] for row in paired),
        },
        "requests": paired,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="JSONL of joint potential outcomes")
    parser.add_argument("--out", type=Path, required=True, help="new file for paired results (private artifact)")
    parser.add_argument("--timing-source", choices=("A100", "L20"), required=True,
                        help="hardware used to measure the held-out rows' isolated seconds")
    parser.add_argument("--serving-hardware", choices=SERVING_VLLM, default="L20", help="hardware serving this run (default L20)")
    rate_source = parser.add_mutually_exclusive_group(required=True)
    rate_source.add_argument("--rate", type=float, help="prespecified arrivals per second; choose without test outcomes")
    rate_source.add_argument("--sim-manifest", type=Path, help="use the simulation manifest's registered 1.25 load and KV parameters")
    parser.add_argument("--policy", choices=POLICIES, default="space-time")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--requests", type=int, default=12, help="held-out arrivals (1–48; start with 12)")
    parser.add_argument("--retime-calibration", type=int, default=0,
                        help="measure 0–8 fixed non-test questions on L20 before fit (4 calls per question)")
    parser.add_argument("--timeout", type=float, default=300,
                        help="seconds for pre-fit requests and live arrivals/drain combined; queued work stops at timeout")
    for tier, port in zip(TIERS, (8001, 8002), strict=True):
        parser.add_argument(f"--{tier}-port", type=int, default=port)
        parser.add_argument(f"--{tier}-name", help=f"override the {tier} served model alias")
    args = parser.parse_args(argv)
    if not 1 <= args.requests <= 48 or not 0 <= args.retime_calibration <= 8:
        parser.error("require 1–48 arrivals and 0–8 pre-fit calibration questions")
    hardware = args.serving_hardware
    if args.retime_calibration and hardware != "L20":
        parser.error("pre-fit retiming is only offered for L20")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive and finite")
    default_names = TIERS if hardware == "L20" else tuple(MODEL_REVISIONS[tier][0] for tier in TIERS)
    names = (args.gate_name or default_names[0], args.specialist_name or default_names[1])
    ports = args.gate_port, args.specialist_port
    if len(set(ports)) != 2 or any(not 1 <= port <= 65535 for port in ports):
        parser.error("require distinct ports in 1–65535")
    if args.out.exists() or not args.out.parent.is_dir():
        parser.error("output must be a new file in an existing directory")

    try:
        raw = args.rows.read_bytes()
        rows_sha256 = hashlib.sha256(raw).hexdigest()
        setting = registered_setting(args.sim_manifest, rows_sha256, args.seed, (args.policy,)) if args.sim_manifest else None
        rate = setting.rate if setting else args.rate
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be positive and finite")
        splits = load_rows(raw)
        test = splits["test"]
        calibration = splits["calibration"]
        if args.retime_calibration > len(calibration):
            raise ValueError("retime count exceeds the calibration split size")
        _require_isolated_test_timing(test)
        events = poisson_events(test, rate, args.requests, args.seed)
        arrivals = [(at, row["question"], _prompt_counts(row)) for at, row in events]
        if events[-1][0] >= args.timeout:
            raise ValueError("the planned last arrival falls outside the request window")

        protocol = protocol_manifest()
        generators = (Generator(f"http://{HOST}:{ports[0]}/v1", names[0], TIERS[0]),
                      Generator(f"http://{HOST}:{ports[1]}/v1", names[1], TIERS[1]))
        versions = tuple(generator.check_server() for generator in generators)
        if any(version.partition("+")[0] != SERVING_VLLM[hardware] for version in versions):
            raise ValueError(f"{hardware} live serving requires vLLM {SERVING_VLLM[hardware]} on both tiers")
        if len(set(versions)) != 1:
            raise ValueError("the two tiers must use the same vLLM build")
        deadline = monotonic() + args.timeout
        retimed_ids = []
        if args.retime_calibration:
            calibration, retimed_ids = _retime(calibration, generators, args.retime_calibration, deadline)
        model = fit(splits["train"], calibration, capacity=setting.capacity if setting else DEFAULT_CAPACITY,
                    gamma=setting.gamma if setting else DEFAULT_GAMMA)
        observed = run_fifo(arrivals, model, args.policy, generators, timeout=deadline - monotonic())
        simulated = replay(events, model, args.policy)
        report = _comparison(observed, simulated, events)
        if retimed_ids:
            predicted = replay(_l20_prediction(events, model), model, args.policy)
            calibrated = _comparison(observed, predicted, events)
            calibrated["comparison"] = (
                "paired policy-level L20 prediction; replay service durations are fit on L20 non-test timings "
                "and conditional on held-out counterfactual trace tokens; the arrival-time policy never sees those tokens"
            )
            report["l20_calibrated"] = calibrated
        report["run"] = {
            "input_sha256": rows_sha256,
            "sim_manifest_sha256": setting.manifest_sha256 if setting else None,
            "load_multiplier": REGISTERED_LOAD if setting else None,
            "split_sizes": {key: len(rows) for key, rows in splits.items()},
            "seed": args.seed, "rate_per_second": rate, "arrivals": args.requests,
            "timeout_seconds": args.timeout, "policy": args.policy, "ports": dict(zip(TIERS, ports, strict=True)),
            "model_aliases": dict(zip(TIERS, names, strict=True)),
            "serving_hardware": hardware, "serving_vllm_version": versions[0],
            "replay_empirical_timing_source": args.timing_source,
            "service_fit_timing": ("isolated L20 pre-fit calibration subset" if retimed_ids
                                   else "isolated calibration timings from the input collection"),
            "retimed_calibration_ids": retimed_ids, "retimed_calls": 4 * len(retimed_ids),
            "retiming": "pre-fit only; unretimed calibration outcomes retain their joint labels and lengths with fitted times",
            "setup_seconds": model.setup, "decode_tokens_per_second": model.rate, "timing_fit": model.timing_fit,
            "kv_budget_mib": model.capacity, "kv_growth_mib_per_token": model.gamma,
            "load": "active reservation divided by configured KV budget, not GPU memory telemetry",
            "protocol": protocol,
            "comparison": (
                f"paired policy-level replay on the same hardware type ({hardware}); not same-path timing replay"
                if args.timing_source == hardware else
                f"paired policy-level replay; cross-platform {args.timing_source} empirical timings versus {hardware}, "
                "not same-hardware timing validation"
            ),
            "measurement": "monotonic clock from before first arrival through drain; no warm-up exclusions; pre-fit calls outside the measured window",
            "limits": "single small run; tail percentiles are descriptive and give no population tail estimate",
        }
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.out.open("x", encoding="utf-8") as output:
            output.write(payload)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
