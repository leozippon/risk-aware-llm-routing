from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import math
import subprocess
import sys

import pytest

from triage.control import CAPS, GATE_CAP, POLICIES
from triage.simulation import KVCapacityError, poisson_events, replay


def _record(id_, *, question=None, split="test", gate=1.0, specialist=1.0, unresolved=False):
    return {
        "id": id_, "split": split, "question": question or id_, "gold": "4",
        "gate": {"tokens": 9, "prompt_tokens": 50, "seconds": gate,
                 "correct": not unresolved, "unresolved": unresolved},
        "specialist": {
            str(cap): {"tokens": 31, "prompt_tokens": 60, "seconds": specialist, "correct": True}
            for cap in CAPS
        },
    }


class _Control:
    gamma = (1.0, 1.0)
    capacity = (1000.0, 1000.0)

    def __init__(self, modes):
        self.modes = modes
        self.calls = []

    def choose(self, policy, question, waits, counts, loads):
        self.calls.append((question, waits, counts, loads))
        mode = self.modes[question]
        return mode, GATE_CAP if mode == "G" else 64

    def expected_seconds(self, tier, question, cap):
        assert cap == (GATE_CAP if tier == 0 else 64)
        return 2.0


def test_fcfs_cold_referral_uses_actual_gate_completion_and_keeps_input_order():
    model = _Control({"r": "R", "s": "S", "g": "G", "s2": "S", "s3": "S", "resolved": "R"})
    events = [
        (3, _record("s3")), (2, _record("s2")),
        (0, _record("r", gate=3, specialist=2, unresolved=True)),
        (1, _record("s", specialist=5)), (1.5, _record("g")), (4, _record("resolved")),
    ]
    result = replay(events, model, "space-time")
    assert [r.id for r in result] == ["s3", "s2", "r", "s", "g", "resolved"]
    assert [r.completion_time for r in result] == [10, 7, 9, 6, 4, 5]
    assert [r.latency for r in result] == [7, 5, 9, 5, 2.5, 1]
    assert [(r.mode, r.cap, r.referred) for r in result] == [
        ("S", 64, False), ("S", 64, False), ("R", 64, True),
        ("S", 64, False), ("G", 128, False), ("R", 64, False),
    ]
    assert all(r.correct for r in result)
    assert model.calls[3][2] == (2, 1)  # Before referral: only S is active at the specialist.
    assert model.calls[4][2] == (1, 3)  # Referral joins behind s2, before arrival s3 at t=3.


def test_nonanticipating_state_does_not_use_service_length_quality_or_gold():
    rows = [_record("r", gate=5), _record("g"), _record("t")]
    alternate = deepcopy(rows)
    alternate[0]["gate"].update(seconds=50, tokens=128, correct=False, unresolved=True)
    alternate[0]["gold"] = "900"
    alternate[0]["specialist"]["64"].update(seconds=40, tokens=97, correct=False)
    modes = {"r": "R", "g": "G", "t": "G"}
    a, b = _Control(modes), _Control(modes)
    arrival_times = [0.0, 0.5, 2.5]
    result_a = replay(zip(arrival_times, rows), a, "space-time")
    result_b = replay(zip(arrival_times, alternate), b, "space-time")
    assert a.calls == b.calls == [
        ("r", (0.0, 0.0), (0, 0), (0.0, 0.0)),
        ("g", (1.5, 0.0), (1, 0), (0.178, 0.0)),
        ("t", (2.0, 0.0), (2, 0), (0.178, 0.0)),
    ]
    assert result_a[0].correct and not result_b[0].correct
    assert result_b[0].latency == 90


def test_admission_reserves_maximum_and_catches_oversized_outputs():
    model = _Control({"s": "S", "r": "R", "g": "G"})
    model.capacity = (178.0, 156.0)  # 60 prompt + 64 reason + 1 delimiter + 32 answer = 157.
    with pytest.raises(KVCapacityError, match=r"tier 1 needs 157 MiB.*capacity is 156"):
        replay([(0, _record("s"))], model, "space-time")
    assert not replay([(0, _record("r"))], model, "space-time")[0].referred
    with pytest.raises(KVCapacityError, match="tier 1"):
        replay([(0, _record("r", unresolved=True))], model, "space-time")
    model.capacity = (178.0, 157.0)
    assert replay([(0, _record("s"))], model, "space-time")[0].correct
    oversized = _record("g")
    oversized["gate"]["tokens"] = 129
    with pytest.raises(ValueError, match="output exceeds"):
        replay([(0, oversized)], model, "space-time")
    model.capacity = (177.0, 157.0)
    with pytest.raises(KVCapacityError, match="tier 0 needs 178 MiB"):
        replay([(0, _record("g"))], model, "space-time")


def test_poisson_stream_reuses_whole_question_realizations_across_rates():
    rows = [_record("one"), _record("two")]
    low = poisson_events(rows, 0.5, 8, 17)
    high = poisson_events(rows, 1.0, 8, 17)
    assert low == poisson_events(rows, 0.5, 8, 17)
    assert low != poisson_events(rows, 0.5, 8, 18)
    for (slow, first), (fast, second) in zip(low, high, strict=True):
        assert slow == pytest.approx(2 * fast)
        assert first is second and any(first is row for row in rows)


@pytest.fixture
def collection(tmp_path):
    # Protocol-shaped collection records with deterministic fixture timings; not measurements.
    rows = []
    for split in ("train", "calibration", "test"):
        for i in range(1, 7):
            rows.append(_record(
                f"{split}-{i}", split=split, question=f"{split} item {i}. " + "Read another sentence. " * i,
                gate=0.5 + 0.02 * i, specialist=1.5 + 0.02 * i if split != "test" else 4 + 0.02 * i,
                unresolved=i >= 4,
            ))
    for row in rows:
        if row['split'] == 'train':
            row['timing_mode'] = 'batch'  # Training fits only the question score.
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, rows


def test_cli_fits_and_writes_paired_results_and_mechanism(collection, tmp_path):
    source, rows = collection
    out = tmp_path / "result"
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
    subprocess.run([
        sys.executable, str(script), str(source), "--out-dir", str(out),
        "--requests", "4",
    ], check=True, capture_output=True, text=True)
    aggregate_bytes = (out / "aggregate.json").read_bytes()
    aggregate = json.loads(aggregate_bytes)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert manifest["aggregate_sha256"] == hashlib.sha256(aggregate_bytes).hexdigest()
    assert manifest["fixed_policy_caps"]["specialist"] == CAPS[-1]
    assert manifest["collection_protocol"]["specialist_reasoning_end_overhead"] == 1
    assert [run["rate_per_second"] for run in aggregate["runs"]] == pytest.approx([
        factor / 1.57 for factor in (0.25, 0.75, 1.25, 2.0)
    ])  # Calibration, never the test seconds.
    run = aggregate["runs"][1]
    assert run["requests_per_seed"] == 4
    test = [row for row in rows if row["split"] == "test"]
    for seed, replicate in zip((1, 2, 3, 4, 5), run["replicates"], strict=True):
        assert replicate["seed"] == seed and set(replicate["policies"]) == set(POLICIES)
        gate = replicate["policies"]["gate"]
        end = 0.0
        correct = 0
        delays = []
        for arrival, row in poisson_events(test, run["rate_per_second"], 4, seed):
            end = max(end, arrival) + row["gate"]["seconds"]
            delays.append(end - arrival)
            correct += row["gate"]["correct"]
        assert gate["elapsed_seconds"] == pytest.approx(end)
        assert gate["mean_cost"] == pytest.approx(0.01 * sum(d**2 for d in delays) / 4)
        assert gate["goodput"] == pytest.approx(correct / end)
    paired = run["paired_space_time_minus_comparator"]["gate"]["mean_net_value"]
    diffs = [rep["policies"]["space-time"]["mean_net_value"] - rep["policies"]["gate"]["mean_net_value"]
             for rep in run["replicates"]]
    assert paired["mean"] == pytest.approx(mean(diffs))
    half_width = 2.7764 * stdev(diffs) / math.sqrt(5)
    assert paired["ci95"] == pytest.approx([mean(diffs) - half_width, mean(diffs) + half_width])
    mechanism = aggregate["mechanism"]
    assert mechanism["fixed_question_id"].startswith("calibration-")
    idle, *_, high = mechanism["paths"]["joint"]
    assert idle["fitted_gamma"] == idle["zero_gamma"]  # With zero prices, footprints cannot alter decisions.
    for state in (idle, high):
        assert state["zero_gamma"]["fixed_question_specialist_only_depth"] in CAPS
        assert isinstance(state["fitted_gamma"]["referral_score_regions"], list)
