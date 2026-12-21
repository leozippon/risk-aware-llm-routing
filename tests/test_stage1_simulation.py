from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import runpy

import pytest

from triage.simulation import poisson_events
from triage.stage1.control import CAPS, POLICIES, Tier, fit
from triage.stage1.panel import COUNTS, DOMAINS
from triage.stage1.simulation import KVCapacityError, replay


def tier(*, capacity=256.0, setup=0.0, block=64, maximum=2):
    rates = ((1, 2.0), (2, 1.0)) if maximum == 2 else ((1, 2.0),)
    return Tier(1.0, capacity, setup, 0.0, block, maximum, rates)


def outcome(tokens, prompt=1, *, correct=True):
    return {"tokens": tokens, "prompt_tokens": prompt, "correct": correct}


def row(key, *, g=2, s=2, prompt=1, unresolved=False, split="test", domain="math"):
    return {
        "id": key, "question": f"question {key}", "domain": domain, "split": split,
        "gate": {**outcome(g, prompt, correct=not unresolved), "unresolved": unresolved},
        "specialist": {str(cap): outcome(s, prompt) for cap in CAPS},
    }


@dataclass
class RecordedPolicy:
    tiers: tuple[Tier, Tier]
    decisions: dict = field(default_factory=dict)
    seen: list = field(default_factory=list)

    def choose(self, policy, domain, question, state):
        self.seen.append((domain, question, state))
        return self.decisions.get(question, ("G", 0))


def test_decode_rates_follow_the_current_batch_and_results_stay_in_arrival_order():
    t = tier()
    model = RecordedPolicy((t, t))
    results, pressure = replay([(1, row("short")), (0, row("long", g=6))], model, "test")
    assert [(r["id"], r["arrival"], r["completed"]) for r in results] == [("long", 0, 4), ("short", 1, 3)]
    assert model.seen[1][2][0] == (1, 0, 0.25)
    p = pressure["tiers"]["gate"]
    assert p["mean_running"] == 1.5
    assert p["mean_waiting"] == 0
    assert p["max_running"] == 2
    assert p["kv_mib_seconds"] == 384


def test_reasoning_cap_selects_its_observed_outcome_without_reserving_the_cap():
    t = tier(capacity=8, block=4)
    a, b = row("first", prompt=1), row("second", prompt=1)
    a["specialist"]["0"] = outcome(2, correct=False)
    a["specialist"]["4096"] = outcome(3, correct=True)
    completions = []
    for cap in (0, 4096):
        model = RecordedPolicy((t, t), {"question first": ("S", cap), "question second": ("S", 4096)})
        results, pressure = replay([(0, a), (0, b)], model, "test")
        assert model.seen[1][2][1] == (1, 0, 0.5)
        assert results[0]["correct"] == (cap == 4096)
        assert results[1]["completed"] == 2
        assert pressure["tiers"]["specialist"]["max_kv_fraction"] == 1
        completions.append(results[0]["completed"])
    assert completions == [2, 2.5]


def test_simultaneous_release_referral_and_arrival_share_the_specialist_queue():
    t = tier(setup=1, maximum=1)
    model = RecordedPolicy((t, t), {"question ref": ("R", 512), "question prior": ("S", 0),
                                   "question new": ("S", 2048)})
    results, pressure = replay([(0, row("ref", unresolved=True)), (0, row("prior")), (2, row("new"))], model, "test")
    assert [r["completed"] for r in results] == [4, 2, 6]
    assert results[0] == {"id": "ref", "arrival": 0, "delay": 4, "mode": "R", "cap": 512,
                          "correct": True, "referred": True, "completed": 4}
    assert model.seen[2][2] == ((0, 0, 0), (1, 0, 0.25))
    assert pressure["tiers"]["specialist"]["prefill_seconds"] == 3
    local, p = replay([(0, row("ref"))], model, "test")
    assert local[0]["delay"] == 2 and not local[0]["referred"]
    assert p["tiers"]["specialist"]["cold_prefills"] == 0


def test_page_growth_evicts_then_rebuilds_the_retained_prefix_during_setup():
    t = tier(capacity=12, block=2, setup=1)
    model = RecordedPolicy((t, t))
    results, pressure = replay([(0, row(key, g=7)) for key in ("old", "recent")], model, "test")
    # "recent" is evicted at 6 s holding 5 tokens, resumes when "old" ends at 7 s,
    # rebuilds 3 pages in 1 s of setup and decodes only its last 2 tokens.
    assert [r["completed"] for r in results] == [7, 9]
    p = pressure["tiers"]["gate"]
    assert p["preemptions"] == p["resumptions"] == 1
    assert p["cold_prefills"] == 2
    assert p["prefill_seconds"] == 3
    assert p["recompute_prefill_seconds"] == 1
    assert p["recomputed_tokens"] == 5
    assert p["queued_seconds"] == pytest.approx(1)
    assert p["kv_mib_seconds"] == pytest.approx(4 + 4 + 16 + 24 + 8 + 6 + 8)
    assert p["max_kv_fraction"] <= 1


def test_paged_occupancy_is_time_weighted_and_simultaneous_pressure_is_separate():
    single = tier(capacity=8, setup=1, block=4, maximum=1)
    model = RecordedPolicy((single, single), {"question observe": ("S", 0)})
    replayed, pressure = replay([(0, row("page", g=4)), (2.5, row("observe"))], model, "test")
    assert replayed[0]["delay"] == 3
    assert model.seen[1][2][0] == (1, 0, 1)  # Page growth precedes this arrival.
    p = pressure["tiers"]["gate"]
    assert p["kv_mib_seconds"] == pytest.approx(4 * 2.5 + 8 * 0.5)
    assert p["kv_ge_90_seconds"] == 0.5
    assert pressure["simultaneous"]["both_kv_ge_90"]["fraction"] == 0

    full = tier(capacity=4, setup=1, block=4)
    model = RecordedPolicy((full, full), {f"question s{i}": ("S", 0) for i in (1, 2)})
    results, pressure = replay([(0, row(key)) for key in ("g1", "s1", "g2", "s2")], model, "test")
    assert [r["completed"] for r in results] == [2, 2, 4, 4]
    assert pressure["simultaneous"]["both_queued"] == {"seconds": 2, "fraction": 0.5}
    assert pressure["simultaneous"]["both_kv_ge_90"] == {"seconds": 4, "fraction": 1.0}
    for stats in pressure["tiers"].values():
        assert stats["max_running"] == 1
        assert stats["preemptions"] == 0
        assert stats["kv_admission_blocked_seconds"] == 2
        assert stats["max_kv_fraction"] == 1


def test_empty_zero_work_and_impossible_singleton_boundaries():
    t = tier(capacity=4, block=4)
    model = RecordedPolicy((t, t))
    empty, summary = replay([], model, "test")
    assert empty == [] and summary["elapsed_seconds"] == 0
    instant, summary = replay([(0, row("instant", g=0, prompt=0))], model, "test")
    assert instant[0]["delay"] == 0 and summary["elapsed_seconds"] == 0
    with pytest.raises(KVCapacityError, match="5 prompt \\+ 0 generated"):
        replay([(0, row("prompt", prompt=5))], model, "test")
    with pytest.raises(KVCapacityError, match="1 prompt \\+ 4 generated"):
        replay([(0, row("growth", g=4))], model, "test")


def physics():
    probe = {"gamma_mib_per_token": 1.0, "capacity_mib": 12.0, "setup_seconds": 1.0,
             "fixed_mib_per_sequence": 0, "block_tokens": 4, "max_num_seqs": 2,
             "measured_rates": {"1": 2.0, "2": 1.0}}
    return {"compatible": True, "tiers": {"gate": probe, "specialist": probe}}


def development():
    train = [row("train", split="train")]
    cal = row("cal", split="calibration", g=7, s=7)
    cal["gate"]["correct"] = False
    for cap in CAPS[:-1]:
        cal["specialist"][str(cap)]["correct"] = False
    return train, [cal]


def test_generated_footprint_ablation_leaves_the_physical_pool_unchanged():
    train, calibration = development()
    model = fit(train, calibration, physics())
    a, b = (row(key, s=7) for key in ("one", "two"))
    events = [(0, a), (0, b)]
    full, physical = replay(events, model, "space-time")
    flat, physical_flat = replay(events, model, "constant-footprint")
    assert [(r["mode"], r["cap"]) for r in full] == [("S", 4096), ("S", 4096)]
    assert flat == full and physical_flat == physical
    assert physical["tiers"]["specialist"]["preemptions"] == 1
    assert physical["tiers"]["specialist"]["capacity_mib"] == 12


def test_registered_policy_replays_match_the_pinned_digest():
    """First pinned at 6cd537d, before run() existed. Re-pinned when resumes moved
    from decode-rate to setup-time rebuild; only traces with evictions changed."""
    probe = {**physics()["tiers"]["gate"], "capacity_mib": 32.0, "setup_seconds": 0.5, "max_num_seqs": 3,
             "measured_rates": {"1": 2.0, "2": 1.5, "3": 1.0}}
    hardware = {"compatible": True, "tiers": {"gate": {**probe, "measured_rates": {"1": 4.0, "3": 3.0}},
                                              "specialist": probe}}

    def rows(split):
        return [{
            "id": f"{split}{i}", "split": split, "domain": ("math", "code")[i % 2],
            "question": f"{split} question " + "word " * (i % 5) + str(i),
            "gate": {**outcome(2 + i % 5, 1 + i % 4, correct=i % 3 == 0), "unresolved": i % 3 == 1},
            "specialist": {str(cap): outcome(2 + j * (4 + i % 3), 1 + i % 4, correct=i % 4 <= j)
                           for j, cap in enumerate(CAPS)},
        } for i in range(12)]

    train, calibration = rows("train"), rows("calibration")
    model = fit(train, calibration, hardware)
    events = [(0.375 * i, r) for i, r in enumerate((calibration + train) * 2)]
    replays = [replay(events, model, policy) for policy in POLICIES]
    assert sum(p["tiers"]["specialist"]["preemptions"] for _, p in replays) > 0
    digest = sha256(json.dumps(replays, sort_keys=True).encode()).hexdigest()
    assert digest == "773cba3fdcc043710ddbb70f1662296aac0435ebe7d5d0b78e0e9fe222b03aa9"


def test_seed_pairs_preserve_marks_gaps_and_actual_arrivals():
    rows = [row(str(i), g=2 + i, s=2 + i) for i in range(4)]
    low = poisson_events(rows, rate=2, count=12, seed=1)
    high = poisson_events(rows, rate=8, count=12, seed=1)
    assert low == poisson_events(rows, rate=2, count=12, seed=1)
    assert [r["id"] for _, r in low] == [r["id"] for _, r in high]
    assert [a for a, _ in low] == pytest.approx([4 * a for a, _ in high])
    t = tier()
    g = RecordedPolicy((t, t))
    s = RecordedPolicy((t, t), {r["question"]: ("S", 4096) for r in rows})
    gate, _ = replay(low, g, "gate")
    spec, _ = replay(low, s, "specialist")
    assert [(r["arrival"], r["id"]) for r in gate] == [(r["arrival"], r["id"]) for r in spec]


PANEL_SHA = "1" * 64
DEV_RAW_SHA = "2" * 64


@pytest.fixture
def cli():
    script = Path(__file__).resolve().parents[1] / "scripts/stage1-evaluate.py"
    return runpy.run_path(str(script))


def registered_rows(*splits):
    return [row(f"{split}-{domain}-{i}", split=split, domain=domain)
            for split in splits for domain in DOMAINS for i in range(COUNTS[split])]


def scoring_marker(path, phase, rows, **inputs):
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(raw)
    marker = {
        "schema": 1, "phase": phase,
        "inputs_sha256": {"panel_manifest": PANEL_SHA, **inputs},
        "outputs_sha256": {f"{phase}.scored.jsonl": sha256(raw).hexdigest()},
        "rows_by_split": dict(Counter(r["split"] for r in rows)),
    }
    path.with_name(f"{phase}.scoring.json").write_text(json.dumps(marker))
    return marker


@pytest.fixture
def paths(tmp_path):
    out = tmp_path / "freeze"
    out.mkdir()
    dev, hw, heldout = (tmp_path / name for name in ("dev.scored.jsonl", "physics.json", "test.scored.jsonl"))
    hw.write_text(json.dumps(physics()))
    return dev, hw, heldout, out


@pytest.fixture
def frozen(cli, paths, monkeypatch):
    dev, hw, heldout, out = paths
    scoring_marker(dev, "dev", registered_rows("train", "calibration"), raw_responses=DEV_RAW_SHA)
    manifest = cli["freeze"](dev, hw, out)
    marker = heldout.with_name("test.scoring.json")
    assert not heldout.exists() and not marker.exists()
    digest = sha256((out / "load-manifest.json").read_bytes()).hexdigest()

    def write_test(rows):
        return scoring_marker(heldout, "test", rows, policy_header_sha256=digest, frozen_dev_responses_sha256=DEV_RAW_SHA)

    def no_replay(*_args):
        pytest.fail("invalid evaluation inputs reached replay")

    monkeypatch.setitem(cli["heldout_report"].__globals__, "evaluate", no_replay)
    return manifest, digest, write_test


def test_formal_freeze_and_test_accept_complete_exports(cli, paths, frozen, monkeypatch):
    dev, hw, heldout, out = paths
    manifest, digest, write_test = frozen
    dev_marker_hash = sha256(dev.with_name("dev.scoring.json").read_bytes()).hexdigest()
    assert manifest["scoring"] == {"dev_marker_sha256": dev_marker_hash, "panel_manifest_sha256": PANEL_SHA,
                                   "dev_raw_responses_sha256": DEV_RAW_SHA}
    assert manifest["fitted"]["representative"]["id"].startswith("calibration-")
    assert {"light", "expert", "dual"} == manifest["loads"]["live_rates"].keys()
    assert (out / "load-manifest.sha256").read_text().strip() == digest
    assert (out / "load-manifest.json").read_text() == json.dumps(manifest, sort_keys=True, ensure_ascii=False) + "\n"
    grid = json.loads((out / "structural.json").read_bytes())["slices"]["queued"]["grid"]
    assert "direct_s_cap" in grid[0][1]["arms"]["zero_gamma"]["decisions"]["class_0"]

    rows = registered_rows("test")
    write_test(rows)
    seen = []

    def record_evaluation(_model, actual_rows, actual_rates):
        seen.append((actual_rows, actual_rates))
        return []

    monkeypatch.setitem(cli["heldout_report"].__globals__, "evaluate", record_evaluation)
    result = cli["heldout_report"](dev, hw, out, heldout, out)
    assert seen == [(rows, manifest["loads"]["sim_rates"])]
    assert result["load_manifest_sha256"] == digest
    assert result["heldout_scoring_sha256"] == sha256(heldout.with_name("test.scoring.json").read_bytes()).hexdigest()
    assert result["split_sizes"] == {"train": 48, "calibration": 48, "test": 64}


@pytest.mark.parametrize(("problem", "message"), [
    ("short train", "train requires exactly 24"),
    ("short calibration", "calibration requires exactly 24"),
    ("domain imbalance", "train requires exactly 24"),
    ("bad phase", "schema or phase mismatch"),
    ("hash", "dev scored export SHA-256 mismatch"),
    ("count claim", "scoring marker row counts"),
])
def test_freeze_rejects_bad_development_inputs(cli, paths, problem, message):
    dev, hw, _, out = paths
    rows = registered_rows("train", "calibration")
    if problem == "short train":
        del rows[0]
    elif problem == "short calibration":
        rows.pop()
    elif problem == "domain imbalance":
        rows[0]["domain"] = "code"
    marker = scoring_marker(dev, "dev", rows, raw_responses=DEV_RAW_SHA)
    if problem == "bad phase":
        marker["phase"] = "pilot"
    elif problem == "hash":
        dev.write_bytes(dev.read_bytes() + b"\n")
    elif problem == "count claim":
        marker["rows_by_split"]["train"] = 47
    dev.with_name("dev.scoring.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match=message):
        cli["freeze"](dev, hw, out)
    assert not any(out.iterdir())


@pytest.mark.parametrize(("file", "message"), [
    ("dev.scoring.json", "frozen development scoring marker"),
    ("physics.json", "frozen development or physics hash"),
])
def test_frozen_bindings_checked_before_opening_heldout(cli, paths, frozen, file, message):
    dev, hw, heldout, out = paths
    changed = dev.with_name(file)
    changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        cli["heldout_report"](dev, hw, out, heldout, out)
    assert not (out / "evaluation.json").exists()


@pytest.mark.parametrize("tamper", ("source", "sampler", "structural"))
def test_verify_cli_checks_frozen_design_without_heldout(cli, paths, frozen, tamper, capsys):
    dev, hw, heldout, out = paths
    manifest, _, _ = frozen
    files_before = set(out.iterdir())
    argv = ["verify", str(dev.parent), "--dev", str(dev), "--physics", str(hw), "--frozen-dir", str(out)]
    cli["main"](argv)
    assert capsys.readouterr().out == "Stage 1 freeze verified\n"
    assert not heldout.exists() and set(out.iterdir()) == files_before

    if tamper == "structural":
        path = out / "structural.json"
        path.write_bytes(path.read_bytes() + b"\n")
        message = "structural report hash mismatch"
    else:
        if tamper == "source":
            manifest["sources_sha256"]["src/triage/simulation.py"] = "0" * 64
        else:
            manifest["design"]["sampler_python"] = [0, 0]
        raw = json.dumps(manifest).encode()
        (out / "load-manifest.json").write_bytes(raw)
        (out / "load-manifest.sha256").write_text(sha256(raw).hexdigest() + "\n")
        message = "frozen Stage 1 design or source hashes mismatch"
    with pytest.raises(SystemExit) as error:
        cli["main"](argv)
    assert error.value.code != 0
    assert message in capsys.readouterr().err
    assert not heldout.exists() and set(out.iterdir()) == files_before


@pytest.mark.parametrize(("key", "bad", "message"), [
    ("schema", True, "schema or phase mismatch"),
    ("phase", "dev", "schema or phase mismatch"),
    ("policy_header_sha256", "0" * 64, "policy header does not match"),
    ("panel_manifest", "0" * 64, "panel manifest does not match"),
    ("frozen_dev_responses_sha256", "0" * 64, "capture does not match"),
])
def test_bad_test_marker_rejected_before_opening_scored_export(cli, paths, frozen, key, bad, message):
    dev, hw, heldout, out = paths
    _, _, write_test = frozen
    marker = write_test(registered_rows("test"))
    target = marker if key in ("phase", "schema") else marker["inputs_sha256"]
    target[key] = bad
    heldout.with_name("test.scoring.json").write_text(json.dumps(marker))
    heldout.unlink()
    with pytest.raises(ValueError, match=message):
        cli["heldout_report"](dev, hw, out, heldout, out)


@pytest.mark.parametrize(("problem", "message"), [
    ("one row", "test requires exactly 32"),
    ("imbalanced", "test requires exactly 32"),
    ("duplicate ID", "duplicate ID or normalized question"),
    ("duplicate question", "duplicate ID or normalized question"),
    ("dev overlap ID", "duplicate ID or normalized question"),
    ("dev overlap question", "duplicate ID or normalized question"),
    ("hash", "test scored export SHA-256 mismatch"),
])
def test_scored_test_export_requires_complete_disjoint_rows(cli, paths, frozen, problem, message):
    dev, hw, heldout, out = paths
    _, _, write_test = frozen
    rows = registered_rows("test")
    if problem == "one row":
        rows = rows[:1]
    elif problem == "imbalanced":
        rows[0]["domain"] = "code"
    elif problem == "duplicate ID":
        rows[0]["id"] = rows[1]["id"]
    elif problem == "duplicate question":
        rows[0]["question"] = rows[1]["question"].upper()
    elif problem == "dev overlap ID":
        rows[0]["id"] = "train-math-0"
    elif problem == "dev overlap question":
        rows[0]["question"] = "  QUESTION CALIBRATION-MATH-0  "
    write_test(rows)
    if problem == "hash":
        heldout.write_bytes(heldout.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=message):
        cli["heldout_report"](dev, hw, out, heldout, out)
    assert not (out / "evaluation.json").exists()


def test_seed_estimates_and_drain_on_small_library_replay(cli):
    train, calibration = development()
    model = fit(train, calibration, physics())
    run, = cli["evaluate"](model, [row("heldout")], [1.0], count=3)
    assert run["requests_per_seed"] == 3
    assert [rep["seed"] for rep in run["replicates"]] == [1, 2, 3, 4, 5]
    assert set(run["policy_estimates"]) == set(POLICIES)
    assert set(run["paired_space_time_minus_comparator"]) == set(POLICIES) - {"space-time"}
    rep = run["replicates"][0]["policies"]["space-time"]
    assert rep["metrics"]["elapsed_seconds"] == rep["pressure"]["elapsed_seconds"]
    assert rep["metrics"]["drain_seconds"] > 0
