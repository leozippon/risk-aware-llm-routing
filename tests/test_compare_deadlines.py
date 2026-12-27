import json
from pathlib import Path
import runpy

import pytest


@pytest.mark.parametrize("configured", [None, ("cap0", "guarded", "reserve-first", "joint")])
def test_paired_waves_and_missing_pairs(tmp_path, configured):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "compare-deadlines.py"))
    policies = configured or script["POLICIES"]
    results = {policy: [] for policy in policies}
    for wave in range(6):
        order = wave % len(policies)
        batches = []
        for policy in policies[order:] + policies[:order]:
            rows = []
            for j in range(16):
                index = wave * 16 + j
                decline = policy == "guarded" and j == 0
                row = dict(id=str(index), domain="math", deadline_s=(2, 6, 12)[index % 3],
                           prompt_zero=30, prompt_think=27, declined=decline, correct=False,
                           completion_tokens=0)
                if not decline:
                    row.update(correct=j <= wave if policy == "guarded" else j == 0,
                               parse_status="invalid" if policy == "guarded" and j == 15 else "valid",
                               completion_tokens=8, grade="exact", cap=512 if policy == "cap512" else 0,
                               final_window=64, delay_s=13 if policy == "idle" or (policy == "cap0" and j == 15) else 2)
                rows.append(row)
            batch = dict(policy=policy, rows=rows, decision_s=0.01, wall_s=14)
            batches.append(batch)
            results[policy].append(batch)
        file = tmp_path / f"wave-{wave:02d}.json"
        file.write_text(json.dumps(batches))
    report = dict(complete=True, waves=6, completed_waves=6, slots=16,
                  results={p: script["summarize"](results[p]) for p in policies})
    if configured:
        report["policies"] = configured
    (tmp_path / "deadlines.json").write_text(json.dumps(report))
    evidence = script["compare"](tmp_path)
    guarded = evidence["results"]["guarded"]
    assert guarded["correct_on_time"] == 15
    assert guarded["misses_including_declines"] == 6
    assert guarded["valid_on_time"] == 84
    assert guarded["invalid_on_time"] == guarded["late_cap0_to_invalid_on_time"] == 6
    assert evidence["contrasts"]["guarded_vs_cap0"]["valid_on_time"]["losses"] == 6
    assert guarded["by_deadline_s"][2]["offered"] == 32
    assert guarded["generated_tokens"] == 90 * 8
    hits = evidence["contrasts"]["guarded_vs_cap0"]["correct_on_time"]
    assert (hits["wins"], hits["losses"], hits["ties"]) == (15, 6, 75)
    assert hits["delta_pp"] == 9.375
    assert hits["exploratory_wave_t95_pp"] == pytest.approx([-2.8957, 21.6457], abs=0.001)
    if configured:
        assert set(evidence["contrasts"]) == {"guarded_vs_cap0", "reserve-first_vs_cap0", "joint_vs_cap0"}
    else:
        assert guarded["action_mismatches_vs_idle"] == 6
        misses = evidence["contrasts"]["guarded_vs_idle"]["misses_including_declines"]
        assert (misses["wins"], misses["losses"]) == (90, 0)
        assert misses["delta_pp"] == -93.75
    batches[0]["rows"][0]["id"] = "unpaired"
    file.write_text(json.dumps(batches))
    with pytest.raises(ValueError, match="unpaired"):
        script["compare"](tmp_path)
    file.unlink()
    with pytest.raises(ValueError, match="manifest"):
        script["compare"](tmp_path)
