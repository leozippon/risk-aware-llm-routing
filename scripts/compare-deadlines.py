"""Check paired live waves and report exploratory wave-cluster contrasts as JSON."""

import argparse
import json
import math
from pathlib import Path
import runpy
from statistics import mean, stdev
import sys

from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage import benchmark

LIVE = runpy.run_path(str(Path(__file__).with_name("run-deadlines.py")))
POLICIES = ("cap0", "cap512", "idle", "guarded")
SLOTS, DEADLINES = LIVE["SLOTS"], LIVE["DEADLINES"]
summarize = LIVE["summarize"]


def read_waves(directory):
    report = json.loads((directory / "deadlines.json").read_text())
    n = report["waves"]
    policies = tuple(report.get("policies", POLICIES))
    if "cap0" not in policies or len(policies) != len(set(policies)) or len(policies) < 2:
        raise ValueError("expected distinct policies including cap0")
    if (report["complete"] is not True or type(n) is not int or n < 2
            or report["completed_waves"] != n or report["slots"] != SLOTS
            or set(report["results"]) != set(policies)):
        raise ValueError("expected a complete run with at least two paired waves")
    files = [directory / f"wave-{i:02d}.json" for i in range(n)]
    if set(directory.glob("wave-*.json")) != set(files):
        raise ValueError("wave files do not match the run manifest")
    seen = set()
    waves = []
    for i, file in enumerate(files):
        batches = json.loads(file.read_text())
        order = i % len(policies)
        if tuple(b["policy"] for b in batches) != policies[order:] + policies[:order]:
            raise ValueError(f"wrong policy order in wave {i}")
        wave = {batch["policy"]: batch for batch in batches}
        for batch in batches:
            if len(batch["rows"]) != SLOTS:
                raise ValueError(f"incomplete batch in wave {i}")
        for j, rows in enumerate(zip(*(b["rows"] for b in batches), strict=True)):
            keys = ("id", "domain", "deadline_s", "prompt_zero", "prompt_think")
            identity = tuple(rows[0][k] for k in keys)
            qid, domain, deadline, zero, think = identity
            if (not isinstance(qid, str) or not qid or qid in seen or domain not in benchmark.DOMAINS
                    or deadline != DEADLINES[(i * SLOTS + j) % len(DEADLINES)]
                    or any(type(p) is not int or p <= 0 for p in (zero, think))
                    or any(tuple(r[k] for k in keys) != identity for r in rows)):
                raise ValueError(f"unpaired or duplicate request in wave {i}, position {j}")
            seen.add(qid)
            for batch, row in zip(batches, rows, strict=True):
                policy = batch["policy"]
                tokens = row["completion_tokens"]
                if type(row["correct"]) is not bool or type(row["declined"]) is not bool or type(tokens) is not int:
                    raise ValueError(f"invalid outcome in wave {i}, position {j}")
                if row["declined"]:
                    if row["correct"] or tokens or "delay_s" in row or policy in ("cap0", "cap512"):
                        raise ValueError(f"invalid decline in wave {i}, position {j}")
                elif (not row["grade"] or tokens <= 0 or not 0 <= row["delay_s"] <= batch["wall_s"]
                      or not row["parse_status"] or (row["correct"] and row["parse_status"] != "valid")
                      or (policy in ("cap0", "cap512") and
                          (row["cap"], row["final_window"]) != (int(policy[3:]), benchmark.ANSWER_TOKENS[domain]))):
                    raise ValueError(f"invalid completion in wave {i}, position {j}")
        waves.append(wave)
    for policy in policies:
        if summarize([wave[policy] for wave in waves]) != report["results"][policy]:
            raise ValueError(f"wave totals disagree with deadlines.json for {policy}")
    return policies, waves


def misses(row):
    return row["declined"] or row["delay_s"] > row["deadline_s"]


def hits(row):
    return row["correct"] and not misses(row)


def valid_on_time(row):
    return not misses(row) and row["parse_status"] == "valid"


def invalid_on_time(row):
    return not misses(row) and row["parse_status"] != "valid"


def counts(rows):
    declined = sum(r["declined"] for r in rows)
    missed = sum(map(misses, rows))
    valid = sum(map(valid_on_time, rows))
    return {"offered": len(rows), "correct_on_time": sum(map(hits, rows)), "declined": declined,
            "valid_on_time": valid, "invalid_on_time": len(rows) - missed - valid,
            "invalid_or_missed": len(rows) - valid,
            "late": missed - declined, "misses_including_declines": missed}


def contrast(waves, policy, baseline, metric, direction):
    """A win is a timely hit, a timely valid answer or an avoided miss relative to baseline."""
    wins = losses = 0
    differences = []
    for wave in waves:
        delta = 0
        for row, other in zip(wave[policy]["rows"], wave[baseline]["rows"], strict=True):
            diff = metric(row) - metric(other)
            delta += diff
            wins += direction * diff > 0
            losses += direction * diff < 0
        differences.append(100 * delta / SLOTS)
    estimate = mean(differences)
    half = t.ppf(.975, len(waves) - 1) * stdev(differences) / math.sqrt(len(waves))
    return {"delta_pp": estimate, "exploratory_wave_t95_pp": [estimate - half, estimate + half],
            "wins": wins, "losses": losses, "ties": len(waves) * SLOTS - wins - losses,
            "wave_deltas_pp": differences}


def compare(directory):
    policies, waves = read_waves(directory)
    results = {}
    rows_by_policy = {p: [r for wave in waves for r in wave[p]["rows"]] for p in policies}
    for policy in policies:
        batches = [wave[policy] for wave in waves]
        rows = rows_by_policy[policy]
        results[policy] = {
            **summarize(batches),
            **counts(rows),
            "late_cap0_to_invalid_on_time": sum(
                misses(base) and invalid_on_time(row)
                for base, row in zip(rows_by_policy["cap0"], rows, strict=True)
            ),
            "by_deadline_s": {d: counts([r for r in rows if r["deadline_s"] == d]) for d in DEADLINES},
            "by_domain": {d: counts([r for r in rows if r["domain"] == d]) for d in benchmark.DOMAINS},
        }
        if "idle" in policies and policy not in ("cap0", "cap512", "idle"):
            results[policy]["action_mismatches_vs_idle"] = sum(
                (a.get("cap"), a.get("final_window")) != (b.get("cap"), b.get("final_window"))
                for a, b in zip(rows, rows_by_policy["idle"], strict=True)
            )
    pairs = [(p, "cap0") for p in policies if p != "cap0"]
    if "guarded" in policies and "idle" in policies:
        pairs.append(("guarded", "idle"))
    contrasts = {
        f"{policy}_vs_{baseline}": {
            "correct_on_time": contrast(waves, policy, baseline, hits, 1),
            "valid_on_time": contrast(waves, policy, baseline, valid_on_time, 1),
            "misses_including_declines": contrast(waves, policy, baseline, misses, -1),
        }
        for policy, baseline in pairs
    }
    return {"waves": len(waves), "paired_arrivals": len(waves) * SLOTS, "policies": policies,
            "results": results, "contrasts": contrasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.directory), indent=2, allow_nan=False))
