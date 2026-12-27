"""Paired cold specialist bursts with exogenous deadlines and offline grading."""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np

from triage import benchmark, judge, serving
from triage.dispatch import Offer, fit_scores, plan_wave
from triage.physics import StepLaw

SLOTS = 16
POOL_MIB = 2601
PAGES = int(POOL_MIB / (16 * 0.140625))
POLICIES = ("cap0", "cap512", "idle", "guarded")
WAVE_POLICIES = ("reserve-first", "joint")
ALL_POLICIES = POLICIES + WAVE_POLICIES
DEADLINES = (2, 6, 12)


def calibrate(client, pool):
    """Fit the observed burst makespan per token, including HTTP and prefill."""
    tokens = 256
    body = serving.request_body(
        client.prompt, serving.PROBE_QUESTIONS["math"][0], "math", client.tier, 0,
        probe_final=tokens,
    )
    body["allowed_token_ids"] = [client.prompt.single_token("1")]
    body["max_tokens"] += 8
    probes = []
    for n in (1, SLOTS):
        start = perf_counter()
        futures = [pool.submit(client.complete, body, "math") for _ in range(n)]
        outputs = [future.result() for future in futures]
        wall = perf_counter() - start
        if any(out["completion_tokens"] != tokens for out in outputs):
            raise RuntimeError("unexpected calibration length")
        probes.append({"streams": n, "tokens_per_stream": tokens, "wall_s": wall})
    first, last = (probe["wall_s"] / tokens for probe in probes)
    slope = max(0.0, (last - first) / (SLOTS - 1))
    return StepLaw(first - slope, slope), probes


@cache
def wave_planners():
    """Load the optional solver only for runs that request wave optimization."""
    from triage.wave import joint_plan, reserve_first

    return {"reserve-first": reserve_first, "joint": joint_plan}


def choose_plans(offers, policy, law, scores, pages=PAGES):
    """Use the same decisions for live execution and replay."""
    if policy in WAVE_POLICIES:
        planner = wave_planners()[policy]
        return planner(offers, scores=scores, step_law=law, slots=SLOTS, pages=pages)
    if policy in ("idle", "guarded"):
        return plan_wave(
            offers, guarded=policy == "guarded", step_law=law, slots=SLOTS,
            pages=pages, menu={domain: list(options) for domain, options in scores.items()},
        )
    if policy not in ("cap0", "cap512"):
        raise ValueError(f"unknown deadline policy {policy!r}")
    cap = 0 if policy == "cap0" else 512
    return [(cap, benchmark.ANSWER_TOKENS[o.domain]) for o in offers]


def serve(client, pool, questions, deadlines, policy, law, scores):
    def complete(body, domain):
        result = client.complete(body, domain)
        return result, perf_counter() - start

    start = perf_counter()
    offers = [
        Offer(
            q["domain"],
            len(client.prompt.render(q["question"], q["domain"], False)),
            len(client.prompt.render(q["question"], q["domain"], True)),
            deadline,
        )
        for q, deadline in zip(questions, deadlines, strict=True)
    ]
    plans = choose_plans(offers, policy, law, scores)
    decision_s = perf_counter() - start
    rows, pending = [], []
    for q, offer, plan in zip(questions, offers, plans, strict=True):
        domain = q["domain"]
        row = {
            "id": q["id"], "domain": domain, "deadline_s": offer.deadline,
            "prompt_zero": offer.prompt_zero, "prompt_think": offer.prompt_think,
            "declined": plan is None, "correct": False, "completion_tokens": 0,
        }
        rows.append(row)
        if plan is None:
            continue
        cap, final = plan
        if not 0 < final <= benchmark.ANSWER_TOKENS[domain]:
            raise ValueError("invalid answer window")
        body = serving.request_body(
            client.prompt, q["question"], domain, client.tier, cap,
            probe_final=final if final < benchmark.ANSWER_TOKENS[domain] else None,
        )
        if len(body["prompt"]) != (offer.prompt_think if cap else offer.prompt_zero):
            raise ValueError("prompt length changed after admission")
        row.update(cap=cap, final_window=final, submitted_s=perf_counter() - start)
        pending.append((row, pool.submit(complete, body, domain)))
    for row, future in pending:
        output, delay = future.result()
        row.update(delay_s=delay)
        for field in ("completion_tokens", "reasoning_tokens", "answer_tokens",
                      "answer_window_full", "parse_status", "answer"):
            row[field] = output[field]
    return {"policy": policy, "decision_s": decision_s, "wall_s": perf_counter() - start, "rows": rows}


def grade(batch, labels, judge_dir):
    served = [row for row in batch["rows"] if not row["declined"]]
    grades = benchmark.grade_rows(served, labels, judge_dir, workers=4)
    for row, score in zip(served, grades, strict=True):
        row.pop("answer")
        row.update(correct=score["correct"], grade=score["grade"])


def summarize(batches):
    rows = [r for batch in batches for r in batch["rows"]]
    served = [r for r in rows if not r["declined"]]
    timely = [r for r in served if r["delay_s"] <= r["deadline_s"]]
    correct = sum(r["correct"] for r in timely)
    return {
        "offered": len(rows), "served": len(served), "coverage": len(served) / len(rows),
        "declined": len(rows) - len(served), "late": len(served) - len(timely),
        "misses_including_declines": len(rows) - len(timely),
        "wrong": sum(not r["correct"] for r in served),
        "wrong_on_time": len(timely) - correct, "correct_on_time": correct,
        "correct_on_time_share": correct / len(rows),
        "served_p95_s": float(np.quantile([r["delay_s"] for r in served], .95)) if served else None,
        "wall_s": sum(b["wall_s"] for b in batches),
        "mean_decision_s": float(np.mean([b["decision_s"] for b in batches])),
        "generated_tokens": sum(r["completion_tokens"] for r in rows),
    }


def save(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-run", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", choices=ALL_POLICIES, default=POLICIES)
    args = parser.parse_args(argv)
    if len(set(args.policies)) != len(args.policies):
        parser.error("duplicate policy in --policies")
    if args.waves < 1:
        parser.error("waves must be positive")
    return args


def main():
    args = parse_args()
    policies = tuple(args.policies)
    if any(name in WAVE_POLICIES for name in policies):
        wave_planners()  # Load dependencies before starting the server or timing any wave.
    out = Path(os.environ["ROUTING_RUN_DIR"]).resolve(strict=True)
    panel = Path(os.environ["ROUTING_PANEL_DIR"])
    judge_dir = Path(os.environ["ROUTING_JUDGE_DIR"]).resolve(strict=True)
    smoke = judge.score_code("print(42)", [{"input": "", "output": "42\n"}], judge_dir)
    if not smoke.correct:
        raise RuntimeError(f"WASI judge probe failed: {smoke.diagnostic}")
    questions, digest = benchmark.load_questions(panel, heldout=True)
    labels, _ = benchmark.load_labels(panel, heldout=True)
    if args.waves > len(questions) // SLOTS:
        raise ValueError("waves must fit the heldout panel without replacement")
    random.Random(args.seed).shuffle(questions)
    scores = fit_scores(args.dev_run)
    spec = {
        "tier": "specialist", "weights": Path(os.environ["ROUTING_SPECIALIST_WEIGHTS"]),
        "port": 8000, "device": os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
        "log_path": out / "specialist.log", "max_num_seqs": SLOTS,
        "kv_cache_bytes": POOL_MIB * 1024**2,
    }
    report = {"seed": args.seed, "question_digest": digest, "slots": SLOTS, "pages": PAGES,
              "waves": args.waves, "policies": policies, "complete": False}
    batches = {name: [] for name in policies}
    with serving.managed_servers([spec]) as (clients, check_alive), ThreadPoolExecutor(SLOTS) as pool:
        client = clients[0]
        law, probes = calibrate(client, pool)
        report.update(step=law.step, slope=law.slope, probes=probes)
        save(out / "deadlines.json", report)
        for wave in range(args.waves):
            offset = wave * SLOTS
            sample = questions[offset:offset + SLOTS]
            deadlines = [DEADLINES[i % len(DEADLINES)] for i in range(offset, offset + SLOTS)]
            order = wave % len(policies)
            paired = []
            for name in policies[order:] + policies[:order]:
                check_alive()
                paired.append(serve(client, pool, sample, deadlines, name, law, scores))
            for batch in paired:
                grade(batch, labels, judge_dir)
                batches[batch["policy"]].append(batch)
            save(out / f"wave-{wave:02d}.json", paired)
            report.update(completed_waves=wave + 1, results={
                name: summarize(data) for name, data in batches.items()
            })
            save(out / "deadlines.json", report)
    report["complete"] = True
    save(out / "deadlines.json", report)


if __name__ == "__main__":
    main()
