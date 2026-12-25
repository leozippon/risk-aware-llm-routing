"""Unit tests for triage.live: V1 capacity & T5 occupancy variance, V2 plateau invariance, and V3 open-loop runner."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import random
from time import sleep

from triage.benchmark import Question
from triage.live import (
    SchedulerStep,
    compare_live_and_simulated,
    judge_capacity_cell,
    predict_capacity,
    read_scheduler_steps,
    run_open_loop_policy,
    run_v1_occupancy_variance,
    run_v2_plateau_check,
    steady_window,
)
from triage.physics import StepLaw, TierPhysics
from triage.policy import ClusterSnapshot, Decision
from triage.serving import MetricsSample
from triage.simulation import SimulatedRequest, simulate_cluster


def test_v1_capacity_prediction_scheduler_steps_and_t5_occupancy_variance() -> None:
    visits = [(128, 400), (128, 600), (256, 800), (64, 500)]
    pred = predict_capacity(visits, gamma=0.25, slots=8, pool_mib=400.0)
    assert pred["binding"] == "memory"
    assert pred["n_star"] < 8.0
    assert judge_capacity_cell(pred, {"ratio_to_prediction": 0.96, "binding": "memory"}) == "supported"
    assert judge_capacity_cell(pred, {"ratio_to_prediction": 0.65, "binding": "memory"}) == "refuted"

    lines = [
        '{"total_blocks": 100}\n',
        '{"t": 1.0, "running": 8, "waiting": 2, "used": 80, "preemptions": 0, "denials": 1, "seq": [[40, 1, [3]]]}\n',
    ]
    steps = read_scheduler_steps(lines)
    assert len(steps) == 1 and isinstance(steps[0], SchedulerStep)
    w_lo, w_hi = steady_window(steps, [1.5 + 0.2 * i for i in range(20)], 5.0, slots=8, needed=5)
    assert 1.0 < w_lo < w_hi == 5.0

    # T5 infinite-server Poisson KV occupancy mean (lambda F) & variance (lambda F_2) verification:
    # Use high-slot, high-memory infinite-server tier with heavy-tailed bimodal lengths Z in {40, 640}
    # so E[Z^3] >> E[Z]^3 and mean-length-only severely underpredicts Var(K(t)).
    rate_r = 200.0
    tier = TierPhysics("specialist", 0.25, 50_000.0, 0.0, math.inf, 0.0, 16, 128, StepLaw(1.0 / rate_r, 0.0))
    rng = random.Random(123)
    lam = 3.0
    t = 0.0
    prompts, outputs = [], []
    # Exact event-driven infinite-server KV trajectory over 800 seconds.
    deltas: list[tuple[float, int, float]] = []
    # Discretize page growth on 16-token boundaries for exactness.
    while t < 800.0:
        t += rng.expovariate(lam)
        p = 64
        z = 40 if rng.random() < 0.75 else 640
        prompts.append(p)
        outputs.append(z)
        m_prev = tier.reserved_mib(p, 0)
        deltas.append((t, 1, m_prev))
        # Page growth jumps during decode at rate_r.
        rem = (-p) % 16
        tok = rem
        while tok < z:
            t_grow = t + tok / rate_r
            m_next = tier.reserved_mib(p, tok + 1)
            deltas.append((t_grow, 0, m_next - m_prev))
            m_prev = m_next
            tok += 16
        t_end = t + z / rate_r
        deltas.append((t_end, -1, -m_prev))

    deltas.sort(key=lambda item: item[0])
    timeline: list[tuple[float, int, float]] = [(0.0, 0, 0.0)]
    cur_n = 0
    cur_kv = 0.0
    for ts, dn, dkv in deltas:
        if ts > 800.0:
            break
        cur_n += dn
        cur_kv = max(0.0, cur_kv + dkv)
        timeline.append((ts, cur_n, cur_kv))
    timeline.append((800.0, cur_n, cur_kv))

    v1 = run_v1_occupancy_variance(
        timeline,
        arrival_rate=lam,
        tier=tier,
        prompts=prompts,
        outputs=outputs,
        observed_decode_rate=rate_r,
        warmup_seconds=40.0,
        end_seconds=760.0,
    )
    assert v1["verdict"] == "supported"
    assert v1["closer_than_mean_only"] is True
    assert v1["predicted_t5"]["var_kv_mib2"] > 2.5 * v1["predicted_mean_length_only"]["var_kv_mib2"]


def test_v2_plateau_invariance_and_zero_credit_shift() -> None:
    # Build paired SimulatedRequest lists at two plateau loads (1.5 and 2.5) across three candidate caps.
    # Notice specialist throughput is pinned at 1.0 req/s on both loads while surplus traffic takes gate credit 0.4!
    runs: dict[float, dict[str, list[SimulatedRequest]]] = {}
    for load in (1.5, 2.5):
        n_total = int(load * 100)
        plans: dict[str, list[SimulatedRequest]] = {"cap_low": [], "cap_star": [], "cap_high": []}
        for i in range(n_total):
            arr = i / load
            # Specialist serves 1.0 req/s at cap_star (100 out of n_total), 1.3 req/s at cap_low, 0.6 req/s at cap_high.
            for name, cap_rate, qual, dur in (
                ("cap_low", min(load, 1.35), 0.70, 0.7),
                ("cap_star", 1.00, 0.88, 1.0),
                ("cap_high", 0.60, 0.93, 1.6),
            ):
                served = (i % n_total) < round(cap_rate * 100)
                dec = Decision.direct_specialist(1024) if served else Decision.decline()
                plans[name].append(
                    SimulatedRequest(
                        index=i,
                        id=f"q{i}",
                        cls="math",
                        arrival=arr,
                        completed=arr + (dur if served else 0.0),
                        delay=dur if served else 0.0,
                        ttft=0.02 if served else 0.0,
                        decision=dec,
                        referred=False,
                        declined=not served,
                        quality=qual if served else 0.40,
                        net_value=(qual - 0.40) if served else 0.0,
                    )
                )
        runs[load] = plans

    v2 = run_v2_plateau_check(
        runs,
        registered_plan="cap_star",
        plateau_loads=(1.5, 2.5),
        rescorings=[
            {"delay_cost": 0.0, "gate_credit": 0.40},
            {"delay_cost": 0.02, "gate_credit": 0.40},
            {"delay_cost": 0.0, "gate_credit": 0.0},
        ],
        zero_credit_shallower_plan="cap_low",
    )
    assert v2["verdict"] == "supported"
    assert v2["relative_rate_shift"] < 0.02


def test_v3_open_loop_runner_and_live_vs_simulation_comparison(tmp_path: Path) -> None:
    gate = TierPhysics("gate", 0.10, 1000.0, 0.005, math.inf, 0.0, 16, 8, StepLaw(0.001, 0.0))
    spec = TierPhysics("specialist", 0.20, 1000.0, 0.005, math.inf, 0.0, 16, 8, StepLaw(0.001, 0.0))

    class _FakeLiveClient:
        def __init__(self, tier: str) -> None:
            self.tier = tier
            self.active = 0
            self.gen_tokens = 0.0

        def generate(self, question: str, domain: str, cap: int = 0) -> dict:
            del domain
            self.active += 1
            try:
                sleep(0.015)
                easy = "easy" in question
                toks = 12 + cap // 64
                self.gen_tokens += toks
                if self.tier == "gate":
                    return {
                        "prompt_tokens": 32,
                        "completion_tokens": toks,
                        "reasoning_tokens": 0,
                        "answer_tokens": toks,
                        "parse_status": "valid",
                        "seconds": 0.015,
                        "low_decile_confidence": 0.92 if easy else 0.20,
                        "answer": "5" if easy else "0",
                    }
                return {
                    "prompt_tokens": 32,
                    "completion_tokens": toks,
                    "reasoning_tokens": cap // 64,
                    "answer_tokens": 12,
                    "parse_status": "valid",
                    "seconds": 0.015,
                    "answer": "5",
                }
            finally:
                self.active -= 1

    g_client = _FakeLiveClient("gate")
    s_client = _FakeLiveClient("specialist")

    def fake_scrape(port: int) -> MetricsSample:
        c = g_client if port == 9001 else s_client
        return MetricsSample(
            running=c.active,
            waiting=0,
            kv_fraction=0.05 * c.active,
            preemptions=0,
            generation_tokens_total=c.gen_tokens,
        )

    class _MixedPolicy:
        name = "mixed-test"
        seen_telemetry = 0

        def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
            if snapshot.decoded_tokens_total is not None:
                self.seen_telemetry += 1

        def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
            del snapshot
            if question.id == "q2":
                return Decision.decline()
            return Decision.cascade(0, 512, 0.5)

    questions = [
        Question("q0", "math", "easy math", (32, 32)),
        Question("q1", "math", "hard math", (32, 32)),
        Question("q2", "math", "decline math", (32, 32)),
    ]
    live_events = [(0.01 * i, q) for i, q in enumerate(questions)]
    pol = _MixedPolicy()
    measured = asyncio.run(
        run_open_loop_policy(
            live_events,
            pol,
            (g_client, s_client),
            (9001, 9002),
            timeout=5.0,
            interval=0.01,
            scrape_fn=fake_scrape,
            healthy_fn=lambda _p: True,
        )
    )
    assert measured["termination"] == "finished"
    assert measured["safe_to_continue"] is True
    assert pol.seen_telemetry >= 1
    assert measured["requests"][0]["referred"] is False
    assert measured["requests"][1]["referred"] is True
    assert measured["requests"][2]["declined"] is True

    # Build matching paired simulation rows and run compare_live_and_simulated.
    sim_rows = []
    labels = {}
    for q in questions:
        easy = "easy" in q.question
        labels[q.id] = {"answer": "5"}
        sim_rows.append(
            {
                "id": q.id,
                "domain": "math",
                "question": q.question,
                "gate": {"0": {"prompt_tokens": 32, "completion_tokens": 12, "parse_status": "valid", "low_decile_confidence": 0.92 if easy else 0.20, "correct": easy}},
                "specialist": {"512": {"prompt_tokens": 32, "completion_tokens": 20, "parse_status": "valid", "correct": True}},
            }
        )
    sim_events = [(0.01 * i, r) for i, r in enumerate(sim_rows)]
    sim_reqs, sim_tel = simulate_cluster(sim_events, (gate, spec), _MixedPolicy(), fallback_value=0.1)
    comp = compare_live_and_simulated(
        measured,
        sim_reqs,
        sim_tel,
        labels,
        tmp_path,
        fallback_value=0.1,
        blocks=2,
    )
    assert comp["fidelity"]["matched_n"] == 3
    assert comp["fidelity"]["decision_disagreements"] == 0
    assert comp["fidelity"]["referral_disagreements"] == 0
    assert comp["fidelity"]["decline_disagreements"] == 0
