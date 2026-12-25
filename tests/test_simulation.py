"""Unit and integration tests for triage.simulation: KV paging, prefill stall, bursts, and sqrt(n) scaling."""

from __future__ import annotations

import math

import pytest

from triage.analysis import pair_panel_rows, summarize_panel
from triage.fluid import build_instance, solve
from triage.physics import StepLaw, TierPhysics
from triage.policy import (
    AlwaysSpecialistPolicy,
    ClusterSnapshot,
    Decision,
    PrimalDualPolicy,
    StaticCascadePolicy,
    TwoPriceIndexPolicy,
)
from triage.simulation import (
    KVCapacityError,
    batch_means_ci,
    nonstationary_events,
    poisson_events,
    simulate_cluster,
    summarize_simulation,
)


def _sim_tiers(spec_pool_mib: float = 1800.0) -> tuple[TierPhysics, TierPhysics]:
    gate = TierPhysics("gate", 0.10, 1200.0, 0.01, 15_000.0, 0.0, 16, 4, StepLaw(0.010, 0.0004))
    spec = TierPhysics("specialist", 0.25, spec_pool_mib, 0.02, 15_000.0, 0.0, 16, 4, StepLaw(0.018, 0.0010))
    return gate, spec


def _paired_workload() -> tuple[list[dict], list[dict]]:
    raw_rows = []
    for i in range(16):
        qid = f"q-{i:02d}"
        dom = "math" if i < 8 else "mc"
        easy = dom == "mc" or i % 4 == 0
        for cap in (0, 512, 4096):
            raw_rows.append(
                {
                    "id": qid,
                    "domain": dom,
                    "tier": "gate",
                    "cap": cap,
                    "prompt_tokens": 96,
                    "completion_tokens": 24 + cap // 8,
                    "parse_status": "valid",
                    "low_decile_confidence": 0.90 if easy else 0.25,
                    "correct": easy,
                }
            )
            raw_rows.append(
                {
                    "id": qid,
                    "domain": dom,
                    "tier": "specialist",
                    "cap": cap,
                    "prompt_tokens": 96,
                    "completion_tokens": 60 if cap == 0 else (240 if cap == 512 else 720),
                    "parse_status": "valid",
                    "correct": True if cap == 4096 else (easy or (cap == 512 and i % 2 == 0)),
                }
            )
    return raw_rows, pair_panel_rows(raw_rows)


def test_kv_paging_eviction_token_proportional_rebuild_and_capacity_guard() -> None:
    # Tight specialist KV pool: 150 MiB with gamma = 0.5 MiB/tok (8 MiB per 16-token page).
    # Single sequence needs 16 prompt + 160 output = 176 tokens = 11 pages = 88 MiB (fits alone),
    # while two concurrent sequences peak at 176 MiB > 150 MiB, forcing newest-resident preemption & prefix rebuild!
    gate, _ = _sim_tiers()
    tight_spec = TierPhysics("specialist", 0.50, 150.0, 0.01, 2000.0, 0.0, 16, 4, StepLaw(0.01, 0.0))
    row = {
        "id": "long",
        "domain": "math",
        "gate": {"0": {"prompt_tokens": 16, "completion_tokens": 16, "correct": False, "parse_status": "valid", "low_decile_confidence": 0.2}},
        "specialist": {"4096": {"prompt_tokens": 16, "completion_tokens": 160, "correct": True}},
    }
    events = [(0.0, row), (0.01, row)]
    reqs, tel = simulate_cluster(events, (gate, tight_spec), AlwaysSpecialistPolicy(4096))
    assert len(reqs) == 2 and all(r.quality == 1.0 for r in reqs)
    spec_tel = tel["tiers"]["specialist"]
    assert spec_tel["preemptions"] >= 1
    assert spec_tel["resumptions"] >= 1
    assert spec_tel["recomputed_tokens"] > 0
    assert spec_tel["recompute_prefill_seconds"] > 0.0

    # A sequence exceeding an empty replica's entire KV pool must fail fast with KVCapacityError.
    oversized = {
        "id": "huge",
        "domain": "math",
        "gate": row["gate"],
        "specialist": {"4096": {"prompt_tokens": 16, "completion_tokens": 400, "correct": True}},
    }
    with pytest.raises(KVCapacityError):
        simulate_cluster([(0.0, oversized)], (gate, tight_spec), AlwaysSpecialistPolicy(4096))


def test_serial_prefill_stall_and_decline_fallback_accounting() -> None:
    gate, _ = _sim_tiers()
    spec = TierPhysics("specialist", 0.10, 2000.0, 0.05, 1000.0, 0.0, 16, 4, StepLaw(0.01, 0.0))
    long_prompt_row = {
        "id": "r",
        "domain": "math",
        "gate": {"0": {"prompt_tokens": 32, "completion_tokens": 16, "correct": False, "parse_status": "valid", "low_decile_confidence": 0.2}},
        "specialist": {"4096": {"prompt_tokens": 800, "completion_tokens": 200, "correct": True}},
    }
    # Arrival 0 is decoding when Arrival 1 enters with an 800-token cold prefill (0.05 + 0.8 = 0.85s).
    events = [(0.0, long_prompt_row), (1.0, long_prompt_row)]
    reqs_stall, _ = simulate_cluster(events, (gate, spec), AlwaysSpecialistPolicy(4096), serial_prefill_stall=True)
    reqs_nostall, _ = simulate_cluster(events, (gate, spec), AlwaysSpecialistPolicy(4096), serial_prefill_stall=False)
    assert reqs_stall[0].completed > reqs_nostall[0].completed + 0.80

    # Explicit `decline` completes immediately at delay=0 with quality=fallback_value and net_value=0.
    class _DeclineAll:
        name = "decline-all"

        def decide(self, question: object, snapshot: ClusterSnapshot) -> Decision:
            del question, snapshot
            return Decision.decline()

        def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
            del snapshot

    declined_reqs, _ = simulate_cluster(events, (gate, spec), _DeclineAll(), fallback_value=0.25, delay_cost=0.05)
    assert all(r.declined and r.delay == 0.0 and r.quality == 0.25 and r.net_value == 0.0 for r in declined_reqs)


def test_nonstationary_burst_response_and_multi_replica_sqrt_n_scaling() -> None:
    gate, spec = _sim_tiers(spec_pool_mib=900.0)
    raw_rows, paired = _paired_workload()
    summary = summarize_panel(raw_rows, partition="domain", tiers=(gate, spec))
    inst = build_instance(summary, (gate, spec), delay_cost=0.03, fallback_value=0.10)

    # 1. Non-stationary burst schedule: calm -> 5x traffic spike -> calm recovery.
    burst_events = nonstationary_events(
        paired,
        schedule=[(30.0, 0.4), (25.0, 3.2), (30.0, 0.4)],
        seed=7,
    )
    assert len(burst_events) > 50
    pd_reqs, pd_tel = simulate_cluster(
        burst_events,
        (gate, spec),
        PrimalDualPolicy(inst, replicas=1, v_scale=1.5, warm_start_load=None),
        delay_cost=0.03,
        fallback_value=0.10,
    )
    cas_reqs, cas_tel = simulate_cluster(
        burst_events,
        (gate, spec),
        StaticCascadePolicy(inst, gate_cap=0, specialist_cap=4096),
        delay_cost=0.03,
        fallback_value=0.10,
    )
    pd_sum = summarize_simulation(pd_reqs, pd_tel, sla_seconds=12.0)
    cas_sum = summarize_simulation(cas_reqs, cas_tel, sla_seconds=12.0)
    # Closed-loop Primal-Dual protects tail latency and net delay-penalized welfare during the 5x burst.
    assert pd_sum["p95_delay_seconds"] < cas_sum["p95_delay_seconds"]
    assert pd_sum["mean_net_value"] > cas_sum["mean_net_value"]
    assert pd_sum["cvar95_delay_seconds"] >= pd_sum["p95_delay_seconds"]

    # 2. Multi-replica scaling across replicas n in {1, 4}: per-replica welfare approaches fluid V*(rho)
    # and scaled optimality gap (n V* - W_n) / sqrt(n) stays bounded.
    inst_zero_delay = build_instance(summary, (gate, spec), bound_mode=True)
    rho = 1.2
    v_star = solve(inst_zero_delay, rho).value
    scaled_gaps = []
    for n_rep in (1, 4):
        ev = poisson_events(paired, rate=n_rep * rho, count=160 * n_rep, seed=42)
        tp = TwoPriceIndexPolicy(inst_zero_delay, load=rho, replicas=n_rep, z=0.6)
        r_out, t_out = simulate_cluster(ev, (gate, spec), tp, replicas=n_rep, serial_prefill_stall=False)
        rep = summarize_simulation(r_out, t_out, warmup_fraction=0.15, fluid_bound_per_replica=v_star)
        scaled_gaps.append(rep["scaled_gap_over_sqrt_n"])
        assert rep["mean_ttft_seconds"] > 0.0
        assert rep["mean_tpot_seconds"] > 0.0

    assert all(math.isfinite(g) and g < 2.0 * v_star for g in scaled_gaps)
    ci = batch_means_ci([float((i * 7) % 11) for i in range(100)], blocks=10)
    assert ci["low"] < ci["mean"] < ci["high"]
