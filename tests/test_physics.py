"""Unit and physical invariant tests for triage.physics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from triage.physics import (
    DEFAULT_PREFILL_RATE,
    GATE,
    MIB,
    SPECIALIST,
    Incompatible,
    StepLaw,
    TierPhysics,
    VisitMoments,
    attention_page,
    capacity_physics,
    constrained_bytes,
    decode_window,
    fit_growth,
    fit_rates,
    pool_geometry,
    pressure_summary,
    probe_lengths,
    summarize_scheduler_events,
    tiers_from_probe,
)


def _sample_probe(slots: int = 8) -> dict:
    return {
        "compatible": True,
        "tiers": {
            "gate": {
                "gamma_mib_per_token": 0.109375,
                "capacity_mib": 2023.0,
                "setup_seconds": 0.018,
                "setup_ttft_32_prompt_seconds": 0.018,
                "fixed_mib_per_sequence": 0.0,
                "block_tokens": 16,
                "max_num_seqs": slots,
                "measured_rates": {"1": 140.0, "2": 135.0, "4": 126.0, "8": 112.0},
            },
            "specialist": {
                "gamma_mib_per_token": 0.140625,
                "capacity_mib": 2601.0,
                "setup_seconds": 0.021,
                "setup_ttft_32_prompt_seconds": 0.021,
                "fixed_mib_per_sequence": 0.0,
                "block_tokens": 16,
                "max_num_seqs": slots,
                "measured_rates": {"1": 62.0, "2": 58.0, "4": 52.0, "8": 44.0},
            },
        },
    }


def _sample_capacity_aggregate(step: float = 0.014, slope: float = 0.0011, u: float = 0.94) -> dict:
    cells = []
    for n, binding, kv in ((1, "slots", 0.35), (2, "slots", 0.55), (4, "memory", u - 0.01), (8, "memory", u + 0.01)):
        rate = 1.0 / (step + slope * n)
        cells.append(
            {
                "summary": {
                    "binding": binding,
                    "mean_kv_fraction": kv,
                    "stream_rate_by_running": {
                        str(n): {"seconds": 30.0, "tokens_per_stream_second": rate},
                    },
                }
            }
        )
    return {"complete": True, "cells": cells}


def test_step_law_concavity_and_elasticity() -> None:
    law = StepLaw(step=0.014, slope=0.0012)
    assert law(1.0) > law(4.0) > law(16.0)
    # Total throughput N r(N) is strictly increasing and concave in N.
    g1, g4, g7 = law.throughput(1.0), law.throughput(4.0), law.throughput(7.0)
    assert g1 < g4 < g7
    assert g4 > 0.5 * (g1 + g7)
    # Elasticity e(N) = step / (step + slope * N) decreases with concurrency in (0, 1].
    assert 0.0 < law.elasticity(16.0) < law.elasticity(4.0) < law.elasticity(1.0) <= 1.0
    with pytest.raises(ValueError):
        StepLaw(step=0.0, slope=0.001)
    with pytest.raises(ValueError):
        law(0.0)


def test_capacity_physics_recovers_step_law_and_memory_factor() -> None:
    agg = _sample_capacity_aggregate(step=0.015, slope=0.00125, u=0.935)
    law, u = capacity_physics(agg)
    assert math.isclose(law.step, 0.015, rel_tol=1e-9)
    assert math.isclose(law.slope, 0.00125, rel_tol=1e-9)
    assert math.isclose(u, 0.935, rel_tol=1e-9)

    with pytest.raises(ValueError):
        capacity_physics({"complete": False, "cells": agg["cells"]})


def test_tier_physics_high_concurrency_paging_and_prefill() -> None:
    probe = _sample_probe(slots=8)
    agg = _sample_capacity_aggregate(step=0.014, slope=0.001, u=0.94)
    # High concurrency > 8 (e.g., 64 slots) is supported without artificial cap guards.
    gate, spec = tiers_from_probe(probe, capacity_aggregate=agg, gate_slots=32, specialist_slots=64)
    assert gate.max_num_seqs == 32
    assert spec.max_num_seqs == 64
    assert isinstance(spec.rate_law, StepLaw)
    assert math.isclose(spec.effective_memory_mib(bound_mode=True), 2601.0)
    assert math.isclose(spec.effective_memory_mib(bound_mode=False), 2601.0 * 0.94)

    # 16-token KV page ceiling rounding: 1..16 tokens allocate 1 page, 17 tokens allocate 2 pages.
    one_page = spec.gamma * 16
    assert spec.reserved_mib(0, 0) == 0.0
    assert math.isclose(spec.reserved_mib(1, 0), one_page)
    assert math.isclose(spec.reserved_mib(16, 0), one_page)
    assert math.isclose(spec.reserved_mib(16, 1), 2.0 * one_page)

    # Probed 32-token TTFT stays exact while longer prompts add p / r_pre.
    assert math.isclose(spec.prefill_seconds(32), 0.021, rel_tol=1e-9)
    assert math.isclose(
        spec.prefill_seconds(1032) - spec.prefill_seconds(32),
        1000.0 / DEFAULT_PREFILL_RATE,
        rel_tol=1e-9,
    )
    assert math.isclose(spec.rate(16, speed_scale=0.6), 0.6 * spec.rate(16))


def test_visit_moments_preserves_prompt_output_cross_moment_and_prefill_stall() -> None:
    tier = TierPhysics(
        name="specialist",
        gamma=0.25,
        capacity_mib=2048.0,
        setup_seconds=0.01,
        prefill_rate=10_000.0,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=8,
        rate_law=StepLaw(0.02, 0.001),
    )
    # Positively correlated (p, Z) vs negatively correlated (p, Z) with identical marginals.
    prompts = [16, 1600]
    outputs_pos = [100, 1000]
    outputs_neg = [1000, 100]

    vm_pos = VisitMoments.from_observations(tier, prompts, outputs_pos)
    vm_neg = VisitMoments.from_observations(tier, prompts, outputs_neg)
    assert math.isclose(vm_pos.alpha0, vm_neg.alpha0)
    assert vm_pos.mean_pz > vm_neg.mean_pz
    assert vm_pos.alpha1 > vm_neg.alpha1
    assert vm_pos.alpha2 > vm_neg.alpha2

    s1, f1, f2_1 = vm_pos.footprints(rate=50.0, stall_concurrency=1.0)
    s8, f8, f2_8 = vm_pos.footprints(rate=50.0, stall_concurrency=8.0)
    # Serial prefill stall adds (N - 1) * tau_pre to cluster slot-seconds and resident KV space-time.
    assert math.isclose(s8 - s1, 7.0 * vm_pos.tau_pre, rel_tol=1e-12)
    assert f8 > f1
    assert f2_8 > f2_1


def test_probe_geometry_growth_rates_and_scheduler_events(tmp_path: Path) -> None:
    pool = pool_geometry(
        total=101,
        idle_free=100,
        tensors=[101 * 2 * MIB],
        groups=[{"kind": "full_attention", "block_tokens": 16}],
    )
    assert attention_page(pool) == 16
    assert constrained_bytes(pool, [12, 12]) == (1 + 24) * 2 * MIB

    # Build synthetic singleton growth waves matching page-rounded allocation.
    context = 256
    waves = []
    for p in probe_lengths(16, context):
        for _ in range(2):
            rows = []
            for x in range(p, context + 1):
                pages = math.ceil(x / 16)
                rows.append(
                    {
                        "running": 1,
                        "waiting": 0,
                        "denials": 0,
                        "preemptions": 0,
                        "used": pages,
                        "seq": [(x, 1, [pages])],
                    }
                )
            waves.append((p, rows))
    fitted = fit_growth(pool, waves, hybrid=False, context=context)
    assert math.isclose(fitted["gamma_mib_per_token"], 2.0 / 16.0, rel_tol=1e-9)
    assert math.isclose(fitted["capacity_mib"], 200.0, rel_tol=1e-9)

    # Decode window & rate interpolation.
    trace_rows = [
        {"t": i * 0.02, "running": b, "waiting": 0, "preemptions": 0, "denials": 0, "used": 20, "seq": [(64 + i, 1, [5])] * b}
        for i in range(25)
        for b in (1,)
    ]
    win1 = decode_window(trace_rows, 1)
    assert win1["intervals"] == 24
    win8 = {"intervals": 24, "seconds": 24 * 0.04, "max_running": 8}
    interp, measured = fit_rates({1: [win1, win1], 8: [win8, win8]}, batches=(1, 4, 8))
    assert math.isclose(measured[1], 50.0)
    assert math.isclose(measured[8], 25.0)
    assert 25.0 < interp["4"] < 50.0

    ps = pressure_summary(trace_rows, pool)
    assert ps["observed_allocator_contention"] is False

    # Sparse scheduler event stream summarization.
    ev_file = tmp_path / "events.jsonl"
    ev_file.write_text(
        "\n".join(
            [
                json.dumps(pool),
                json.dumps([10.0, "deny"]),
                json.dumps([12.0, "preempt"]),
                json.dumps([14.5, "resume", 12.0]),
                json.dumps([18.0, "preempt"]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = summarize_scheduler_events(ev_file, 5.0, 20.0)
    assert summary["status"] == "observed"
    assert summary["allocation_denials"] == 1
    assert summary["preemptions"] == 2
    assert summary["unresumed_n"] == 1
    assert math.isclose(summary["preemption_blocked"]["sum_seconds"], 2.5)

    with pytest.raises(Incompatible):
        pool_geometry(10, 8, [100], [{"kind": "full_attention", "block_tokens": 16}])
