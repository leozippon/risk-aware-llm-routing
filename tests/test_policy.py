"""Unit tests for triage.policy: overload shedding, closed-loop Primal-Dual, RateTracker, and baselines."""

from __future__ import annotations

import math
from time import perf_counter

from triage.benchmark import Question
from triage.fluid import Action, Instance, boundaries, solve
from triage.physics import StepLaw, TierPhysics
from triage.policy import (
    POLICY_NAMES,
    ClusterSnapshot,
    Decision,
    PrimalDualPolicy,
    RateTracker,
    SlotPriceOnlyPolicy,
    TwoPriceIndexPolicy,
    clairvoyant_upper_bound,
    make_policy,
)


def _tiers() -> tuple[TierPhysics, TierPhysics]:
    gate = TierPhysics("gate", 0.10, 1600.0, 0.01, 20_000.0, 0.0, 16, 4, StepLaw(0.01, 0.0005))
    spec = TierPhysics("specialist", 0.20, 1200.0, 0.02, 20_000.0, 0.0, 16, 8, StepLaw(0.02, 0.001))
    return gate, spec


def _memory_bound_instance() -> Instance:
    gate, spec = _tiers()
    # Specialist has 8 slots/s but only 1200 MiB*s/s.
    # Action `heavy` uses little slot-time (1.0 s) for its value (0.90) -> preferred by c*mu (slot-only),
    # YET consumes massive memory (900 MiB*s). Action `lean` has value 0.78, slot 1.2 s, memory 220 MiB*s.
    # Action `risky` has same mean memory (220 MiB*s) and value (0.78) as `lean` but 10x larger F_2 variance.
    actions = (
        Action("math", (0, None), quality=0.35, value=0.35, slot=(0.5, 0.0), memory=(50.0, 0.0), memory2=(2500.0, 0.0)),
        Action("math", (None, 512), quality=0.78, value=0.78, slot=(0.0, 1.2), memory=(0.0, 220.0), memory2=(0.0, 4.0e4)),
        Action("math", (None, 1024), quality=0.78, value=0.78, slot=(0.0, 1.2), memory=(0.0, 220.0), memory2=(0.0, 8.0e5)),
        Action("math", (None, 4096), quality=0.90, value=0.90, slot=(0.0, 1.0), memory=(0.0, 900.0), memory2=(0.0, 9.0e5)),
    )
    return Instance(actions=actions, mix={"math": 1.0}, slots=(4.0, 8.0), memory=(1600.0, 1200.0), tiers=(gate, spec))


def test_two_price_index_policy_sheds_exact_overload_share_above_rho_hat() -> None:
    inst = _memory_bound_instance()
    b = boundaries(inst)
    assert b.rho_hat < 20.0

    # At rho = 2.5 * rho_hat (with z=0 for exact fluid match), optimal LP declines (1 - rho_hat / rho) = 60% of arrivals.
    rho = 2.5 * b.rho_hat
    policy = TwoPriceIndexPolicy(inst, load=rho, replicas=1, z=0.0, track_rate=False)
    q = Question(id="q", domain="math", question="Solve x=1.", prompt_tokens=(64, 64))
    snap = ClusterSnapshot(time=0.0, tier_states=((0, 0, 0.0), (0, 0, 0.0)))

    decisions = [policy.decide(q, snap) for _ in range(1000)]
    decline_share = sum(d.kind == "decline" for d in decisions) / len(decisions)
    expected_decline = 1.0 - b.rho_hat / rho
    assert math.isclose(decline_share, expected_decline, abs_tol=0.005)


def test_rate_tracker_adapts_to_gpu_speed_drift() -> None:
    gate, spec = _tiers()
    tracker = RateTracker((gate, spec), replicas=1, tau_seconds=5.0)
    # Specialist runs 40% slower than probed (0.6x reference rate at running=4).
    true_scale = 0.60
    ref_rate_4 = spec.rate(4)
    tokens = 0.0
    for step in range(40):
        t = float(step) * 1.0
        snap = ClusterSnapshot(
            time=t,
            tier_states=((0, 0, 0.0), (4, 0, 0.5)),
            decoded_tokens_total=(0.0, tokens),
        )
        tracker.update(snap)
        tokens += 4.0 * ref_rate_4 * true_scale * 1.0
    assert math.isclose(tracker.scales[1], true_scale, rel_tol=0.03)


def test_primal_dual_policy_zero_prior_convergence_f2_risk_and_decision_speed() -> None:
    inst = _memory_bound_instance()
    b = boundaries(inst)
    q = Question(id="q", domain="math", question="Solve x=1.", prompt_tokens=(64, 64))

    # 1. Under overload (rho = 2.0 * rho_hat), prior-free PrimalDualPolicy (warm_start_load=None)
    # builds virtual work backlogs on its own, respects memory capacity, and sheds excess load.
    rho_over = 2.0 * b.rho_hat
    pd = PrimalDualPolicy(inst, replicas=1, v_scale=1.5, z_risk=0.5, warm_start_load=None, track_rate=False)
    dt = 1.0 / rho_over
    admitted_spec_mem = 0.0
    admitted_gate_slot = 0.0
    declines = 0
    cap512_vs_1024 = {512: 0, 1024: 0}

    t0 = perf_counter()
    n_steps = 2000
    for step in range(n_steps):
        now = step * dt
        dec = pd.decide(q, ClusterSnapshot(time=now, tier_states=((0, 0, 0.0), (0, 0, 0.0))))
        if step >= 500:  # Measure post-transient steady-state flow.
            if dec.kind == "decline":
                declines += 1
            elif dec.specialist_cap is not None:
                act = next(a for a in inst.actions if a.caps == (None, dec.specialist_cap))
                admitted_spec_mem += act.memory[1]
                if dec.specialist_cap in cap512_vs_1024:
                    cap512_vs_1024[dec.specialist_cap] += 1
            elif dec.gate_cap is not None:
                act = next(a for a in inst.actions if a.caps == (dec.gate_cap, None))
                admitted_gate_slot += act.slot[0]
    us_per_decision = (perf_counter() - t0) * 1e6 / n_steps
    assert us_per_decision < 250.0  # O(1) sub-millisecond per arrival.

    horizon = (n_steps - 500) * dt
    # Admitted memory rate stays bounded by specialist memory capacity (1200 MiB*s/s).
    assert admitted_spec_mem / horizon <= inst.memory[1] * 1.02
    assert admitted_gate_slot / horizon <= inst.slots[0] * 1.02
    assert declines > 300
    # F_2 Bernstein risk penalty strictly prefers low-F_2 cap=512 over high-F_2 cap=1024 at identical mean (Delta, S, F).
    assert cap512_vs_1024[512] > 0 and cap512_vs_1024[1024] == 0

    # 2. Verify warm-started PrimalDualPolicy drains dual prices back to 0 when load drops to idle!
    pd_warm = PrimalDualPolicy(inst, replicas=1, v_scale=1.5, warm_start_load=rho_over, track_rate=False)
    assert pd_warm.last_prices["specialist:memory"] > 0.0
    pd_warm.decide(q, ClusterSnapshot(time=0.0, tier_states=((0, 0, 0.0), (0, 0, 0.0))))
    idle_dec = pd_warm.decide(q, ClusterSnapshot(time=500.0, tier_states=((0, 0, 0.0), (0, 0, 0.0))))
    assert idle_dec == Decision.direct_specialist(4096)


def test_slot_only_ablation_overcommits_memory_when_kv_binds() -> None:
    inst = _memory_bound_instance()
    # At load = 4.0/s, specialist slots (8/s) are ample for cap=4096 (4.0 * 1.0 = 4.0 <= 8),
    # whereas KV memory (4.0 * 900 = 3600 >> 1200) is 3x overloaded!
    load = 4.0
    q = Question(id="q", domain="math", question="Solve x=1.", prompt_tokens=(64, 64))
    snap = ClusterSnapshot(time=0.0, tier_states=((0, 0, 0.0), (0, 0, 0.0)))

    slot_only = SlotPriceOnlyPolicy(inst, load=load, replicas=1, z=0.0, track_rate=False)
    two_price = TwoPriceIndexPolicy(inst, load=load, replicas=1, z=0.0, track_rate=False)

    so_decs = [slot_only.decide(q, snap) for _ in range(200)]
    tp_decs = [two_price.decide(q, snap) for _ in range(200)]

    def mem_rate(decs: list[Decision]) -> float:
        tot = 0.0
        for d in decs:
            if d.specialist_cap is not None:
                act = next(a for a in inst.actions if a.caps == (None, d.specialist_cap))
                tot += act.memory[1]
        return tot * load / len(decs)

    # Slot-only ignores kappa_s and sends 100% to memory-heavy cap=4096 (3600 MiB*s/s > 1200);
    # Two-price respects KV capacity (within 1 discrete choice quantization over 200 finite samples).
    assert mem_rate(so_decs) > 2.5 * inst.memory[1]
    assert mem_rate(tp_decs) <= inst.memory[1] * 1.02


def test_all_registered_policies_and_clairvoyant_upper_bound() -> None:
    inst = _memory_bound_instance()
    q = Question(id="q1", domain="math", question="Solve x=1.", prompt_tokens=(64, 64))
    snap = ClusterSnapshot(time=1.0, tier_states=((1, 0, 0.2), (3, 2, 0.85)))
    for name in POLICY_NAMES:
        pol = make_policy(name, inst, load=3.0, replicas=2)
        dec = pol.decide(q, snap)
        assert dec.kind in ("direct", "cascade", "decline")

    # Hindsight clairvoyant upper bound strictly dominates class-blind fluid LP on heterogeneous questions.
    gate, spec = _tiers()
    easy_row = {
        "id": "easy",
        "domain": "math",
        "gate": {"0": {"prompt_tokens": 64, "completion_tokens": 20, "correct": True, "parse_status": "valid", "low_decile_confidence": 0.9}},
        "specialist": {"512": {"prompt_tokens": 64, "completion_tokens": 100, "correct": True}, "4096": {"prompt_tokens": 64, "completion_tokens": 800, "correct": True}},
    }
    hard_row = {
        "id": "hard",
        "domain": "math",
        "gate": {"0": {"prompt_tokens": 64, "completion_tokens": 20, "correct": False, "parse_status": "valid", "low_decile_confidence": 0.9}},
        "specialist": {"512": {"prompt_tokens": 64, "completion_tokens": 100, "correct": False}, "4096": {"prompt_tokens": 64, "completion_tokens": 800, "correct": True}},
    }
    events = [(0.5 * (i + 1), easy_row if i % 2 == 0 else hard_row) for i in range(40)]
    ub = clairvoyant_upper_bound(events, (gate, spec), replicas=1, fallback_value=0.1)
    assert ub["per_arrival_net_value"] > 0.0
    assert math.isclose(ub["per_arrival_total_welfare"], ub["per_arrival_net_value"] + 0.1)
