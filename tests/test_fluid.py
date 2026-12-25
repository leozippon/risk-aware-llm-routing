"""Unit tests for triage.fluid: T2/T3/T4 phase structure, balance analysis, parametric load path, and Prop 9."""

from __future__ import annotations

import math

from triage.analysis import summarize_panel
from triage.fluid import (
    GATE,
    SPECIALIST,
    Action,
    Instance,
    balance_analysis,
    boundaries,
    build_instance,
    phase,
    phase_map,
    solve,
    solve_margined,
    trace_load_path,
)
from triage.physics import StepLaw, TierPhysics, VisitMoments


def _two_tier_physics(slope: float = 0.0012) -> tuple[TierPhysics, TierPhysics]:
    gate = TierPhysics(
        name="gate",
        gamma=0.10,
        capacity_mib=2000.0,
        setup_seconds=0.01,
        prefill_rate=20_000.0,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=8,
        rate_law=StepLaw(0.008, 0.0002),
    )
    spec = TierPhysics(
        name="specialist",
        gamma=0.20,
        capacity_mib=2400.0,
        setup_seconds=0.02,
        prefill_rate=20_000.0,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=8,
        rate_law=StepLaw(0.015, slope),
        memory_factor=0.95,
    )
    return gate, spec


def test_single_class_four_phase_structure_and_plateau_pinning() -> None:
    # Construct a clean single-class instance with interior balance cap and nonempty Phase III plateau.
    actions = (
        Action("all", (0, None), quality=0.45, value=0.45, slot=(0.25, 0.0), memory=(40.0, 0.0)),
        Action("all", (None, 0), quality=0.60, value=0.60, slot=(0.0, 1.0), memory=(0.0, 100.0)),
        Action("all", (None, 1024), quality=0.80, value=0.80, slot=(0.0, 2.0), memory=(0.0, 450.0)),
        Action("all", (None, 4096), quality=0.91, value=0.91, slot=(0.0, 4.0), memory=(0.0, 1600.0)),
        Action("all", (0, 1024), threshold=0.5, quality=0.82, value=0.82, slot=(0.25, 1.0), memory=(40.0, 225.0), referral_prob=0.5),
    )
    inst = Instance(actions=actions, mix={"all": 1.0}, slots=(8.0, 8.0), memory=(2000.0, 2400.0))
    b = boundaries(inst)
    assert 0.0 < b.rho_1 < b.rho_2 < b.rho_g < b.rho_hat
    assert phase(0.5 * b.rho_1, b) == "I"
    assert phase(0.5 * (b.rho_1 + b.rho_2), b) == "II"
    assert phase(0.5 * (b.rho_2 + b.rho_g), b) == "III"
    assert phase(0.5 * (b.rho_g + b.rho_hat), b) == "IV"
    assert phase(b.rho_hat + 1.0, b) == "saturated"

    # Strong duality check: primal objective equals sum of dual prices * capacities/demands.
    rho_mid = 0.5 * (b.rho_2 + b.rho_g)
    sol = solve(inst, rho_mid)
    dual_obj = (
        rho_mid * sol.prices["demand:all"]
        + 8.0 * sol.prices["gate:slots"]
        + 2000.0 * sol.prices["gate:memory"]
        + 8.0 * sol.prices["specialist:slots"]
        + 2400.0 * sol.prices["specialist:memory"]
    )
    assert math.isclose(sol.value, dual_obj, rel_tol=1e-9)


def test_balance_analysis_fixes_bound_mode_rate_mismatch_and_uce_diagnostics() -> None:
    # Compare two specialist tiers with identical r(8) = 40 tok/s, zero prefill stall, and memory_factor=1.0,
    # where one has constant decode rate (r(1)=40) and the other has steep batch degradation (r(1)=100).
    # In `--bound` mode, evaluating S_b and F_b at common balance rate r(b) keeps balance_cap and k/f invariant!
    spec_const = TierPhysics("specialist", 0.25, 1600.0, 0.0, math.inf, 0.0, 16, 8, StepLaw(0.025, 0.0))
    spec_sloped = TierPhysics("specialist", 0.25, 1600.0, 0.0, math.inf, 0.0, 16, 8, StepLaw(0.005, 0.0025))
    assert math.isclose(spec_const.rate(8), spec_sloped.rate(8))
    assert spec_sloped.rate(1) > 2.0 * spec_const.rate(1)

    gate = TierPhysics("gate", 0.1, 1000.0, 0.0, math.inf, 0.0, 16, 8, StepLaw(0.01, 0.0))

    def make_inst(spec: TierPhysics, bound_mode: bool, qualities: tuple[float, float, float]) -> Instance:
        acts = []
        for cap, z, q in zip((0, 1024, 4096), (120, 600, 1800), qualities, strict=True):
            vm = VisitMoments.from_observations(spec, [128], [z])
            s_full, f_full, _ = vm.footprints(spec.rate(8), stall_concurrency=1.0)
            s_1, f_1, f2_1 = vm.footprints(spec.rate(1), stall_concurrency=1.0)
            acts.append(
                Action(
                    cls="math",
                    caps=(None, cap),
                    quality=q,
                    value=q,
                    slot=(0.0, s_full),
                    memory=(0.0, f_1 if bound_mode else f_full),
                    memory2=(0.0, f2_1),
                    primitives=(None, vm),
                )
            )
        return Instance(tuple(acts), {"math": 1.0}, (8.0, 8.0), (1000.0, 1600.0), tiers=(gate, spec), bound_mode=bound_mode)

    bal_const = balance_analysis(make_inst(spec_const, True, (0.40, 0.72, 0.90)), "math", {"gate": 0.25})
    bal_sloped = balance_analysis(make_inst(spec_sloped, True, (0.40, 0.72, 0.90)), "math", {"gate": 0.25})
    assert bal_const["interior"] is True and bal_sloped["interior"] is True
    assert math.isclose(bal_const["balance_cap"], bal_sloped["balance_cap"], rel_tol=1e-12)
    assert math.isclose(bal_const["k_over_f"], bal_sloped["k_over_f"], rel_tol=1e-12)
    assert bal_sloped["k_over_f"] > 1.5

    # In prediction mode (bound_mode=False), batch throughput elasticity < 1 narrows eps_f_effective < eps_f.
    bal_pred = balance_analysis(make_inst(spec_sloped, False, (0.40, 0.72, 0.90)), "math", {"gate": 0.25})
    assert 0.0 < bal_pred["batch_throughput_elasticity"] < 1.0
    assert bal_pred["eps_s"] < bal_pred["eps_f_effective"] < bal_pred["eps_f"]

    # Non-concave S-shaped curve: knot 1024 sits below the (0, 4096) UCE chord.
    bal_s_curve = balance_analysis(make_inst(spec_const, True, (0.40, 0.42, 0.92)), "math", {"gate": 0.25})
    assert bal_s_curve["concave_in_slot_time"] is False
    assert bal_s_curve["locally_convex_at_balance"] is True
    assert bal_s_curve["uce_caps"] == [0, 4096]
    assert bal_s_curve["uce_bridge"] == [0, 4096]


def test_trace_load_path_exact_piecewise_concavity_and_multiclass_transitions() -> None:
    # Two-class instance where Class A saturates specialist early while Class B shifts across cascades.
    actions = (
        Action("A", (0, None), quality=0.30, value=0.30, slot=(0.2, 0.0), memory=(30.0, 0.0)),
        Action("A", (None, 4096), quality=0.95, value=0.95, slot=(0.0, 3.0), memory=(0.0, 900.0)),
        Action("A", (0, 1024), threshold=0.5, quality=0.85, value=0.85, slot=(0.2, 0.8), memory=(30.0, 180.0), referral_prob=0.5),
        Action("B", (0, None), quality=0.70, value=0.70, slot=(0.2, 0.0), memory=(30.0, 0.0)),
        Action("B", (None, 1024), quality=0.82, value=0.82, slot=(0.0, 1.2), memory=(0.0, 260.0)),
    )
    inst = Instance(actions=actions, mix={"A": 0.5, "B": 0.5}, slots=(8.0, 8.0), memory=(2000.0, 2400.0))
    segs = trace_load_path(inst)
    assert len(segs) >= 3
    assert segs[0].rho_low == 0.0
    assert math.isclose(segs[-1].rho_high, boundaries(inst).rho_hat, rel_tol=1e-7)

    # Check exact continuity, decreasing marginal value slopes, and exact agreement with solve() on interior points.
    slopes = []
    for seg in segs:
        mid = 0.5 * (seg.rho_low + seg.rho_high)
        interp_val = 0.5 * (seg.sol_low.value + seg.sol_high.value)
        exact_mid = solve(inst, mid)
        assert math.isclose(interp_val, exact_mid.value, rel_tol=1e-6, abs_tol=1e-7)
        slopes.append((seg.sol_high.value - seg.sol_low.value) / (seg.rho_high - seg.rho_low))
    assert all(s1 >= s2 - 1e-6 for s1, s2 in zip(slopes, slopes[1:]))


def test_solve_margined_clamps_small_replica_capacities_and_uses_f2() -> None:
    actions = (
        Action("all", (0, None), quality=0.5, value=0.5, slot=(0.4, 0.0), memory=(60.0, 0.0), memory2=(3600.0, 0.0)),
        Action("all", (None, 4096), quality=0.9, value=0.9, slot=(0.0, 2.5), memory=(0.0, 1100.0), memory2=(0.0, 1.1e6)),
    )
    inst = Instance(actions=actions, mix={"all": 1.0}, slots=(4.0, 4.0), memory=(1200.0, 1500.0))

    # Even extreme z on replicas=1 or 2 never raises LP infeasibility because capacities clamp cleanly at 0.0.
    extreme = solve_margined(inst, load=5.0, z=25.0, replicas=1, conservative_sigma=True)
    assert extreme.value == 0.0
    assert math.isclose(extreme.decline_rates["all"], 5.0)

    # Data-driven T5(b) F_2 margin preserves strictly more welfare than worst-case conservative_sigma.
    f2_sol = solve_margined(inst, load=3.0, z=1.5, replicas=4, conservative_sigma=False)
    cons_sol = solve_margined(inst, load=3.0, z=1.5, replicas=4, conservative_sigma=True)
    unmargined = solve(inst, load=3.0)
    assert unmargined.value >= f2_sol.value >= cons_sol.value


def test_proposition_9_partition_refinement_monotonicity_and_fast_gate_default() -> None:
    gate, spec = _two_tier_physics()
    # Heterogeneous 3-domain panel where prompt length and domain strongly differentiate specialist gains.
    rows = []
    questions = {}
    templates = {
        "math": "Compute the exact rational integral of x^2.",
        "mc": "Pick the true statement:\n\nA. One\nB. Two\nC. Three\nD. Four",
        "code": "Read N from standard input and print N!.\nSample Input:\n4",
    }
    for d_idx, dom in enumerate(("math", "mc", "code")):
        for q_idx in range(10):
            qid = f"{dom}-{q_idx}"
            long_q = q_idx >= 5
            questions[qid] = templates[dom] + (" Additional specification details." * (8 if long_q else 0))
            p_tok = (360 if long_q else 110) + 10 * d_idx
            for cap in (0, 1024, 4096):
                # MC is easy on gate; math/code long questions gain heavily on specialist.
                g_corr = (dom == "mc" and q_idx >= 2) or (not long_q and q_idx >= 7)
                s_corr = True if (cap == 4096 and (dom != "code" or q_idx >= 2)) else (cap >= 1024 and not long_q)
                rows.append(
                    {
                        "id": qid,
                        "domain": dom,
                        "tier": "gate",
                        "cap": cap,
                        "prompt_tokens": p_tok,
                        "completion_tokens": 25 + cap // 3,
                        "parse_status": "valid",
                        "low_decile_confidence": 0.85 if g_corr else 0.30,
                        "correct": g_corr,
                    }
                )
                rows.append(
                    {
                        "id": qid,
                        "domain": dom,
                        "tier": "specialist",
                        "cap": cap,
                        "prompt_tokens": p_tok + 6,
                        "completion_tokens": (900 if long_q else 220) + cap // 2,
                        "parse_status": "valid",
                        "correct": s_corr,
                    }
                )

    instances = {}
    for scheme in ("blind", "geometry", "domain", "domain_length"):
        summary = summarize_panel(rows, questions=questions, partition=scheme, tiers=(gate, spec))
        instances[scheme] = build_instance(summary, (gate, spec))  # Default gate_max_cap=0 (Fast-Gate).

    # Fast-Gate default excludes gate caps > 0; unrestricted gate_max_cap=None includes them.
    assert all(a.caps[GATE] in (None, 0) for a in instances["domain"].actions)
    unrestricted = build_instance(
        summarize_panel(rows, questions=questions, partition="domain", tiers=(gate, spec)),
        (gate, spec),
        gate_max_cap=None,
    )
    assert any(a.caps[GATE] == 4096 for a in unrestricted.actions)

    # Proposition 9: refining the observable partition monotonically increases fluid optimal welfare at every load.
    for rho in (0.5, 2.0, 6.0, 15.0):
        v_blind = solve(instances["blind"], rho).value
        v_geom = solve(instances["geometry"], rho).value
        v_dom = solve(instances["domain"], rho).value
        v_dom_len = solve(instances["domain_length"], rho).value
        assert v_blind <= v_geom + 1e-9
        assert v_blind <= v_dom + 1e-9 <= v_dom_len + 1e-9

    pm = phase_map(instances["domain"], loads=[1.0, 4.0])
    assert len(pm["loads"]) == 2 and len(pm["segments"]) >= 1

    # Single-sequence KV pool feasibility guard: shrinking specialist pool below cap=4096's peak KV
    # automatically excludes cap=4096 server-wide while retaining feasible shallower caps.
    gate_small, spec_base = _two_tier_physics()
    tight_spec = TierPhysics(
        name="specialist",
        gamma=spec_base.gamma,
        capacity_mib=480.0,
        setup_seconds=spec_base.setup_seconds,
        prefill_rate=spec_base.prefill_rate,
        fixed_mib=0.0,
        block_tokens=16,
        max_num_seqs=16,
        rate_law=spec_base.rate_law,
        memory_factor=0.95,
    )
    tight_summary = summarize_panel(rows, questions=questions, partition="geometry", tiers=(gate_small, tight_spec))
    tight_inst = build_instance(tight_summary, (gate_small, tight_spec))
    assert all(a.caps[SPECIALIST] != 4096 for a in tight_inst.actions)
    assert any(a.caps[SPECIALIST] == 0 for a in tight_inst.actions)
