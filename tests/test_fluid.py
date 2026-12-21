"""Fluid program invariants on an instance with a closed-form answer, and the dev-run loader end to end."""

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from triage import fluid
from triage.fluid import GATE, SPECIALIST, Action, Instance

# One class. The gate has one slot, ample memory and one action worth 0.3 with S = 1. The specialist
# has b = 1 and mu = 1.5, cap 0 with (S, F) = (1, 1) worth 0.4 and cap 512 with (2, 4) worth 0.6, so
# f is 1 and 2 at the caps and the memory per slot, 1.5, lies between them. Against the gate the
# reduced values 0.1 and 0.3 rank cap 512 first per slot and cap 0 first per MiB, so the saturated
# specialist mixes both caps at rates 0.5 and 0.25, which fill both rows. Against decline cap 0
# ranks first on both and serves 1 per second on the slot row.
PINNED = Instance((Action("c", (0, None), .3, (1., 0.), (.5, 0.)), Action("c", (None, 0), .4, (0., 1.), (0., 1.)),
                   Action("c", (None, 512), .6, (0., 2.), (0., 4.))), {"c": 1.}, (1., 1.), (100., 1.5))


def t4(cascade_value: float, gate_slots: float) -> Instance:
    """The formulation's T4 example: gate, direct and cascade worth 1, 3 and the cascade value, with
    S_g = 1, S_dir = 2, pi S_cas = 0.5, one specialist slot and memory that never binds."""
    return Instance((Action("c", (0, None), 1., (1., 0.), (1., 0.)), Action("c", (None, 0), 3., (0., 2.), (0., 2.)),
                     Action("c", (0, 0), cascade_value, (1., .5), (1., .5))), {"c": 1.}, (gate_slots, 1.), (1e9, 1e9))


def dual_value(instance, solution, load):
    rows = {f"{fluid.TIERS[j]}:{kind}": instance.capacity(j, kind) for j in (GATE, SPECIALIST) for kind in fluid.KINDS}
    return (math.fsum(load * share * solution.prices[f"demand:{d}"] for d, share in instance.mix.items())
            + math.fsum(price * rows[name] for name, price in solution.prices.items() if name in rows))


def test_phases_plateau_and_saturation_match_the_closed_form():
    bounds = fluid.boundaries(PINNED)
    assert (bounds.rho_1, bounds.rho_2, bounds.rho_g, bounds.rho_hat) == pytest.approx((.375, .75, 1.75, 2.))
    assert [fluid.phase(x, bounds) for x in (.2, .5, 1., 1.9, 3.)] == ["I", "II", "III", "IV", "saturated"]
    for load in (.75, 1., 1.5, 1.75):  # Proposition 10(d): the specialist's plan does not move on the plateau.
        solution = fluid.solve(PINNED, load)
        assert solution.rates == pytest.approx((load - .75, .5, .25))
        assert solution.value == pytest.approx(.3 * load + .125)
        assert {"specialist:slots", "specialist:memory"} <= set(solution.binding)
    assert fluid.solve(PINNED, 1.).prices["demand:c"] == pytest.approx(.3)  # The gate is the marginal server.
    for load in (2., 5., 50.):  # T2: past rho_hat the saturated plan is optimal and V* stops growing.
        solution = fluid.solve(PINNED, load)
        assert solution.rates == pytest.approx((1., 1., 0.)) and solution.value == pytest.approx(.7)
    # T3: the band holds against the gate and fails against decline, and the plateau's two-cap mix
    # reproduces the balance cap, where f equals the memory per slot.
    test = fluid.balance(PINNED, "c", {"gate": .3, "decline": 0.})
    assert test["balance_cap"] == pytest.approx(512 * (2 ** (1 / 3) - 1)) and test["interior"]
    assert test["k_over_f"] == pytest.approx(2.)
    assert test["alternatives"]["gate"]["eps_delta"] / test["eps_s"] == pytest.approx(1.6)
    assert test["alternatives"]["gate"]["in_band"] and not test["alternatives"]["decline"]["in_band"]
    assert fluid.equivalent_cap(PINNED, bounds.plateau, "c", SPECIALIST) == pytest.approx(test["balance_cap"])
    assert fluid.equivalent_cap(PINNED, bounds.saturated, "c", SPECIALIST) == 0.


@pytest.mark.parametrize("load", [.1, .375, .6, 1., 1.9, 4.])
def test_value_bounds_a_feasible_policy_and_equals_the_dual(load):
    solution = fluid.solve(PINNED, load)
    gate = min(load, 1.)  # Gate first, then specialist cap 0 on what remains, within one slot each.
    assert solution.value >= .3 * gate + .4 * min(load - gate, 1.) - 1e-12
    assert solution.value <= .6 * load + 1e-12
    assert solution.value == pytest.approx(dual_value(PINNED, solution, load))


@pytest.mark.parametrize("cascade_value, gate_slots, shares", [
    (2.5, 100., {.4: 0., 1.: 2 / 3, 2.: 1., 4.: .5}),  # I to III: the share rises to 1 at rho_2 = 2, then falls as 2/rho.
    (2.5, 1., {1.: 2 / 3, 1.25: .8, 2.: .5}),  # The gate fills at rho_g = 1.25 inside phase II.
    (1.6, 3., {3.: 2 / 3, 3.25: 1 / 3.25, 3.5: 0., 5.: 0.}),  # (iii) fails: direct service displaces referrals.
])
def test_cascade_share_rises_and_falls_as_t4_states(cascade_value, gate_slots, shares):
    instance = t4(cascade_value, gate_slots)
    for load, share in shares.items():
        solution = fluid.solve(instance, load)
        assert fluid.cascade_rate(instance, solution, "c") / load == pytest.approx(share, abs=1e-9)
        assert solution.value == pytest.approx(dual_value(instance, solution, load))
    bounds = fluid.boundaries(instance)
    assert (bounds.rho_1, bounds.rho_2) == pytest.approx((.5, 2.))
    assert (bounds.rho_2 <= bounds.rho_g) == (gate_slots >= 2)  # Phase III exists only if y_g >= rho_2 Lambda.


def write_run(directory: Path, split="dev", accuracy=(.5, .7, .6), second=3000., passed=False, cascades=True):
    caps = ("0", "512", "2048")
    cell = lambda scale: {  # noqa: E731
        "accuracy": {c: {"n": 20, "mean": a} for c, a in zip(caps, accuracy)},
        "moments": {c: {"E[Z]": 50. * scale * (i + 1), "E[Z^2]": second * (scale * (i + 1)) ** 2,
                        "E[prompt_tokens]": 100.} for i, c in enumerate(caps)}}
    directory.mkdir()
    (directory / "plan.json").write_text(json.dumps(
        {"study": "stage2-collect", "split": split, "questions_per_domain": {"math": 30, "code": 20}}))
    analysis = {"gate_check": {"passed": passed},
                "tiers": {tier: {d: cell(scale) for d in ("math", "code")} for tier, scale in (("gate", 1), ("specialist", 2))}}
    if cascades:  # Every pair refers half the questions, gains 0.2 and decodes E[Z | I] = 200, E[Z^2 | I] = 50,000.
        given = {"E[Z]": 200., "E[Z^2]": 50000., "E[prompt_tokens]": 100.}
        pairs = {c: {"referral_gain": {"mean": .2}, "moments_given_I": given} for c in caps}
        analysis["cascades"] = {d: {c: {"P[I]": .5, "specialist": pairs} for c in caps} for d in ("math", "code")}
    (directory / "analysis.json").write_text(json.dumps(analysis))
    probe = {"max_num_seqs": 8, "measured_rates": {"1": 10., "8": 10.}, "gamma_mib_per_token": .125,
             "capacity_mib": 2000., "setup_seconds": .5, "fixed_mib_per_sequence": 0., "block_tokens": 16}
    (directory / "physics.json").write_text(json.dumps({"compatible": True, "tiers": {"gate": probe, "specialist": probe}}))
    (directory / "capacity.json").write_text(json.dumps(capacity_aggregate(.1, .01)))
    return directory


def capacity_aggregate(step: float, slope: float, complete: bool = True) -> dict:
    """Two cells whose rates follow 1/(step + slope N) exactly; memory binds in the first, at 90% of the pool."""
    rates = lambda counts: {str(n): {"seconds": 10. * n, "tokens_per_stream_second": 1 / (step + slope * n)}  # noqa: E731
                            for n in counts}
    return {"complete": complete, "cells": [
        {"summary": {"binding": "memory", "mean_kv_fraction": .9, "stream_rate_by_running": rates((1, 2, 3))}},
        {"summary": {"binding": "slots", "mean_kv_fraction": .5, "stream_rate_by_running": rates((8, 16))}}]}


def read(directory: Path):
    return [json.loads((directory / name).read_text()) for name in ("analysis.json", "plan.json", "physics.json")]


def build(analysis, plan, physics, specialist=None, **settings):
    """The program on both test domains, both tiers at the probe's rates unless a specialist rate is given."""
    tiers = fluid.physics_tiers(physics)
    rates = (fluid.probe_rate(tiers[GATE]), specialist or fluid.probe_rate(tiers[SPECIALIST]))
    return fluid.build(analysis, plan, tiers, rates, ["math", "code"], **settings)


def test_dev_run_builds_the_program_and_the_script_registers_it(tmp_path):
    run = write_run(tmp_path / "run")
    analysis, plan, physics = read(run)
    setting = {"specialist_slots": 8, "pool_fraction": .5}
    instance = build(analysis, plan, physics, **setting)
    assert instance.mix == {"math": .6, "code": .4} and instance.memory == (2000., 1000.)
    gate = [a for a in instance.actions if a.domain == "code" and a.tier == GATE]
    assert [a.value for a in gate] == pytest.approx([.5, .65, .65])  # The dip at cap 2,048 is pooled.
    # m0 = 12.5 MiB, S = 0.5 + 50/10 and F = 12.5 * 0.5 + (12.5 * 50 + 0.125 * 3000/2)/10.
    assert gate[0].slot + gate[0].memory == pytest.approx((5.5, 0., 87.5, 0.))
    # The referred visit has S = 0.5 + 200/10 = 20.5 and F = 6.25 + (12.5 * 200 + 0.125 * 50000/2)/10 = 568.75,
    # counted with probability 1/2. Its value is the gate's 0.5 plus the gain, less the delay of both visits.
    cascade, = [a for a in build(analysis, plan, physics, delay_cost=.01, **setting).actions
                if a.domain == "code" and a.caps == (0, 512)]
    assert cascade.slot + cascade.memory == pytest.approx((5.5, 10.25, 87.5, 284.375))
    assert cascade.value == pytest.approx(.5 + .2 - .01 * (5.5 + 10.25))
    del analysis["cascades"]  # An analysis from before the cascade fields gives direct service only.
    assert len(instance.actions) == 2 * (6 + 9)
    assert all(a.tier is not None for a in build(analysis, plan, physics, **setting).actions)
    script = Path(__file__).resolve().parents[1] / "scripts/phase-map.py"
    command = [sys.executable, str(script), str(run), str(run / "physics.json"), str(run / "capacity.json"),
               "--setting", "8", "0.5"]
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode != 0 and "--provisional" in refused.stderr
    done = subprocess.run(command + ["--provisional"], capture_output=True, text=True, check=True)
    report = json.loads(done.stdout)
    assert report["provisional"] and report["cascades"] and len(report["settings"][0]["loads"]) == 33
    assert set(report["settings"][0]["loads"][0]["cascade_share"]) == {"math", "code"}
    assert set(report["settings"][0]["balance"]) == {"math", "code"}
    assert report["mode"] == "prediction" and report["memory_factor"] == report["memory_factor_measured"] == pytest.approx(.9)
    assert report["specialist_rate_law"] == pytest.approx({"step": .1, "slope": .01})
    bound = json.loads(subprocess.run(command + ["--provisional", "--bound"], capture_output=True, text=True,
                                      check=True).stdout)
    assert bound["mode"] == "bound" and bound["memory_factor"] == 1. and bound["settings"][0]["memory_mib"] == [2000., 1000.]


def test_capacity_rate_law_and_memory_factor_are_read_from_the_aggregate():
    law, u = fluid.capacity_physics(capacity_aggregate(.02, .0003))
    assert (law.step, law.slope, u) == pytest.approx((.02, .0003, .9))
    with pytest.raises(ValueError, match="not complete"):
        fluid.capacity_physics(capacity_aggregate(.02, .0003, complete=False))
    with pytest.raises(ValueError, match="do not fall"):
        fluid.capacity_physics(capacity_aggregate(.02, -.0003))


@pytest.mark.parametrize("memory_factor, visits", [
    (.875, 5 * (1 / (.05 + .00625 * 5)) / 300),  # Prediction: memory holds N* = 175/35 = 5 visits at r(5).
    (None, 8 * 10 / 300),  # T1 bound: slots bind at r(8) = 10, since memory at r(1) would allow more.
])
def test_saturated_specialist_completes_running_visits_at_their_rate(tmp_path, memory_factor, visits):
    # The rate sketch: with no setup a saturated tier runs N* = min(b, u mu / f) visits and completes
    # N* r(N*) / E[Z] per second. Specialist code at cap 2,048 has E[Z] = 300 and f = 12.5 + 0.125 * 108000/600 = 35,
    # the pool is 200 MiB and r(N) = 1/(0.05 + 0.00625 N), so r(1) = 17.8, r(5) = 12.3 and r(8) = 10.
    analysis, plan, physics = read(write_run(tmp_path / "run"))
    for probe in physics["tiers"].values():
        probe["setup_seconds"] = 0.
    instance = build(analysis, plan, physics, fluid.StepLaw(.05, .00625), specialist_slots=8, pool_fraction=.1,
                     memory_factor=memory_factor, delay_cost=.001)
    action, = [a for a in instance.actions if a.domain == "code" and a.caps == (None, 2048)]
    alone = fluid.solve(Instance((action,), {"code": 1.}, instance.slots, instance.memory))
    assert alone.rates[0] == pytest.approx(visits)
    single = .05 + .00625 * (5 if memory_factor else 1)  # The delay is charged at r(N*), or at r(1) in the bound.
    assert action.value == pytest.approx(.65 - .001 * 300 * single)


@pytest.mark.parametrize("change", ["heldout", "accuracy", "jensen", "missing", "referral"])
def test_held_out_or_malformed_runs_are_refused(tmp_path, change):
    run = write_run(tmp_path / "run", split="heldout" if change == "heldout" else "dev",
                    accuracy=(.5, 1.2, .6) if change == "accuracy" else (.5, .7, .6),
                    second=2000. if change == "jensen" else 3000.)
    analysis, plan, physics = read(run)
    if change == "missing":
        del analysis["tiers"]["specialist"]["code"]["moments"]["512"]["E[Z^2]"]
    if change == "referral":
        analysis["cascades"]["code"]["0"]["P[I]"] = 0.  # A referral gain without referred questions.
    with pytest.raises(ValueError):
        build(analysis, plan, physics, specialist_slots=8, pool_fraction=1.)
