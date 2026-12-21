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
PINNED = Instance((Action("c", GATE, 0, .3, 1., .5), Action("c", SPECIALIST, 0, .4, 1., 1.),
                   Action("c", SPECIALIST, 512, .6, 2., 4.)), {"c": 1.}, (1., 1.), (100., 1.5))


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


def write_run(directory: Path, split="dev", accuracy=(.5, .7, .6), second=3000., passed=False):
    caps = ("0", "512", "2048")
    cell = lambda scale: {  # noqa: E731
        "accuracy": {c: {"n": 20, "mean": a} for c, a in zip(caps, accuracy)},
        "moments": {c: {"E[Z]": 50. * scale * (i + 1), "E[Z^2]": second * (scale * (i + 1)) ** 2,
                        "E[prompt_tokens]": 100.} for i, c in enumerate(caps)}}
    directory.mkdir()
    (directory / "plan.json").write_text(json.dumps(
        {"study": "stage2-collect", "split": split, "questions_per_domain": {"math": 30, "code": 20}}))
    (directory / "analysis.json").write_text(json.dumps(
        {"gate_check": {"passed": passed},
         "tiers": {tier: {d: cell(scale) for d in ("math", "code")} for tier, scale in (("gate", 1), ("specialist", 2))}}))
    probe = {"max_num_seqs": 8, "measured_rates": {"1": 10., "8": 10.}, "gamma_mib_per_token": .125,
             "capacity_mib": 2000., "setup_seconds": .5, "fixed_mib_per_sequence": 0., "block_tokens": 16}
    (directory / "physics.json").write_text(json.dumps({"compatible": True, "tiers": {"gate": probe, "specialist": probe}}))
    return directory


def read(directory: Path):
    return [json.loads((directory / name).read_text()) for name in ("analysis.json", "plan.json", "physics.json")]


def test_dev_run_builds_the_program_and_the_script_registers_it(tmp_path):
    run = write_run(tmp_path / "run")
    analysis, plan, physics = read(run)
    instance = fluid.build(analysis, plan, fluid.physics_tiers(physics), ["math", "code"],
                           specialist_slots=8, pool_fraction=.5)
    assert instance.mix == {"math": .6, "code": .4} and instance.memory == (2000., 1000.)
    gate = [a for a in instance.actions if a.domain == "code" and a.tier == GATE]
    assert [a.value for a in gate] == pytest.approx([.5, .65, .65])  # The dip at cap 2,048 is pooled.
    # m0 = 12.5 MiB, S = 0.5 + 50/10 and F = 12.5 * 0.5 + (12.5 * 50 + 0.125 * 3000/2)/10.
    assert (gate[0].slot, gate[0].memory) == pytest.approx((5.5, 87.5))
    script = Path(__file__).resolve().parents[1] / "scripts/phase-map.py"
    command = [sys.executable, str(script), str(run), str(run / "physics.json"), "--setting", "8", "0.5"]
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode != 0 and "--provisional" in refused.stderr
    done = subprocess.run(command + ["--provisional"], capture_output=True, text=True, check=True)
    report = json.loads(done.stdout)
    assert report["provisional"] and len(report["settings"][0]["loads"]) == 33
    assert set(report["settings"][0]["balance"]) == {"math", "code"}


@pytest.mark.parametrize("change", ["heldout", "accuracy", "jensen", "missing"])
def test_held_out_or_malformed_runs_are_refused(tmp_path, change):
    run = write_run(tmp_path / "run", split="heldout" if change == "heldout" else "dev",
                    accuracy=(.5, 1.2, .6) if change == "accuracy" else (.5, .7, .6),
                    second=2000. if change == "jensen" else 3000.)
    analysis, plan, physics = read(run)
    if change == "missing":
        del analysis["tiers"]["specialist"]["code"]["moments"]["512"]["E[Z^2]"]
    with pytest.raises(ValueError):
        fluid.build(analysis, plan, fluid.physics_tiers(physics), ["math", "code"], specialist_slots=8, pool_fraction=1.)
