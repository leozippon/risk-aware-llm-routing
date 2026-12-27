"""Independent checks of the joint deadline benchmark."""

from fractions import Fraction
from itertools import product

from triage.dispatch import Offer, plan_wave
from triage.physics import DEFAULT_PREFILL_RATE, StepLaw
from triage.wave import joint_plan, reserve_first


def test_joint_skips_milp_when_shortest_individual_maximizers_fit(monkeypatch) -> None:
    def unexpected_solve(*args, **kwargs):
        raise AssertionError("the separable optimum already fits")

    monkeypatch.setattr("triage.wave.milp", unexpected_solve)
    offers = [Offer("math", 8, 8, 1), Offer("mc", 8, 8, 1), Offer("code", 8, 8, 1)]
    # Deliberately unsorted. The improvement over 1/2 is smaller than a float ulp.
    best = Fraction(1, 2) + Fraction(1, 10**20)
    scores = {
        "math": {(0, 32): best, (0, 8): Fraction(1, 2), (0, 16): best},
        "mc": {(512, 16): Fraction(1), (0, 16): Fraction(1, 3)},
        "code": {(0, 16): Fraction(0)},
    }
    plan = joint_plan(offers, scores=scores, slots=2, pages=4, step_law=StepLaw(0.02, 0))
    assert plan == [(0, 16), (0, 16), None]


def test_joint_must_not_dispatch_a_wave_one_nanosecond_late() -> None:
    # Two simultaneous completions take 1.50096 s with the 16-token prefill.
    offers = [Offer("math", 8, 8, 1.500959999)] * 2
    scores = {"math": {(0, 16): Fraction(1, 2)}}
    try:
        plan = joint_plan(offers, scores=scores, slots=2, pages=4, step_law=StepLaw(1 / 32, 1 / 32))
    except RuntimeError as exc:
        assert "infeasible plan" in str(exc)
    else:
        # A tighter MILP tolerance can find the feasible one-offer optimum directly.
        assert plan.count((0, 16)) == 1 and plan.count(None) == 1


def test_joint_trades_first_offers_depth_for_a_second_timely_answer() -> None:
    offers = [Offer("math", 8, 8, 2.3), Offer("mc", 8, 8, 1.8)]
    scores = {"math": {(0, 32): Fraction(7, 10), (0, 16): Fraction(6, 10)}, "mc": {(0, 16): Fraction(3, 10)}}
    menu = {domain: list(options) for domain, options in scores.items()}
    capacity = dict(slots=2, pages=10, step_law=StepLaw(1 / 32, 1 / 32))
    assert plan_wave(offers, menu=menu, guarded=True, **capacity) == [(0, 32), None]
    assert reserve_first(offers, scores=scores, **capacity) == [(0, 16), (0, 16)]
    assert joint_plan(offers, scores=scores, **capacity) == [(0, 16), (0, 16)]


def test_reserve_first_upgrades_higher_gain_and_refunds_its_prefill() -> None:
    offers = [Offer("math", 1000, 990, 0.16), Offer("mc", 1000, 990, 0.16)]
    scores = {
        "math": {(0, 32): Fraction(7, 10), (0, 16): Fraction(6, 10)},
        "mc": {(0, 32): Fraction(8, 10), (0, 16): Fraction(4, 10)},
    }
    # Two short answers need 128 pages through step 16. Two long ones
    # would need 130 at step 32. Each prompt costs 60 ms exactly once.
    capacity = dict(slots=2, pages=128, step_law=StepLaw(0.001, 0))
    assert reserve_first(offers, scores=scores, **capacity) == [(0, 16), (0, 32)]


def test_joint_matches_exhaustive_token_execution() -> None:
    offers = [Offer("math", 14, 12, 2), Offer("math", 17, 15, 2.6), Offer("mc", 7, 6, 1), Offer("mc", 13, 11, 3)]
    scores = {
        "math": {(0, 8): Fraction(1, 3), (16, 4): Fraction(3, 7), (16, 8): Fraction(3, 7)},
        "mc": {(0, 4): Fraction(2, 9), (0, 16): Fraction(2, 5)},
    }
    law = StepLaw(1 / 16, 1 / 64)

    def objective(plan, pages, slots):
        jobs, reward = [], Fraction(0)
        for action, offer in zip(plan, offers, strict=True):
            if action is not None:
                cap, window = action
                jobs.append((offer.prompt_think if cap else offer.prompt_zero, cap + bool(cap) + window, offer.deadline))
                reward += scores[offer.domain][action]
        elapsed = sum(p for p, _, _ in jobs) / DEFAULT_PREFILL_RATE
        for k in range(1, 1 + max((z for _, z, _ in jobs), default=0)):
            active = [(p, d) for p, z, d in jobs if z >= k]
            elapsed += law.step + law.slope * len(active)
            if len(active) > slots or sum((p + k + 15) // 16 for p, _ in active) > pages:
                return (-1, 0)
            if any(elapsed > d for _, d in active):
                return (-1, 0)
        return reward, -sum(z for _, z, _ in jobs)

    for pages, slots in [(0, 4), (3, 4), (6, 3), (9, 4)]:
        plans = product(*[(None, *scores[o.domain]) for o in offers])
        optimum = max(objective(p, pages, slots) for p in plans)
        joint = joint_plan(offers, scores=scores, step_law=law, slots=slots, pages=pages)
        assert objective(joint, pages, slots) == optimum
