from copy import deepcopy
from dataclasses import replace

import pytest

from triage.stage1.control import CAPS, Tier, _Cell, _Depth, _Line, _Visit, Model
from triage.stage1.simulation import Arrival, OpenVisit, run
from triage.stage1.workload import POLICIES, Dispatcher, expected_work, remaining_work

GATE = Tier(0.1, 1000.0, 0.5, 0.0, 1, 2, ((1, 10.0), (2, 10.0)))
EXPERT = Tier(0.1, 400.0, 1.0, 0.0, 1, 2, ((1, 10.0), (2, 10.0)))


def visit(z, *, z2=None, prob=1.0, quality=0.0, m0=2.0):
    """Moments of a visit with conditional mean z and fixed prompt memory m0."""
    return _Visit(prob, prob * quality, prob * z, prob * (z * z if z2 is None else z2), prob * m0, prob * m0 * z)


def model(*, tiers=(GATE, EXPERT), lengths=(20, 100, 200, 400), quality=(10, 40, 60, 80), q=0.5, gate_quality=30.0):
    depths = tuple(_Depth(visit(z, quality=v), visit(z, quality=v, prob=q), q * 50 * z)
                   for z, v in zip(lengths, quality))
    cell = _Cell(visit(50, quality=gate_quality), visit(50, prob=q), depths)
    return Model(tiers, _Line(0.5, 0.5, 0.0), (), (cell,), cell, 4096, (1.0, 1.0), (1.0, 1.0), 0.01)


def arrival(index, time, gate=(), expert=(), usage=(0.0, 0.0)):
    visits = tuple(tuple(OpenVisit(*v) for v in tier) for tier in (gate, expert))
    state = tuple((sum(v.running for v in tier), sum(not v.running for v in tier), u)
                  for tier, u in zip(visits, usage))
    return Arrival(index, time, "math", "a question", state, visits)


def dispatcher(policy="two-resource", assigned=(), **kwargs):
    """A dispatcher that has already made the given (mode, cap) choices."""
    d = Dispatcher(model(**kwargs), policy)
    for mode, cap in assigned:
        d._record(d.model.cells[0], mode, cap)
    return d


def test_binding_resource_switches_at_the_predicted_length_ratio():
    tier = replace(EXPERT, setup=0.0)
    m0 = 2.0
    crossover = 2 * (tier.capacity / tier.max_num_seqs - m0) / tier.gamma
    for ratio, memory_binds in ((0.99 * crossover, False), (1.01 * crossover, True)):
        slots, memory = expected_work(visit(1000, z2=1000 * ratio, m0=m0), tier)
        assert (memory / tier.capacity > slots / tier.max_num_seqs) == memory_binds
    _, flat = expected_work(visit(1000, z2=1e9, m0=m0), tier, growth=False)
    assert flat == pytest.approx(m0 * 1000 / 10)


def test_remaining_work_follows_the_two_point_length_law_and_rebuilds_evictions_in_setup():
    v = visit(100, z2=100**2 + 20**2, prob=0.5)
    assert remaining_work(v, EXPERT, 0, 0) == pytest.approx([w / 0.5 for w in expected_work(v, EXPERT)])
    for generated, total in ((80, 100), (81, 120), (119, 120), (150, 150)):
        assert remaining_work(v, EXPERT, generated, generated)[0] == pytest.approx((total - generated) / 10)
    slots, memory = remaining_work(v, EXPERT, 90, 0)
    assert slots == pytest.approx(1 + 30 / 10)
    assert memory == pytest.approx((2 + 0.1 * 90) * 1 + (2 * 30 + 0.05 * (120**2 - 90**2)) / 10)


def test_wait_counts_fcfs_work_and_unresolved_referrals_only_ahead_of_referrals():
    cell = model().cells[0]
    d = dispatcher(assigned=[("S", 4096), ("S", 4096), ("S", 512), ("R", 2048)])
    running = ((0, True, 100, 100), (1, True, 200, 200))
    pending = ((3, True, 0, 0),)
    free = d.ahead(cell, arrival(4, 10.0, pending, running[:1]))
    assert free == ((0, 0), (0, 0), (0, 0))
    _, direct, referral = d.ahead(cell, arrival(4, 10.0, pending, (*running, (2, False, 0, 0))))
    # Residents owe 30 and 20 s; one of two must leave after the queued 11 s visit starts.
    assert direct[0] == pytest.approx((11 + 25) / 2)
    unresolved = expected_work(cell.depths[2].unresolved, EXPERT)
    assert [b - a for a, b in zip(direct, referral)] == pytest.approx([unresolved[0] / 2, unresolved[1] / 400])
    # The gate has resolved request 3 without a referral, so its work disappears.
    _, direct, referral = d.ahead(cell, arrival(4, 10.0, (), (*running, (2, False, 0, 0))))
    assert direct == referral
    # A free slot does not admit a prompt that does not fit in the pool.
    assert max(d.ahead(cell, arrival(4, 10.0, (), running[:1], usage=(0.0, 1.0)))[1]) > 0


def test_charge_is_the_fluid_delay_of_arrivals_behind_the_visit():
    tier = replace(EXPERT, capacity=30.0)
    d = dispatcher(assigned=[("S", 4096)] * 3, tiers=(GATE, tier))
    m, now, ahead = d.model, 200.0, (3.0, 12.0)
    visits, slots, memory = d.dispatched[1]
    rate, own, rho = visits / now, slots / visits, max(slots / 2, memory / 30) / now

    def integral(wait, steps=20000):
        end = min(now, wait / (1 - rho))
        mids = ((i + 0.5) * end / steps for i in range(steps))
        return 0.01 * rate * end / steps * sum((wait - (1 - rho) * t + own) ** 2 - own**2 for t in mids)

    depth = m.cells[0].depths[3]
    s, k = expected_work(depth.all, tier)
    flat = expected_work(depth.all, tier, growth=False)[1]
    after = {"two-resource": 12 + k / 30, "slot-only": 12 + s / 2, "memory-only": 12 + k / 30,
             "no-growth": max(3 + s / 2, 12 + flat / 30), "own-delay": 12.0}
    assert len(set(after.values())) == 4
    for policy, wait in after.items():
        d.policy = policy
        assert d.charge(1, depth.all, ahead, now) == pytest.approx(integral(wait) - integral(12.0), rel=1e-6)
        assert d.charge(1, depth.all, (0.0, 0.0), now) == 0
        # A referral is charged only when the gate leaves it unresolved.
        assert d.charge(1, depth.unresolved, ahead, now) == pytest.approx(0.5 * d.charge(1, depth.all, ahead, now))
    # Overload has no finite busy period: the path stops at the observed horizon.
    d.policy = "two-resource"
    d.dispatched[1] = [100.0, 4100.0, 0.0]
    assert 0 < d.charge(1, depth.all, ahead, now) < float("inf")


def test_congestion_shortens_the_cap_and_the_externality_shortens_it_further():
    choices = {}
    for name, queue in (("idle", 0), ("queued", 1)):
        visits = [(i, i < 2, 0, 0) for i in range(2 + queue)] if queue else []
        for policy in ("own-delay", "two-resource"):
            d = dispatcher(policy, assigned=[("S", 4096)] * 3)
            choices[name, policy] = d(arrival(3, 100.0, (), visits))
    assert choices["idle", "own-delay"] == choices["idle", "two-resource"] == ("S", 4096)
    depth = {key: cap if mode != "G" else 0 for key, (mode, cap) in choices.items()}
    assert depth["queued", "two-resource"] < depth["queued", "own-delay"] <= 4096


def test_shortest_delay_ignores_quality_and_policies_are_checked():
    d = Dispatcher(model(), "shortest-delay", 512)
    assert d(arrival(0, 1.0)) == ("G", 0)  # 5.5 s at the gate, 11 s at the specialist
    for _ in range(5):
        d._record(d.model.cells[0], "G", 0)
    queue = [(i, i < 3, 0, 0) for i in range(1, 6)]  # 11 s of queued work per slot, then a resident
    assert d(arrival(6, 2.0, queue)) == ("S", 512)
    for policy, cap in (("unknown", None), ("two-resource", 512), ("shortest-delay", None), ("shortest-delay", 7)):
        with pytest.raises(ValueError):
            Dispatcher(model(), policy, cap)


@pytest.mark.parametrize("policy", POLICIES)
def test_decisions_do_not_depend_on_unobserved_outcomes(policy):
    def question(i, tokens, correct):
        out = {"tokens": tokens, "prompt_tokens": 1, "correct": correct}
        return {"id": str(i), "domain": "math", "question": f"question {i}", "gate": {**out, "unresolved": i % 2 == 0},
                "specialist": {str(cap): dict(out) for cap in CAPS}}

    def decisions(rows):
        seen = []
        d = Dispatcher(model(), policy, 512 if policy == "shortest-delay" else None)

        def record(a):
            seen.append((a, d(a)))
            return seen[-1][1]
        run([(0.5 * i, row) for i, row in enumerate(rows)], (GATE, EXPERT), record)
        return seen

    rows = [question(i, 150, True) for i in range(12)]
    changed = deepcopy(rows)
    for row in changed:
        for out in (row["gate"], *row["specialist"].values()):
            out.update(tokens=300, correct=False)
    # No visit reaches 150 tokens within the 5.5 s of arrivals, so nothing observable differs.
    assert decisions(rows) == decisions(changed)
