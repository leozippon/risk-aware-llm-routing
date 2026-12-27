"""Check deadline upgrades against a finite transport adversary."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

from triage.rescue import Offer, fit, score


def _transport(offers, budget, *, selector):
    """Minimize over couplings. For a free selector, charge positive gain per (cell, B)."""
    n, m = len(offers), len(budget)
    cells = list({o.cell for o in offers})
    cols = (n + len(cells)) * m if selector else n * m
    cost = np.zeros(cols)
    eq = np.zeros((n + m, cols))
    cuts = np.zeros((len(cells) * m, cols)) if selector else None
    for i, offer in enumerate(offers):
        for j, b in enumerate(budget):
            k = i * m + j
            eq[i, k] = eq[n + j, k] = 1
            gain = offer.gain if offer.cell[0] <= b else 0
            if selector:
                row = cells.index(offer.cell) * m + j
                cuts[row, k] = gain
                cuts[row, n * m + row] = -1
                cost[n * m + row] = 1
            else:
                cost[k] = gain
    result = linprog(cost, A_eq=eq, b_eq=[1 / n] * n + list(budget.values()),
                     A_ub=cuts, b_ub=np.zeros(len(cuts)) if selector else None)
    assert result.success
    return result.fun


def test_formulas_match_transport_with_randomized_budget_aware_selector():
    rng = np.random.default_rng(87)
    for budget in ({0: 1.0}, {2: 1.0}, {0: 0.1, 1: 0.25, 3: 0.65}, {1: 0.5, 4: 0.5}):
        for _ in range(5):
            offers = [Offer((int(z), mark), int(gain) - 1)
                      for z, mark, gain in rng.integers([5, 2, 3], size=(18, 3))]
            rule = fit(offers, budget)
            assert rule.guarantee == pytest.approx(_transport(offers, budget, selector=True))
            frozen = [o if o.cell in rule.accept else Offer(o.cell, 0) for o in offers]
            assert score(frozen, budget).worst == pytest.approx(rule.guarantee)
            evaluation = score(offers, budget)
            assert evaluation.worst == pytest.approx(_transport(offers, budget, selector=False))
            independent = np.mean([o.gain * sum(p for b, p in budget.items() if b >= o.cell[0]) for o in offers])
            assert evaluation.independent == pytest.approx(independent)


def test_harmful_late_replacement_and_invalid_inputs():
    early, late = (1, "valid"), (8, "valid")
    sample = [Offer(early, 1), Offer(late, 1), Offer(late, -1)]
    rule = fit(sample, {1: 0.5, 8: 0.5})
    assert rule.cutoff == 1 and rule.accept == {early}
    assert rule.guarantee == pytest.approx(1 / 3)
    assert score(sample, {1: 0.5, 8: 0.5}).worst == pytest.approx(0)
    with pytest.raises(ValueError):
        fit(sample, {0: 0.5})
    with pytest.raises(ValueError):
        score([Offer(late, 2)], {0: 1.0})


def test_busy_windows_use_slot_time_and_exclude_idle_and_partial_windows():
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "evaluate-rescue.py"))
    # Bracket the burst with off-grid scrapes. Two slots produce 44 tokens/s each.
    metrics = [
        {"t": 159.9375 + k / 8, "state": [None, [2]], "generation_tokens_total": [0, 11 * k]}
        for k in range(402)
    ]
    live = {"termination": "finished", "failures": 0, "censored": 0, "metrics": metrics}
    policies = {p: {"live_measurement": live} for p in runner["TRACE_POLICIES"]}
    report = {
        "mode": "live", "split": "heldout", "specialist_slots": 24, "pool_fraction": 0.75,
        "cells": [{"regime": runner["BURST"], "policies": policies}],
    }
    metrics[8]["state"][1][0] = 0
    laws, counts = runner["trace_laws"](report)
    assert laws == {"busy-2s": {80: 1.0}, "busy-6s": {256: 1.0}, "busy-12s": {528: 1.0}}
    assert [sum(c.values()) for c in counts.values()] == [120, 35, 15]
    with pytest.raises(ValueError, match="gap"):
        runner["busy_windows"](metrics[:20] + metrics[23:], 6)
    for m in metrics:
        m["state"][1][0] = 0
    with pytest.raises(ValueError, match="no eligible windows"):
        runner["trace_laws"](report)
