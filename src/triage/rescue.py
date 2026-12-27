"""Deadline upgrades with a banked answer and an unknown coupling to the token budget."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isclose, isfinite

Cell = tuple[int, Hashable]  # minimum budget to finish, observable completion mark


@dataclass(frozen=True)
class Offer:
    """One equally weighted panel row. Gain is specialist correctness minus gate correctness."""

    cell: Cell
    gain: int


@dataclass(frozen=True)
class Rule:
    cutoff: int
    accept: frozenset[Cell]
    guarantee: float


@dataclass(frozen=True)
class Score:
    worst: float
    independent: float


def _check(offers: Sequence[Offer], budget: Mapping[int, float]) -> None:
    if not offers or any(type(o.cell[0]) is not int or o.cell[0] < 0 or o.gain not in (-1, 0, 1) for o in offers):
        raise ValueError("need nonnegative integer token demands and signed binary correctness differences")
    if any(type(b) is not int or b < 0 or p < 0 or not isfinite(p) for b, p in budget.items()):
        raise ValueError("invalid budget support or probabilities")
    if not isclose(fsum(budget.values()), 1.0, rel_tol=1e-12):
        raise ValueError("budget probabilities must sum to one")


def fit(offers: Sequence[Offer], budget: Mapping[int, float]) -> Rule:
    """Maximize worst-case gain for one fixed launch, even against budget-aware randomized selectors.

    Positive signed mass through t can lose at most Pr(B<t). Conversely, an adversary
    balances opposite signs in each cell at identical budgets and hides as much of the
    positive excess as possible below demand. Nested eligibility makes the largest
    prefix deficit sharp. Smaller timeouts win ties.
    """
    _check(offers, budget)
    net = Counter()
    for offer in offers:
        net[offer.cell] += offer.gain
    excess = Counter()
    for (z, _), count in net.items():
        excess[z] += max(count, 0)

    cutoff = rescued = 0
    missed = best = 0.0
    for t in sorted(excess.keys() | budget.keys()):
        rescued += excess[t]
        value = rescued / len(offers) - missed
        if value > best:
            cutoff, best = t, value
        missed += budget.get(t, 0.0)
    accepted = frozenset(cell for cell, count in net.items() if cell[0] <= cutoff and count > 0)
    return Rule(cutoff, accepted, best)


def score(offers: Sequence[Offer], budget: Mapping[int, float]) -> Score:
    """Score a frozen rule. Set gain to zero on rejected rows and keep them in the sample.

    The adversary gives the smallest budgets to rescues and the largest to harms.
    These allocations are disjoint. Match rescues below demand to hide them and
    harms at or above demand to expose them, using the nested matching deficits.
    """
    _check(offers, budget)
    positive = Counter(o.cell[0] for o in offers if o.gain == 1)
    negative = Counter(o.cell[0] for o in offers if o.gain == -1)
    n = len(offers)
    rescued = below = independent = 0.0
    harmed = 1.0
    p = h = 0
    for t in sorted(positive.keys() | negative.keys() | budget.keys()):
        p += positive[t]
        rescued = max(rescued, p / n - below)
        # The maximum number of harms deliverable is the minimum of
        # P(harm, Z<t) + P(B>=t) over cuts, including the cut after all demands.
        capacity = h / n + (1 - below)
        harmed = min(harmed, capacity)
        h += negative[t]
        independent += (positive[t] - negative[t]) * (1 - below) / n
        below += budget.get(t, 0.0)
    return Score(rescued - min(harmed, h / n), independent)
