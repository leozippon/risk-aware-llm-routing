"""Fluid program, load phases and the T3 balance test on Stage 2 development data.

Units are seconds, MiB, tokens and accuracy (0 to 1), in the notation of
docs/problem-formulation.md. A visit on a tier with setup t0, per-stream rate r, KV
slope gamma and prompt memory m0 = fixed + gamma E[prompt tokens] has slot-time and
memory-time

    S = t0 + E[Z]/r,    F = m0 t0 + (m0 E[Z] + gamma E[Z^2]/2)/r.

An action is direct service on one tier at one cap, with net value R - c S. Cascades
are not built: their value E[I(Q_s - Q_g)] and the specialist's moments given the
gate's unresolved signal are not in analysis.json, and the marginals do not identify
them. V* is therefore the bound over policies that serve directly.

Quality R at each cap is the weighted isotonic (nondecreasing) fit of the measured
accuracy, and the program uses it at the menu caps. Between caps R, S and F are taken
linear in x = log2(1 + cap/512). A mix of two adjacent caps then reproduces the
interpolated cap exactly, so the menu program and the band test at the interpolated
balance cap agree, and band membership does not depend on the coordinate. Only the
reported balance cap and the elasticities do.

Each tier runs at the physics probe's per-stream rate at its slot count (the last
measured knot beyond eight), held constant as A2 assumes. Pools are scaled by the
effective memory factor u, which is 1 for the T1 bound.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog

from .stage1.control import Tier
from .stage2.analysis import CURVE_SCALE

TIERS = ("gate", "specialist")
GATE, SPECIALIST = 0, 1
KINDS = ("slots", "memory")
TOLERANCE = 1e-9  # Relative slack at or below which a row binds.
RATE_FLOOR = 1e-12  # Requests/s below which a solver rate counts as zero.


@dataclass(frozen=True)
class Action:
    """Direct service of one class on one tier at one cap."""

    domain: str
    tier: int
    cap: int
    value: float  # Net value R - c S.
    slot: float  # S [s].
    memory: float  # F [MiB s].

    def use(self, tier: int, kind: str) -> float:
        return 0. if tier != self.tier else self.slot if kind == "slots" else self.memory


@dataclass(frozen=True)
class Instance:
    actions: tuple[Action, ...]  # Ordered by class, tier and cap.
    mix: Mapping[str, float]  # Arrival share Lambda_i of each class.
    slots: tuple[float, float]  # b_j.
    memory: tuple[float, float]  # Effective pool u mu_j [MiB].

    def capacity(self, tier: int, kind: str) -> float:
        return (self.slots if kind == "slots" else self.memory)[tier]


@dataclass(frozen=True)
class Solution:
    value: float
    rates: tuple[float, ...]  # Aligned with Instance.actions.
    prices: dict[str, float]  # Dual price of each row, "demand:<class>" or "<tier>:<kind>".
    binding: tuple[str, ...]


@dataclass(frozen=True)
class Boundaries:
    rho_1: float  # Proposition 10(c): every class at its best action fits up to here.
    rho_2: float  # Proposition 10(d): the reduced program's saturated plan meets demand.
    rho_g: float  # Proposition 10(d): its extension by gate service fills the gate.
    rho_hat: float  # T2: the saturated plan meets demand.
    plateau: Solution  # Reduced program without demand rows, caps l*.
    saturated: Solution  # Full program without demand rows, caps l**.


def footprint(tier: Tier, rate: float, prompt_tokens: float, ez: float, ez2: float) -> tuple[float, float]:
    """Expected slot-time S [s] and memory-time F [MiB s] of one visit."""
    m0 = tier.fixed + tier.gamma * prompt_tokens
    return tier.setup + ez / rate, m0 * tier.setup + (m0 * ez + tier.gamma * ez2 / 2) / rate


def isotonic(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    """Weighted least-squares nondecreasing fit by pooling adjacent violators."""
    blocks: list[list[float]] = []  # Mean, weight, members.
    for value, weight in zip(values, weights, strict=True):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return [mean for mean, _, members in blocks for _ in range(int(members))]


def coordinate(cap: float) -> float:
    return math.log2(1 + cap / CURVE_SCALE)


def cap_at(x: float) -> float:
    return CURVE_SCALE * (2**x - 1)


def gate_default(instance: Instance) -> dict[str, tuple[int | None, float]]:
    """Each class's best gate-only action and its value, or (None, 0) if none is positive (Lemma 3)."""
    best: dict[str, tuple[int | None, float]] = {d: (None, 0.) for d in instance.mix}
    for k, action in enumerate(instance.actions):
        if action.tier == GATE and action.value > best[action.domain][1]:
            best[action.domain] = (k, action.value)
    return best


def solve(instance: Instance, load: float | None = None, *, reduced: bool = False) -> Solution:
    """The fluid program at a load, or without demand rows when load is None.

    reduced solves the program of Lemma 3 instead: specialist actions only, each valued
    above its class's best gate-only value, under the specialist's two rows.
    """
    actions = instance.actions
    used = [k for k, a in enumerate(actions) if not reduced or a.tier == SPECIALIST]
    values = [actions[k].value for k in used]
    if reduced:
        default = gate_default(instance)
        values = [value - default[actions[k].domain][1] for k, value in zip(used, values)]
    names, rows, bounds = [], [], []
    if load is not None:
        for domain, share in instance.mix.items():
            names.append(f"demand:{domain}")
            rows.append([float(actions[k].domain == domain) for k in used])
            bounds.append(load * share)
    for j in (SPECIALIST,) if reduced else (GATE, SPECIALIST):
        for kind in KINDS:
            names.append(f"{TIERS[j]}:{kind}")
            rows.append([actions[k].use(j, kind) for k in used])
            bounds.append(instance.capacity(j, kind))
    # Dual simplex returns a basic optimal solution, as T2 and Proposition 10(d) assume.
    result = linprog(-np.asarray(values), A_ub=np.asarray(rows), b_ub=np.asarray(bounds), bounds=(0, None),
                     method="highs-ds")
    if result.status != 0:
        raise RuntimeError(f"fluid program not solved: {result.message}")
    rates = [0.] * len(actions)
    for k, rate in zip(used, result.x):
        rates[k] = max(0., float(rate))
    prices = {name: max(0., -float(m)) for name, m in zip(names, result.ineqlin.marginals)}
    binding = tuple(name for name, slack, bound in zip(names, result.ineqlin.residual, bounds)
                    if slack <= TOLERANCE * max(1., bound))
    return Solution(-float(result.fun), tuple(rates), prices, binding)


def served(instance: Instance, solution: Solution, domain: str) -> float:
    return math.fsum(r for a, r in zip(instance.actions, solution.rates) if a.domain == domain)


def _largest_load(instance: Instance, per_load: Mapping[int, float], fixed: Mapping[int, float], tiers) -> float:
    """Largest load at which fixed rates plus rates proportional to load fit the rows of the tiers."""
    limit = math.inf
    for j in tiers:
        for kind in KINDS:
            slope = math.fsum(rate * instance.actions[k].use(j, kind) for k, rate in per_load.items())
            base = math.fsum(rate * instance.actions[k].use(j, kind) for k, rate in fixed.items())
            if slope > 0:
                limit = min(limit, (instance.capacity(j, kind) - base) / slope)
    return limit


def boundaries(instance: Instance) -> Boundaries:
    actions, mix = instance.actions, instance.mix
    best: dict[str, int] = {}
    for k, action in enumerate(actions):
        if action.value >= 0 and (action.domain not in best or action.value > actions[best[action.domain]].value):
            best[action.domain] = k
    rho_1 = _largest_load(instance, {k: mix[d] for d, k in best.items()}, {}, (GATE, SPECIALIST))
    plateau = solve(instance, reduced=True)
    rho_2 = max(served(instance, plateau, d) / mix[d] for d in mix)
    defaults = {d: k for d, (k, _) in gate_default(instance).items() if k is not None}
    # Gate use of the extension at load rho: (rho Lambda_i - specialist rate of i) on i's default action.
    rho_g = _largest_load(instance, {k: mix[d] for d, k in defaults.items()},
                          {k: -served(instance, plateau, d) for d, k in defaults.items()}, (GATE,))
    saturated = solve(instance)
    rho_hat = max(served(instance, saturated, d) / mix[d] for d in mix)
    return Boundaries(rho_1, rho_2, rho_g, rho_hat, plateau, saturated)


def phase(load: float, bounds: Boundaries) -> str:
    """T3's phase of a load. With several classes only Proposition 10's windows are certain."""
    plateau = bounds.rho_2 <= bounds.rho_g
    if load <= bounds.rho_1:
        return "I"
    if load >= bounds.rho_hat:
        return "saturated"
    if plateau and bounds.rho_2 <= load <= bounds.rho_g:
        return "III"
    if plateau:
        return "II" if load < bounds.rho_2 else "IV"
    return "unclassified"


def equivalent_cap(instance: Instance, solution: Solution, domain: str, tier: int) -> float | None:
    """The interpolated cap that a mix of one or two adjacent menu caps reproduces, else None."""
    menu = [a.cap for a in instance.actions if a.domain == domain and a.tier == tier]
    used = [(a.cap, r) for a, r in zip(instance.actions, solution.rates)
            if a.domain == domain and a.tier == tier and r > RATE_FLOOR]
    if len(used) == 1:
        return float(used[0][0])
    if len(used) == 2 and menu.index(used[1][0]) == menu.index(used[0][0]) + 1:
        (low, r_low), (high, r_high) = used
        return cap_at((r_low * coordinate(low) + r_high * coordinate(high)) / (r_low + r_high))
    return None


def balance(instance: Instance, domain: str, alternatives: Mapping[str, float]) -> dict:
    """T3(a) and (b) at the specialist's balance cap for one class, against each alternative value v."""
    knots = [a for a in instance.actions if a.domain == domain and a.tier == SPECIALIST]
    q = instance.memory[SPECIALIST] / instance.slots[SPECIALIST]
    f = [a.memory / a.slot for a in knots]
    report = {"memory_per_slot": q, "f_by_cap": {str(a.cap): x for a, x in zip(knots, f)},
              "f_increasing": all(x < y for x, y in zip(f, f[1:]))}
    pairs = list(zip(knots, knots[1:]))
    if not all(a.slot < b.slot for a, b in pairs):
        return report | {"balance_cap": None, "reason": "slot-time does not increase with the cap"}
    slopes = [(b.value - a.value) / (b.slot - a.slot) for a, b in pairs]
    report["concave_in_slot_time"] = all(x >= y for x, y in zip(slopes, slopes[1:]))
    if f[0] >= q or f[-1] <= q:  # The structure note's convention: an end of the menu, no band.
        edge = knots[0] if f[0] >= q else knots[-1]
        return report | {"balance_cap": float(edge.cap), "interior": False}
    a, b = next((a, b) for (a, b), fa, fb in zip(pairs, f, f[1:]) if fa < q <= fb)
    t = (q * a.slot - a.memory) / ((b.memory - a.memory) - q * (b.slot - a.slot))
    x = coordinate(a.cap) + t * (coordinate(b.cap) - coordinate(a.cap))
    cap = cap_at(x)
    slot, memory, value = (u + t * (w - u) for u, w in ((a.slot, b.slot), (a.memory, b.memory), (a.value, b.value)))
    # d(cap)/dx = ln 2 (512 + cap), so an elasticity in the cap is cap h_x / (h ln 2 (512 + cap)).
    scale = cap / (math.log(2) * (CURVE_SCALE + cap) * (coordinate(b.cap) - coordinate(a.cap)))
    eps_s, eps_f = scale * (b.slot - a.slot) / slot, scale * (b.memory - a.memory) / memory
    tests = {}
    for name, v in alternatives.items():
        eps_delta = scale * (b.value - a.value) / (value - v) if value > v else None
        tests[name] = {"v": v, "eps_delta": eps_delta,
                       "in_band": eps_delta is not None and eps_s <= eps_delta <= eps_f}
    return report | {"balance_cap": cap, "interior": True, "segment": [a.cap, b.cap], "eps_s": eps_s,
                     "eps_f": eps_f, "k_over_f": eps_f / eps_s, "alternatives": tests}


def describe(instance: Instance, solution: Solution) -> dict:
    actions = [{"domain": a.domain, "tier": TIERS[a.tier], "cap": a.cap, "rate": r}
               for a, r in zip(instance.actions, solution.rates) if r > RATE_FLOOR]
    caps = {d: {TIERS[j]: equivalent_cap(instance, solution, d, j) for j in (GATE, SPECIALIST)
                if any(x["domain"] == d and x["tier"] == TIERS[j] for x in actions)} for d in instance.mix}
    return {"value": solution.value, "actions": actions, "equivalent_caps": caps,
            "binding": list(solution.binding), "prices": solution.prices}


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def phase_map(instance: Instance, loads: Sequence[float]) -> dict:
    """Boundaries, balance tests and the optimal plan at each load: a deterministic function of the instance."""
    bounds = boundaries(instance)
    default = gate_default(instance)
    return {
        "boundaries": {"rho_1": _finite(bounds.rho_1), "rho_2": bounds.rho_2, "rho_g": _finite(bounds.rho_g),
                       "rho_hat": bounds.rho_hat, "plateau_nonempty": bounds.rho_2 <= bounds.rho_g,
                       "plateau": describe(instance, bounds.plateau),
                       "saturated": describe(instance, bounds.saturated)},
        "balance": {d: balance(instance, d, {"gate": default[d][1], "decline": 0.}) for d in instance.mix},
        "loads": [{"load": load, "phase": phase(load, bounds), **describe(instance, solve(instance, load))}
                  for load in loads],
    }


def _number(value, where: str, low: float = 0., high: float = math.inf) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"invalid {where}: {value!r}")
    return float(value)


def read_cells(analysis: dict, tier: str, domain: str) -> list[tuple[int, float, int, float, float, float]]:
    """(cap, accuracy, n, E[prompt tokens], E[Z], E[Z^2]) by cap from one Stage 2 analysis cell."""
    where = f"analysis cell {tier}/{domain}"
    try:
        cell = analysis["tiers"][tier][domain]
        caps = sorted(int(key) for key in cell["accuracy"])
        if len(caps) < 2 or caps[0] < 0 or [str(c) for c in caps] != sorted(cell["moments"], key=int):
            raise ValueError("caps must be two or more nonnegative integers, the same for accuracy and moments")
        rows = []
        for cap in caps:
            accuracy, m = cell["accuracy"][str(cap)], cell["moments"][str(cap)]
            n = accuracy["n"]
            if type(n) is not int or n < 1:
                raise ValueError(f"invalid count at cap {cap}: {n!r}")
            ez = _number(m["E[Z]"], f"E[Z] at cap {cap}")
            ez2 = _number(m["E[Z^2]"], f"E[Z^2] at cap {cap}", ez * ez * (1 - TOLERANCE))
            rows.append((cap, _number(accuracy["mean"], f"accuracy at cap {cap}", 0., 1.), n,
                         _number(m["E[prompt_tokens]"], f"prompt length at cap {cap}"), ez, ez2))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed {where}: {exc}") from exc
    return rows


def check_run(plan: dict) -> None:
    """Refuse any input that is not a Stage 2 development run."""
    if not isinstance(plan, dict) or plan.get("study") != "stage2-collect" or plan.get("split") != "dev":
        split = plan.get("split") if isinstance(plan, dict) else None
        raise ValueError(f"phase predictions take a Stage 2 dev run only, not split {split!r}")


def physics_tiers(physics: dict) -> tuple[Tier, Tier]:
    if physics.get("compatible") is not True:
        raise ValueError("a compatible measured physics probe is required")
    return Tier.from_probe(physics["tiers"]["gate"]), Tier.from_probe(physics["tiers"]["specialist"])


def build(analysis: dict, plan: dict, tiers: tuple[Tier, Tier], domains: Sequence[str], *,
          specialist_slots: int, pool_fraction: float, memory_factor: float = 1., delay_cost: float = 0.) -> Instance:
    """The program on a dev run: classes are domains in the panel's mix, the gate as probed."""
    check_run(plan)
    counts = plan["questions_per_domain"]
    if not domains or len(set(domains)) != len(domains) or any(d not in counts for d in domains):
        raise ValueError(f"domains must be distinct panel domains: {list(domains)!r}")
    if type(specialist_slots) is not int or specialist_slots < 1:
        raise ValueError(f"invalid specialist slots: {specialist_slots!r}")
    _number(pool_fraction, "pool fraction", TOLERANCE, 1.)
    _number(memory_factor, "memory factor", TOLERANCE, 1.)
    _number(delay_cost, "delay cost")
    slots = (tiers[GATE].max_num_seqs, specialist_slots)
    memory = (memory_factor * tiers[GATE].capacity, memory_factor * pool_fraction * tiers[SPECIALIST].capacity)
    total = sum(counts[d] for d in domains)
    actions = []
    for domain in domains:
        for j, name in enumerate(TIERS):
            cells = read_cells(analysis, name, domain)
            quality = isotonic([c[1] for c in cells], [c[2] for c in cells])
            rate = tiers[j].rate(slots[j])
            for (cap, _, _, prompt, ez, ez2), r in zip(cells, quality):
                slot, mem = footprint(tiers[j], rate, prompt, ez, ez2)
                if slot <= 0:
                    raise ValueError(f"zero slot-time for {name}/{domain} at cap {cap}")
                actions.append(Action(domain, j, cap, r - delay_cost * slot, slot, mem))
    return Instance(tuple(actions), {d: counts[d] / total for d in domains}, slots, memory)
