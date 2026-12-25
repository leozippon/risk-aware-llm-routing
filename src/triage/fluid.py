"""Dual-resource fluid linear program, parametric multi-class load path, and T3/T4 phase analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import linprog

from .analysis import CURVE_SCALE, isotonic, upper_concave_envelope
from .physics import GATE, KINDS, SPECIALIST, TIERS, TierPhysics, VisitMoments

TOLERANCE = 1e-9
RATE_FLOOR = 1e-12


def coordinate(cap: float) -> float:
    return math.log2(1.0 + cap / CURVE_SCALE)


def cap_at(x: float) -> float:
    return CURVE_SCALE * (2.0**x - 1.0)


def _number(value: Any, where: str, low: float = 0.0, high: float = math.inf) -> float:
    if type(value) not in (int, float) or math.isnan(float(value)) or not low <= float(value) <= high:
        raise ValueError(f"invalid {where}: {value!r}")
    return float(value)


@dataclass(frozen=True)
class Action:
    """Direct service on one tier at one cap, or a cascade (gate_cap, spec_cap, threshold)."""

    cls: str
    caps: tuple[int | None, int | None]
    threshold: float | None = None
    quality: float = 0.0
    value: float = 0.0
    slot: tuple[float, float] = (0.0, 0.0)
    memory: tuple[float, float] = (0.0, 0.0)
    memory2: tuple[float, float] = (0.0, 0.0)
    referral_prob: float = 0.0
    primitives: tuple[VisitMoments | None, VisitMoments | None] = (None, None)

    @property
    def domain(self) -> str:
        return self.cls

    @property
    def tier(self) -> int | None:
        return GATE if self.caps[SPECIALIST] is None else (SPECIALIST if self.caps[GATE] is None else None)

    @property
    def is_cascade(self) -> bool:
        return self.caps[GATE] is not None and self.caps[SPECIALIST] is not None

    @property
    def cap(self) -> int | None:
        return None if self.tier is None else self.caps[self.tier]

    def use(self, tier: int, kind: str) -> float:
        return (self.slot if kind == "slots" else self.memory)[tier]


@dataclass(frozen=True)
class Instance:
    actions: tuple[Action, ...]
    mix: Mapping[str, float]
    slots: tuple[float, float]
    memory: tuple[float, float]
    tiers: tuple[TierPhysics, TierPhysics] | None = None
    bound_mode: bool = False
    fallback_value: float = 0.0
    delay_cost: float = 0.0
    partition_scheme: str = "domain"

    def capacity(self, tier: int, kind: str) -> float:
        return (self.slots if kind == "slots" else self.memory)[tier]


@dataclass(frozen=True)
class Solution:
    value: float
    rates: tuple[float, ...]
    decline_rates: dict[str, float]
    prices: dict[str, float]
    binding: tuple[str, ...]
    sigma_memory: tuple[float, float]


@dataclass(frozen=True)
class Boundaries:
    rho_1: float
    rho_2: float
    rho_g: float
    rho_hat: float
    plateau: Solution
    saturated: Solution


@dataclass(frozen=True)
class PathSegment:
    """One affine piece [rho_low, rho_high] of Proposition 10(a)'s multi-class load path."""

    rho_low: float
    rho_high: float
    prices: dict[str, float]
    binding: tuple[str, ...]
    support: tuple[int, ...]
    sol_low: Solution
    sol_high: Solution


def gate_default(instance: Instance) -> dict[str, tuple[int | None, float]]:
    """Best gate-only action and value above decline (0) for each class (Lemma 3)."""
    best: dict[str, tuple[int | None, float]] = {c: (None, 0.0) for c in instance.mix}
    for k, action in enumerate(instance.actions):
        if action.tier == GATE and action.value > best[action.cls][1]:
            best[action.cls] = (k, action.value)
    return best


def solve(
    instance: Instance,
    load: float | None = None,
    *,
    reduced: bool = False,
    capacities: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> Solution:
    """Solve the fluid LP at load rho (or saturated P_inf when load is None)."""
    if load is not None and (not math.isfinite(load) or load < 0):
        raise ValueError(f"load must be finite and nonnegative, got {load!r}")
    eff_slots, eff_mem = (instance.slots, instance.memory) if capacities is None else capacities
    eff_slots = (max(0.0, float(eff_slots[0])), max(0.0, float(eff_slots[1])))
    eff_mem = (max(0.0, float(eff_mem[0])), max(0.0, float(eff_mem[1])))

    def cap_of(j: int, kind: str) -> float:
        return (eff_slots if kind == "slots" else eff_mem)[j]

    actions = instance.actions
    active_tiers = (SPECIALIST,) if reduced else (GATE, SPECIALIST)
    # Exclude actions requiring positive resource on any tier whose effective capacity is clamped to 0.
    used = [
        k
        for k, a in enumerate(actions)
        if (not reduced or a.use(SPECIALIST, "slots") > 0)
        and all(a.use(j, kind) == 0 or cap_of(j, kind) > 0 for j in active_tiers for kind in KINDS)
    ]
    default = gate_default(instance) if reduced else {}
    values = [
        actions[k].value - (default[actions[k].cls][1] if reduced else 0.0)
        for k in used
    ]

    names: list[str] = []
    rows: list[list[float]] = []
    bounds: list[float] = []
    if load is not None:
        for cls, share in instance.mix.items():
            names.append(f"demand:{cls}")
            rows.append([float(actions[k].cls == cls) for k in used])
            bounds.append(load * share)
    for j in active_tiers:
        for kind in KINDS:
            names.append(f"{TIERS[j]}:{kind}")
            rows.append([actions[k].use(j, kind) for k in used])
            bounds.append(cap_of(j, kind))

    rates = [0.0] * len(actions)
    if not used:
        prices = {name: 0.0 for name in names}
        binding = tuple(name for name, b in zip(names, bounds) if b <= TOLERANCE)
        val = 0.0
    else:
        result = linprog(
            -np.asarray(values, dtype=float),
            A_ub=np.asarray(rows, dtype=float),
            b_ub=np.asarray(bounds, dtype=float),
            bounds=(0, None),
            method="highs-ds",
        )
        if result.status != 0:
            raise RuntimeError(f"fluid LP failed to solve: {result.message}")
        for k, rate in zip(used, result.x):
            rates[k] = max(0.0, float(rate))
        prices = {name: max(0.0, -float(m)) for name, m in zip(names, result.ineqlin.marginals)}
        binding = tuple(
            name
            for name, slack, bound in zip(names, result.ineqlin.residual, bounds)
            if slack <= TOLERANCE * max(1.0, bound)
        )
        val = max(0.0, -float(result.fun))

    decline_rates: dict[str, float] = {}
    if load is not None:
        for cls, share in instance.mix.items():
            served_cls = math.fsum(r for a, r in zip(actions, rates) if a.cls == cls)
            decline_rates[cls] = max(0.0, load * share - served_cls)

    sigma = tuple(
        math.sqrt(max(0.0, math.fsum(r * a.memory2[j] for a, r in zip(actions, rates))))
        for j in (GATE, SPECIALIST)
    )
    return Solution(val, tuple(rates), decline_rates, prices, binding, (sigma[0], sigma[1]))


def solve_margined(
    instance: Instance,
    load: float,
    *,
    z: float,
    replicas: int,
    conservative_sigma: bool = False,
) -> Solution:
    """Solve the safety-margined fluid LP at capacities b_j^z and mu_j^z (Prop 6 / Prop 11).

    Clamps reduced capacities at 0.0 so small-n logarithmic margins never cause LP infeasibility.
    """
    if replicas < 1 or type(replicas) is not int:
        raise ValueError(f"replicas must be a positive integer, got {replicas!r}")
    _number(z, "safety margin z", 0.0)
    if z == 0.0:
        return solve(instance, load)

    root_n = math.sqrt(replicas)
    eff_slots = tuple(max(0.0, b - z * math.sqrt(b) / root_n) for b in instance.slots)

    if conservative_sigma:
        # Prop 11 worst-case bound sigma_j^2 = m_max * mu_j.
        max_mibs = [0.0, 0.0]
        for a in instance.actions:
            for j in (GATE, SPECIALIST):
                if a.primitives[j] is not None:
                    max_mibs[j] = max(max_mibs[j], a.primitives[j].max_mib)
                else:
                    from_slot = 2.0 * a.memory[j] / a.slot[j] if a.slot[j] > 0 else 0.0
                    from_f2 = a.memory2[j] / a.memory[j] if a.memory[j] > 0 else 0.0
                    max_mibs[j] = max(max_mibs[j], from_slot, from_f2)
        sigmas = tuple(math.sqrt(max(0.0, max_mibs[j] * instance.memory[j])) for j in (GATE, SPECIALIST))
        eff_mem = tuple(max(0.0, instance.memory[j] - z * sigmas[j] / root_n) for j in (GATE, SPECIALIST))
        return solve(instance, load, capacities=((eff_slots[0], eff_slots[1]), (eff_mem[0], eff_mem[1])))

    # Data-driven T5(b) third-moment variance sigma_j = sqrt(sum x F_2), iterated to self-consistency.
    sol = solve(instance, load)
    sigmas = sol.sigma_memory
    for _ in range(4):
        eff_mem = tuple(max(0.0, instance.memory[j] - z * sigmas[j] / root_n) for j in (GATE, SPECIALIST))
        sol = solve(instance, load, capacities=((eff_slots[0], eff_slots[1]), (eff_mem[0], eff_mem[1])))
        next_sigmas = tuple(max(sigmas[j], sol.sigma_memory[j]) for j in (GATE, SPECIALIST))
        if all(abs(next_sigmas[j] - sigmas[j]) <= 1e-9 * max(1.0, sigmas[j]) for j in (GATE, SPECIALIST)):
            break
        sigmas = (next_sigmas[0], next_sigmas[1])
    return sol


def served(instance: Instance, solution: Solution, cls: str) -> float:
    return math.fsum(r for a, r in zip(instance.actions, solution.rates) if a.cls == cls)


def cascade_rate(instance: Instance, solution: Solution, cls: str) -> float:
    return math.fsum(r for a, r in zip(instance.actions, solution.rates) if a.cls == cls and a.is_cascade)


def _largest_load(
    instance: Instance,
    per_load: Mapping[int, float],
    fixed: Mapping[int, float],
    tiers: Sequence[int],
) -> float:
    limit = math.inf
    for j in tiers:
        for kind in KINDS:
            slope = math.fsum(rate * instance.actions[k].use(j, kind) for k, rate in per_load.items())
            base = math.fsum(rate * instance.actions[k].use(j, kind) for k, rate in fixed.items())
            cap = instance.capacity(j, kind)
            if slope > TOLERANCE:
                if base > cap + TOLERANCE * max(1.0, cap):
                    return -math.inf
                limit = min(limit, max(0.0, cap - base) / slope)
            elif base > cap + TOLERANCE * max(1.0, cap):
                return -math.inf
    return limit


def boundaries(instance: Instance) -> Boundaries:
    """Compute Proposition 10 / T2 structural phase boundaries (rho_1, rho_2, rho_g, rho_hat)."""
    actions, mix = instance.actions, instance.mix
    # Prop 10(c): strictly positive value actions only; classes with max value <= 0 decline even at idle.
    best: dict[str, int] = {}
    for k, action in enumerate(actions):
        if action.value > 0.0 and (action.cls not in best or action.value > actions[best[action.cls]].value):
            best[action.cls] = k
    rho_1 = _largest_load(instance, {k: mix[c] for c, k in best.items()}, {}, (GATE, SPECIALIST))
    plateau = solve(instance, reduced=True)
    rho_2 = max((served(instance, plateau, c) / mix[c] for c in mix if mix[c] > 0), default=0.0)
    defaults = {c: k for c, (k, _) in gate_default(instance).items() if k is not None}
    cascades = {k: rate for k, rate in enumerate(plateau.rates) if rate > 0 and actions[k].is_cascade}
    fixed_gate: dict[int, float] = dict(cascades)
    for c, k in defaults.items():
        fixed_gate[k] = fixed_gate.get(k, 0.0) - served(instance, plateau, c)
    rho_g = _largest_load(instance, {k: mix[c] for c, k in defaults.items()}, fixed_gate, (GATE,))
    saturated = solve(instance)
    rho_hat = max((served(instance, saturated, c) / mix[c] for c in mix if mix[c] > 0), default=0.0)
    return Boundaries(rho_1, rho_2, rho_g, rho_hat, plateau, saturated)


def phase(load: float, bounds: Boundaries) -> str:
    """Classify a load into Phase I, II, III, IV, saturated, or multi-class transition."""
    has_plateau = bounds.rho_2 <= bounds.rho_g + TOLERANCE
    if load <= bounds.rho_1 + TOLERANCE:
        return "I"
    if load >= bounds.rho_hat - TOLERANCE:
        return "saturated"
    if has_plateau and bounds.rho_2 - TOLERANCE <= load <= bounds.rho_g + TOLERANCE:
        return "III"
    if has_plateau:
        return "II" if load < bounds.rho_2 else "IV"
    return "transition"


def trace_load_path(instance: Instance, *, tol: float = 1e-8) -> list[PathSegment]:
    """Trace Proposition 10(a)'s exact piecewise-affine load path on [0, rho_hat] via supergradient intersections."""
    bounds = boundaries(instance)
    if not math.isfinite(bounds.rho_hat) or bounds.rho_hat <= tol:
        zero_sol = solve(instance, 0.0)
        return [PathSegment(0.0, 0.0, zero_sol.prices, zero_sol.binding, (), zero_sol, zero_sol)]

    def slope(sol: Solution) -> float:
        return math.fsum(share * sol.prices.get(f"demand:{cls}", 0.0) for cls, share in instance.mix.items())

    def support(sol: Solution) -> tuple[int, ...]:
        return tuple(k for k, r in enumerate(sol.rates) if r > RATE_FLOOR)

    anchors = {bounds.rho_hat}
    for pt in (bounds.rho_1, bounds.rho_2, bounds.rho_g):
        if math.isfinite(pt) and tol < pt < bounds.rho_hat - tol:
            anchors.add(pt)
    eps0 = min(anchors) * 0.25
    anchors.add(eps0)
    cache: dict[float, Solution] = {rho: solve(instance, rho) for rho in sorted(anchors)}

    def get_sol(rho: float) -> Solution:
        if rho not in cache:
            cache[rho] = solve(instance, rho)
        return cache[rho]

    raw_segments: list[tuple[float, float]] = []

    def refine(lo: float, hi: float, depth: int = 0) -> None:
        sol_l, sol_r = get_sol(lo), get_sol(hi)
        tl, tr = slope(sol_l), slope(sol_r)
        gap_l = (sol_l.value + tl * (hi - lo)) - sol_r.value
        gap_r = (sol_r.value - tr * (hi - lo)) - sol_l.value
        if depth >= 22 or hi - lo <= tol * max(1.0, hi):
            raw_segments.append((lo, hi))
            return
        scale_v = tol * max(1.0, sol_r.value)
        if gap_l <= scale_v or gap_r <= scale_v:
            # By concavity of V*(rho), zero tangent gap from either endpoint proves V* is affine on [lo, hi],
            # even when an endpoint sits on a kink and returns the adjacent segment's dual supergradient.
            raw_segments.append((lo, hi))
            return
        if tl - tr > 1e-12:
            mid = (sol_r.value - sol_l.value + lo * tl - hi * tr) / (tl - tr)
            if not (lo + 1e-9 * (hi - lo) < mid < hi - 1e-9 * (hi - lo)):
                mid = 0.5 * (lo + hi)
        else:
            mid = 0.5 * (lo + hi)
        refine(lo, mid, depth + 1)
        refine(mid, hi, depth + 1)

    pts = sorted(cache)
    for lo, hi in zip(pts, pts[1:]):
        refine(lo, hi)

    # Extend the initial uncongested piece cleanly back to rho = 0.
    first_hi = raw_segments[0][1] if raw_segments else bounds.rho_hat
    first_sol = get_sol(eps0)
    zero_sol = Solution(
        value=0.0,
        rates=tuple(0.0 for _ in instance.actions),
        decline_rates={cls: 0.0 for cls in instance.mix},
        prices=first_sol.prices,
        binding=(),
        sigma_memory=(0.0, 0.0),
    )
    cache[0.0] = zero_sol
    if raw_segments:
        raw_segments[0] = (0.0, first_hi)
    else:
        raw_segments = [(0.0, bounds.rho_hat)]

    built: list[PathSegment] = []
    for lo, hi in raw_segments:
        mid = 0.5 * (lo + hi) if lo > 0 else 0.5 * hi
        sol_mid = get_sol(mid)
        sol_lo = get_sol(lo)
        sol_hi = get_sol(hi)
        seg = PathSegment(
            rho_low=lo,
            rho_high=hi,
            prices=sol_mid.prices,
            binding=sol_mid.binding,
            support=support(sol_mid),
            sol_low=sol_lo,
            sol_high=sol_hi,
        )
        if (
            built
            and built[-1].binding == seg.binding
            and built[-1].support == seg.support
            and all(abs(built[-1].prices.get(k, 0.0) - seg.prices.get(k, 0.0)) <= 1e-6 for k in seg.prices)
        ):
            prev = built.pop()
            built.append(
                PathSegment(
                    rho_low=prev.rho_low,
                    rho_high=seg.rho_high,
                    prices=prev.prices,
                    binding=prev.binding,
                    support=prev.support,
                    sol_low=prev.sol_low,
                    sol_high=seg.sol_high,
                )
            )
        else:
            built.append(seg)
    return built


def equivalent_cap(instance: Instance, solution: Solution, cls: str, tier: int) -> float | None:
    """Interpolated cap of one or two adjacent menu caps in x = log2(1 + cap/512), else None."""
    menu = [a.cap for a in instance.actions if a.cls == cls and a.tier == tier]
    used = [
        (a.cap, r)
        for a, r in zip(instance.actions, solution.rates)
        if a.cls == cls and a.tier == tier and r > RATE_FLOOR and a.cap is not None
    ]
    if len(used) == 1:
        return float(used[0][0])
    if len(used) == 2 and menu.index(used[1][0]) == menu.index(used[0][0]) + 1:
        (low, r_low), (high, r_high) = used
        return cap_at((r_low * coordinate(low) + r_high * coordinate(high)) / (r_low + r_high))
    return None


def effective_cap_summary(instance: Instance, solution: Solution, cls: str, tier: int) -> dict | None:
    """Rich cap-mix descriptor covering single caps, menu-adjacent mixes, and UCE-hull mixes."""
    direct_knots = [a for a in instance.actions if a.cls == cls and a.tier == tier and a.cap is not None]
    if not direct_knots:
        return None
    menu = [int(a.cap) for a in direct_knots if a.cap is not None]
    uce_idx = upper_concave_envelope([a.slot[tier] for a in direct_knots], [a.value for a in direct_knots])
    uce_caps = [menu[i] for i in uce_idx]
    used = [
        (int(a.cap), r)
        for a, r in zip(instance.actions, solution.rates)
        if a.cls == cls and a.tier == tier and r > RATE_FLOOR and a.cap is not None
    ]
    if not used:
        return None
    tot = math.fsum(r for _, r in used)
    coord_mix = cap_at(math.fsum(r * coordinate(c) for c, r in used) / tot)
    arith_mix = math.fsum(r * c for c, r in used) / tot
    menu_adj = len(used) == 1 or (
        len(used) == 2 and menu.index(used[1][0]) == menu.index(used[0][0]) + 1
    )
    uce_adj = len(used) == 1 or (
        len(used) == 2
        and used[0][0] in uce_caps
        and used[1][0] in uce_caps
        and uce_caps.index(used[1][0]) == uce_caps.index(used[0][0]) + 1
    )
    return {
        "active_caps": [{"cap": c, "rate": r, "share": r / tot} for c, r in used],
        "equivalent_cap": coord_mix if menu_adj else None,
        "interpolated_cap": coord_mix,
        "mean_cap": arith_mix,
        "menu_adjacent": menu_adj,
        "uce_adjacent": uce_adj,
    }


class _BalanceKnot(NamedTuple):
    cap: int
    value: float
    slot_b: float
    memory_b: float


def balance_analysis(instance: Instance, cls: str, alternatives: Mapping[str, float]) -> dict:
    """Exact T3(a)-(c) balance-cap and elasticity-band analysis at uniform rate r_b = r_s(b_s).

    Eliminates `--bound` mode r(1) vs r(b) distortion and prediction-mode interior-kink chord bias
    by evaluating both S_b(l) and F_b(l) at the exact balance-point decode rate r_s(b_s).
    """
    direct = [a for a in instance.actions if a.cls == cls and a.tier == SPECIALIST and a.cap is not None]
    if not direct:
        return {"balance_cap": None, "reason": f"no direct specialist actions for class {cls!r}"}

    b_s = instance.slots[SPECIALIST]
    mu_s = instance.memory[SPECIALIST]
    q = mu_s / b_s

    spec_tier = instance.tiers[SPECIALIST] if instance.tiers is not None else None
    knots: list[_BalanceKnot] = []
    for a in direct:
        assert a.cap is not None
        if spec_tier is not None and a.primitives[SPECIALIST] is not None:
            r_b = spec_tier.rate(b_s)
            n_stall = 1.0 if instance.bound_mode else b_s
            sb, fb, _ = a.primitives[SPECIALIST].footprints(r_b, stall_concurrency=n_stall)
            val_b = (a.quality - instance.fallback_value) - instance.delay_cost * sb
        else:
            sb, fb, val_b = a.slot[SPECIALIST], a.memory[SPECIALIST], a.value
        knots.append(_BalanceKnot(int(a.cap), val_b, sb, fb))

    f_vals = [k.memory_b / k.slot_b for k in knots]
    uce_indices = upper_concave_envelope([k.slot_b for k in knots], [k.value for k in knots])
    uce_caps = [knots[i].cap for i in uce_indices]

    report: dict[str, Any] = {
        "memory_per_slot": q,
        "f_by_cap": {str(k.cap): fv for k, fv in zip(knots, f_vals)},
        "f_increasing": all(x < y for x, y in zip(f_vals, f_vals[1:])),
        "uce_caps": uce_caps,
    }
    pairs = list(zip(knots, knots[1:]))
    if not all(a.slot_b < b.slot_b for a, b in pairs):
        return report | {"balance_cap": None, "reason": "slot-time does not increase strictly with cap"}
    slopes = [(b.value - a.value) / (b.slot_b - a.slot_b) for a, b in pairs]
    report["concave_in_slot_time"] = all(x >= y - TOLERANCE for x, y in zip(slopes, slopes[1:]))

    if f_vals[0] >= q or f_vals[-1] <= q:
        edge = knots[0] if f_vals[0] >= q else knots[-1]
        return report | {"balance_cap": float(edge.cap), "interior": False}

    a, b = next((a, b) for (a, b), fa, fb in zip(pairs, f_vals, f_vals[1:]) if fa < q <= fb)
    t = (q * a.slot_b - a.memory_b) / ((b.memory_b - a.memory_b) - q * (b.slot_b - a.slot_b))
    xa, xb = coordinate(a.cap), coordinate(b.cap)
    x_bar = xa + t * (xb - xa)
    cap_bar = cap_at(x_bar)
    slot_bar = a.slot_b + t * (b.slot_b - a.slot_b)
    mem_bar = a.memory_b + t * (b.memory_b - a.memory_b)
    val_bar = a.value + t * (b.value - a.value)

    scale = cap_bar / (math.log(2.0) * (CURVE_SCALE + cap_bar) * (xb - xa))
    eps_s = scale * (b.slot_b - a.slot_b) / slot_bar
    eps_f = scale * (b.memory_b - a.memory_b) / mem_bar
    e_batch = (
        1.0
        if (instance.bound_mode or spec_tier is None)
        else spec_tier.throughput_elasticity(b_s)
    )
    eps_f_eff = eps_s + e_batch * (eps_f - eps_s)

    # Check if cap_bar falls strictly inside a non-concave bridge of the UCE hull.
    uce_knots = [knots[i] for i in uce_indices]
    locally_convex = a.cap not in uce_caps or b.cap not in uce_caps
    uce_bridge = next(
        ((ua, ub) for ua, ub in zip(uce_knots, uce_knots[1:]) if ua.slot_b <= slot_bar <= ub.slot_b),
        (a, b),
    )
    ua, ub = uce_bridge
    t_uce = (slot_bar - ua.slot_b) / (ub.slot_b - ua.slot_b) if ub.slot_b > ua.slot_b else 0.0
    val_uce = ua.value + t_uce * (ub.value - ua.value)
    slope_uce_ds = (ub.value - ua.value) / (ub.slot_b - ua.slot_b) if ub.slot_b > ua.slot_b else 0.0

    tests: dict[str, Any] = {}
    for name, v in alternatives.items():
        eps_delta = scale * (b.value - a.value) / (val_bar - v) if val_bar > v else None
        eps_delta_uce = (
            eps_s * slot_bar * slope_uce_ds / (val_uce - v) if val_uce > v else None
        )
        tests[name] = {
            "v": v,
            "eps_delta": eps_delta,
            "in_band": eps_delta is not None and eps_s <= eps_delta <= eps_f_eff,
            "in_band_geometric": eps_delta is not None and eps_s <= eps_delta <= eps_f,
            "eps_delta_uce": eps_delta_uce,
            "in_band_uce": eps_delta_uce is not None and eps_s <= eps_delta_uce <= eps_f_eff,
        }

    return report | {
        "balance_cap": cap_bar,
        "interior": True,
        "segment": [a.cap, b.cap],
        "uce_bridge": [ua.cap, ub.cap],
        "locally_convex_at_balance": locally_convex,
        "eps_s": eps_s,
        "eps_f": eps_f,
        "eps_f_effective": eps_f_eff,
        "batch_throughput_elasticity": e_batch,
        "k_over_f": eps_f / eps_s if eps_s > 0 else None,
        "alternatives": tests,
    }


balance = balance_analysis


def describe(instance: Instance, solution: Solution) -> dict:
    actions = [
        {
            "cls": a.cls,
            "domain": a.cls,
            "gate_cap": a.caps[GATE],
            "specialist_cap": a.caps[SPECIALIST],
            "threshold": a.threshold,
            "rate": r,
        }
        for a, r in zip(instance.actions, solution.rates)
        if r > RATE_FLOOR
    ]
    caps = {
        c: {
            TIERS[j]: equivalent_cap(instance, solution, c, j)
            for j in (GATE, SPECIALIST)
            if any(a.cls == c and a.tier == j and r > RATE_FLOOR for a, r in zip(instance.actions, solution.rates))
        }
        for c in instance.mix
    }
    cap_details = {
        c: {
            TIERS[j]: summary
            for j in (GATE, SPECIALIST)
            if (summary := effective_cap_summary(instance, solution, c, j)) is not None
        }
        for c in instance.mix
    }
    return {
        "value": solution.value,
        "actions": actions,
        "decline_rates": solution.decline_rates,
        "equivalent_caps": caps,
        "cap_mix_details": cap_details,
        "binding": list(solution.binding),
        "prices": solution.prices,
        "sigma_memory": list(solution.sigma_memory),
    }


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def at_load(instance: Instance, load: float, bounds: Boundaries) -> dict:
    solution = solve(instance, load)
    shares = {c: cascade_rate(instance, solution, c) / (load * share) for c, share in instance.mix.items() if load * share > 0}
    decline_shares = {
        c: solution.decline_rates.get(c, 0.0) / (load * share)
        for c, share in instance.mix.items()
        if load * share > 0
    }
    return {
        "load": load,
        "phase": phase(load, bounds),
        "cascade_share": shares,
        "decline_share": decline_shares,
        **describe(instance, solution),
    }


def phase_map(instance: Instance, loads: Sequence[float]) -> dict:
    """Deterministic phase diagram: boundaries, parametric segments, balance tests, and plans at loads."""
    bounds = boundaries(instance)
    default = gate_default(instance)
    segments = trace_load_path(instance)
    return {
        "boundaries": {
            "rho_1": _finite(bounds.rho_1),
            "rho_2": bounds.rho_2,
            "rho_g": _finite(bounds.rho_g),
            "rho_hat": bounds.rho_hat,
            "plateau_nonempty": bounds.rho_2 <= bounds.rho_g + TOLERANCE,
            "plateau": describe(instance, bounds.plateau),
            "saturated": describe(instance, bounds.saturated),
        },
        "segments": [
            {
                "rho_low": seg.rho_low,
                "rho_high": seg.rho_high,
                "binding": list(seg.binding),
                "prices": seg.prices,
                "value_low": seg.sol_low.value,
                "value_high": seg.sol_high.value,
            }
            for seg in segments
        ],
        "balance": {
            c: balance_analysis(instance, c, {"gate": default[c][1], "decline": 0.0})
            for c in instance.mix
        },
        "loads": [at_load(instance, float(load), bounds) for load in loads],
    }


# --- Building an Instance from Panel Summaries (New & Legacy Stage 2 Formats) ---


def _moments_to_primitives(m: Mapping[str, Any], tier: TierPhysics) -> VisitMoments:
    """Extract embedded VisitMoments or reconstruct exact moments from summary fields."""
    if isinstance(m.get("primitives"), Mapping):
        p = m["primitives"]
        return VisitMoments(
            n=int(p["n"]),
            tau_pre=float(p["tau_pre"]),
            mu_pre1=float(p["mu_pre1"]),
            mu_pre2=float(p["mu_pre2"]),
            alpha0=float(p["alpha0"]),
            alpha1=float(p["alpha1"]),
            alpha2=float(p["alpha2"]),
            max_z=int(p["max_z"]),
            max_mib=float(p["max_mib"]),
            mean_prompt_tokens=float(p.get("mean_prompt_tokens", m.get("E[prompt_tokens]", 0.0))),
            mean_m0_mib=float(p.get("mean_m0_mib", 0.0)),
            mean_z2=float(p.get("mean_z2", m.get("E[Z^2]", 0.0))),
            mean_z3=float(p.get("mean_z3", m.get("E[Z^3]", 0.0))),
            mean_pz=float(p.get("mean_pz", m.get("E[pZ]", 0.0))),
        )
    n = int(m["n"])
    if n < 1:
        raise ValueError(f"invalid visit count {n!r}")
    ez = _number(m["E[Z]"], "E[Z]")
    ez2 = _number(m["E[Z^2]"], "E[Z^2]", ez * ez * (1.0 - 1e-7))
    ez3 = _number(m.get("E[Z^3]", ez2 * max(ez, math.sqrt(ez2))), "E[Z^3]", ez * ez2 * (1.0 - 1e-6))
    ep = _number(m["E[prompt_tokens]"], "E[prompt_tokens]")
    epz = _number(m.get("E[pZ]", ep * ez), "E[pZ]")

    # Apply 16-token page ceiling rounding to mean prompt length when raw rows were not available.
    pages = math.ceil(ep / tier.block_tokens) if ep > 0 else 0
    m0 = tier.fixed_mib + tier.gamma * tier.block_tokens * pages
    # Preserve prompt-output covariance Cov(p, Z) = E[pZ] - E[p]E[Z] in E[m0(p) Z].
    cov_pz = epz - ep * ez
    em0z = max(0.0, m0 * ez + tier.gamma * cov_pz)
    t_pre = tier.setup_seconds + (0.0 if math.isinf(tier.prefill_rate) else ep / tier.prefill_rate)
    alpha1 = em0z + 0.5 * tier.gamma * ez2
    alpha2 = m0 * m0 * ez + m0 * tier.gamma * ez2 + (tier.gamma**2) * ez3 / 3.0
    max_z = int(m.get("max_Z", max(ez, math.ceil(math.sqrt(ez2)))))
    max_mib = tier.reserved_mib(math.ceil(ep), max_z)
    return VisitMoments(
        n=n,
        tau_pre=t_pre,
        mu_pre1=m0 * t_pre,
        mu_pre2=m0 * m0 * t_pre,
        alpha0=ez,
        alpha1=alpha1,
        alpha2=alpha2,
        max_z=max_z,
        max_mib=max_mib,
        mean_prompt_tokens=ep,
        mean_m0_mib=m0,
        mean_z2=ez2,
        mean_z3=ez3,
        mean_pz=epz,
    )


def _visit_footprints(
    vm: VisitMoments,
    tier: TierPhysics,
    slots_j: float,
    mem_j: float,
    bound_mode: bool,
    *,
    serial_prefill_stall: bool = True,
) -> tuple[float, float, float, float]:
    """Return (slot_row_S, mem_row_F, mem2_F2, delay_held_S) for one visit."""
    r_full = tier.rate(slots_j)
    stall_full = 1.0 if (bound_mode or not serial_prefill_stall) else slots_j
    slot_s, mem_at_full, _ = vm.footprints(r_full, stall_concurrency=stall_full)
    if slot_s <= 0:
        raise ValueError(f"nonpositive slot-time on tier {tier.name}")
    if bound_mode:
        r_op = tier.rate(1.0)
        held_s, mem_f, mem_f2 = vm.footprints(r_op, stall_concurrency=1.0)
    else:
        running = max(1.0, min(slots_j, mem_j * slot_s / mem_at_full)) if mem_at_full > 0 else slots_j
        r_op = tier.rate(running)
        stall_op = running if serial_prefill_stall else 1.0
        held_s, mem_f, mem_f2 = vm.footprints(r_op, stall_concurrency=stall_op)
    return slot_s, mem_f, mem_f2, held_s


def _on(tier: int, value: Any, empty: Any) -> tuple[Any, Any]:
    return (value, empty) if tier == GATE else (empty, value)


def build_instance(
    summary: Mapping[str, Any],
    tiers: tuple[TierPhysics, TierPhysics],
    *,
    classes: Sequence[str] | None = None,
    mix: Mapping[str, float] | None = None,
    gate_max_cap: int | None = 0,
    specialist_max_cap: int | None = None,
    referral_thresholds: Sequence[float] | None = None,
    bound_mode: bool = False,
    delay_cost: float = 0.0,
    fallback_value: float = 0.0,
    serial_prefill_stall: bool = True,
) -> Instance:
    """Construct the fluid Instance from a summarize_panel() or Stage 2 analysis.json dictionary.

    Default `gate_max_cap = 0` enforces Fast-Gate non-thinking triage on the frontline model;
    pass `gate_max_cap = None` to permit unrestricted gate reasoning caps.
    """
    _number(delay_cost, "delay_cost", 0.0)
    if not math.isfinite(fallback_value):
        raise ValueError(f"fallback_value must be finite, got {fallback_value!r}")

    partition_info = summary.get("partition") or {}
    scheme = str(partition_info.get("scheme", "domain"))
    if classes is None:
        if "classes" in partition_info:
            cls_list = list(partition_info["classes"])
        else:
            cls_list = [k for k in summary["tiers"]["gate"] if k != "all"] or ["all"]
    else:
        cls_list = list(classes)
    if not cls_list or len(set(cls_list)) != len(cls_list):
        raise ValueError(f"classes must be distinct and nonempty: {cls_list!r}")

    if mix is not None:
        mix_map = {c: _number(mix[c], f"mix[{c}]", TOLERANCE, 1.0) for c in cls_list}
    elif "mix" in partition_info and all(c in partition_info["mix"] for c in cls_list):
        raw_mix = {c: float(partition_info["mix"][c]) for c in cls_list}
        tot = math.fsum(raw_mix.values())
        mix_map = {c: raw_mix[c] / tot for c in cls_list}
    else:
        # Infer arrival shares from question counts n at the lowest cap of each class.
        counts = {
            c: int(next(iter(summary["tiers"]["gate"][c]["accuracy"].values()))["n"])
            for c in cls_list
        }
        tot = sum(counts.values())
        mix_map = {c: counts[c] / tot for c in cls_list}

    slots = (float(tiers[GATE].max_num_seqs), float(tiers[SPECIALIST].max_num_seqs))
    memory = (
        tiers[GATE].effective_memory_mib(bound_mode),
        tiers[SPECIALIST].effective_memory_mib(bound_mode),
    )

    # Exclude any cap whose single-sequence peak KV footprint exceeds an empty replica's physical pool.
    feasible_caps: list[set[int]] = [set(), set()]
    for j, tier_name in enumerate(TIERS):
        tier_cells = summary["tiers"][tier_name]
        check_scopes = set(cls_list) | ({"all"} if "all" in tier_cells else set())
        all_caps = sorted({int(k) for sc in check_scopes for k in tier_cells[sc]["accuracy"]})
        for cap_val in all_caps:
            cap_str = str(cap_val)
            fits_pool = True
            for sc in check_scopes:
                m_entry = (tier_cells[sc].get("moments") or {}).get(cap_str)
                if m_entry is not None:
                    vm_chk = _moments_to_primitives(m_entry, tiers[j])
                    if vm_chk.max_mib > tiers[j].capacity_mib * (1.0 + 1e-12):
                        fits_pool = False
                        break
            if fits_pool:
                feasible_caps[j].add(cap_val)

    actions: list[Action] = []
    for cls in cls_list:
        gate_direct: dict[int, tuple[float, float, float, float, float, VisitMoments]] = {}
        spec_caps_allowed: set[int] = set()

        for j, tier_name in enumerate(TIERS):
            cell = summary["tiers"][tier_name][cls]
            caps = [c for c in sorted(int(k) for k in cell["accuracy"]) if c in feasible_caps[j]]
            if j == GATE and gate_max_cap is not None:
                caps = [c for c in caps if c <= gate_max_cap]
            if j == SPECIALIST and specialist_max_cap is not None:
                caps = [c for c in caps if c <= specialist_max_cap]
            if not caps:
                raise ValueError(
                    f"no physically feasible {tier_name} caps fit pool {tiers[j].capacity_mib:.1f} MiB for class {cls!r}"
                )
            raw_acc = [_number(cell["accuracy"][str(c)]["mean"], f"{tier_name}/{cls} acc@{c}", 0.0, 1.0) for c in caps]
            weights = [int(cell["accuracy"][str(c)]["n"]) for c in caps]
            iso_quality = isotonic(raw_acc, weights)

            for cap, q_fit in zip(caps, iso_quality, strict=True):
                vm = _moments_to_primitives(cell["moments"][str(cap)], tiers[j])
                s_row, f_row, f2_row, s_held = _visit_footprints(
                    vm,
                    tiers[j],
                    slots[j],
                    memory[j],
                    bound_mode,
                    serial_prefill_stall=serial_prefill_stall,
                )
                net_val = (q_fit - fallback_value) - delay_cost * s_held
                actions.append(
                    Action(
                        cls=cls,
                        caps=_on(j, cap, None),
                        threshold=None,
                        quality=q_fit,
                        value=net_val,
                        slot=_on(j, s_row, 0.0),
                        memory=_on(j, f_row, 0.0),
                        memory2=_on(j, f2_row, 0.0),
                        referral_prob=0.0,
                        primitives=_on(j, vm, None),
                    )
                )
                if j == GATE:
                    gate_direct[cap] = (q_fit, s_row, f_row, f2_row, s_held, vm)
                else:
                    spec_caps_allowed.add(cap)

        cascades_cls = (summary.get("cascades") or {}).get(cls) or {}
        for gate_key, gate_entry in sorted(cascades_cls.items(), key=lambda kv: int(kv[0])):
            gate_cap = int(gate_key)
            if gate_cap not in gate_direct:
                continue
            q_g, sg_row, fg_row, fg2_row, sg_held, vm_g = gate_direct[gate_cap]

            if "by_threshold" in gate_entry:
                tau_entries = list(gate_entry["by_threshold"].values())
                if referral_thresholds is not None:
                    wanted = {round(float(t), 6) for t in referral_thresholds}
                    tau_entries = [e for e in tau_entries if round(float(e["threshold"]), 6) in wanted]
            else:
                tau_val = float(gate_entry.get("threshold", 0.5))
                if referral_thresholds is not None and all(abs(tau_val - float(t)) > 1e-6 for t in referral_thresholds):
                    tau_entries = []
                else:
                    tau_entries = [{"threshold": tau_val, **gate_entry}]

            for t_entry in tau_entries:
                tau = float(t_entry["threshold"])
                pi = _number(t_entry["P[I]"], f"P[I] at gate cap {gate_cap}, tau {tau}", 0.0, 1.0)
                if pi <= 0.0:
                    continue
                for spec_key, pair in sorted(t_entry["specialist"].items(), key=lambda kv: int(kv[0])):
                    spec_cap = int(spec_key)
                    if spec_cap not in spec_caps_allowed:
                        continue
                    gain = _number(pair["referral_gain"]["mean"], f"referral gain ({gate_cap},{spec_cap})", -1.0, 1.0)
                    m_cond = pair["moments_given_I"]
                    if m_cond is None:
                        continue
                    vm_s = _moments_to_primitives(m_cond, tiers[SPECIALIST])
                    ss_row, fs_row, fs2_row, ss_held = _visit_footprints(
                        vm_s,
                        tiers[SPECIALIST],
                        slots[SPECIALIST],
                        memory[SPECIALIST],
                        bound_mode,
                        serial_prefill_stall=serial_prefill_stall,
                    )
                    q_cas = min(1.0, max(0.0, q_g + gain))
                    net_val = (q_cas - fallback_value) - delay_cost * (sg_held + pi * ss_held)
                    actions.append(
                        Action(
                            cls=cls,
                            caps=(gate_cap, spec_cap),
                            threshold=tau,
                            quality=q_cas,
                            value=net_val,
                            slot=(sg_row, pi * ss_row),
                            memory=(fg_row, pi * fs_row),
                            memory2=(fg2_row, pi * fs2_row),
                            referral_prob=pi,
                            primitives=(vm_g, vm_s),
                        )
                    )

    return Instance(
        actions=tuple(actions),
        mix=mix_map,
        slots=slots,
        memory=memory,
        tiers=tiers,
        bound_mode=bound_mode,
        fallback_value=fallback_value,
        delay_cost=delay_cost,
        partition_scheme=scheme,
    )
