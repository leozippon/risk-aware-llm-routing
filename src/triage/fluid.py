"""Fluid program, load phases and the T3 balance test on Stage 2 development data.

Units are seconds, MiB, tokens and accuracy (0 to 1), in the notation of
docs/problem-formulation.md. A visit on a tier with setup t0, per-stream rate r, KV
slope gamma and prompt memory m0 = fixed + gamma E[prompt tokens] has slot-time and
memory-time

    S = t0 + E[Z]/r,    F = m0 t0 + (m0 E[Z] + gamma E[Z^2]/2)/r.

An action is direct service on one tier at one cap, or a cascade (l_g, l_s): a gate
visit at cap l_g and, with probability pi = P[I], a specialist visit at cap l_s whose
moments and prompt are those given I = 1. Each visit pays its own tier's setup, so the
referral's cold prefill is charged. The net value is R - c (S_g + S_s), with S_s
counted with probability pi for a cascade. V* is the bound over both kinds. An
analysis written before the cascade fields existed gives direct service only, and
the phase map says so.

Quality R of direct service at each cap is the weighted isotonic (nondecreasing) fit
of the measured accuracy, and the program uses it at the menu caps. A cascade's
quality is the gate's fitted quality at l_g plus the measured referral gain
E[I (Q_s - Q_g)], so its referral is worth exactly that gain over gate service, as in
T4. Between caps R, S and F of direct service are taken linear in
x = log2(1 + cap/512). A mix of two adjacent caps then reproduces the interpolated cap
exactly, so the menu program and the band test at the interpolated balance cap agree,
and band membership does not depend on the coordinate. Only the reported balance cap
and the elasticities do.

The per-stream rate r(N) falls with the number N of running visits, as in the
formulation's rate sketch. The gate's interpolates the physics probe's measured knots.
The specialist's is fitted to the Stage 1 capacity test (capacity_physics), which ran
it at 1 to 32 visits. The program has one rate per row, so it takes one of two modes.

- The T1 bound: full pools, slot rows at r(b) and memory rows and the delay at the
  single-visit rate r(1), which keeps the bound valid when N r(N) is nondecreasing and
  concave.
- A prediction at effective memory factor u: pools scaled by u, slot rows at r(b), and
  each action's memory row and delay at r(N_a), where N_a = min(b, u mu / f), at least
  one, is the running count of a tier that the action alone saturates. Such a tier
  completes N_a r(N_a) / E[Z] visits per second when setup is negligible, as the sketch
  states, and the band test's memory elasticity just above the balance cap becomes
  eps_S + e (eps_F - eps_S), with e the elasticity of N r(N).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from statistics import fmean
from typing import NamedTuple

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
    """Direct service of one class on one tier at one cap, or a cascade with a cap on each tier."""

    domain: str
    caps: tuple[int | None, int | None]  # Gate and specialist caps, None on a tier the action never visits.
    value: float  # Net value R - c (S_g + S_s).
    slot: tuple[float, float]  # S_ij by tier [s].
    memory: tuple[float, float]  # F_ij by tier [MiB s].

    @property
    def tier(self) -> int | None:
        """The tier of direct service, None for a cascade."""
        return GATE if self.caps[SPECIALIST] is None else SPECIALIST if self.caps[GATE] is None else None

    @property
    def cap(self) -> int | None:
        return None if self.tier is None else self.caps[self.tier]

    def use(self, tier: int, kind: str) -> float:
        return (self.slot if kind == "slots" else self.memory)[tier]


@dataclass(frozen=True)
class Instance:
    actions: tuple[Action, ...]  # By class: gate service by cap, specialist service by cap, then cascades.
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

    reduced solves the program of Lemma 3 instead: the actions that use the specialist,
    direct service and cascades, each valued above its class's best gate-only value,
    under the specialist's two rows.
    """
    actions = instance.actions
    used = [k for k, a in enumerate(actions) if not reduced or a.use(SPECIALIST, "slots") > 0]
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
            elif base > instance.capacity(j, kind):
                return -math.inf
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
    # Gate use of the extension at load rho: the plateau's cascades plus (rho Lambda_i - rate of i in the
    # plateau) on i's default action.
    cascades = {k: rate for k, rate in enumerate(plateau.rates) if rate > 0 and actions[k].tier is None}
    rho_g = _largest_load(instance, {k: mix[d] for d, k in defaults.items()},
                          cascades | {k: -served(instance, plateau, d) for d, k in defaults.items()}, (GATE,))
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


class Knot(NamedTuple):
    """Direct specialist service at one menu cap."""

    cap: int
    value: float
    slot: float
    memory: float


def balance(instance: Instance, domain: str, alternatives: Mapping[str, float]) -> dict:
    """T3(a) and (b) at the specialist's balance cap for one class, against each alternative value v."""
    knots = [Knot(a.cap, a.value, a.slot[SPECIALIST], a.memory[SPECIALIST])
             for a in instance.actions if a.domain == domain and a.tier == SPECIALIST]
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


def cascade_rate(instance: Instance, solution: Solution, domain: str) -> float:
    return math.fsum(r for a, r in zip(instance.actions, solution.rates) if a.domain == domain and a.tier is None)


def describe(instance: Instance, solution: Solution) -> dict:
    actions = [{"domain": a.domain, "gate_cap": a.caps[GATE], "specialist_cap": a.caps[SPECIALIST], "rate": r}
               for a, r in zip(instance.actions, solution.rates) if r > RATE_FLOOR]
    caps = {d: {TIERS[j]: equivalent_cap(instance, solution, d, j) for j in (GATE, SPECIALIST)
                if any(a.domain == d and a.tier == j and r > RATE_FLOOR for a, r in zip(instance.actions, solution.rates))}
            for d in instance.mix}
    return {"value": solution.value, "actions": actions, "equivalent_caps": caps,
            "binding": list(solution.binding), "prices": solution.prices}


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def at_load(instance: Instance, load: float, bounds: Boundaries) -> dict:
    """The optimal plan at one load, with T4's cascade share of each class's arrivals."""
    solution = solve(instance, load)
    shares = {d: cascade_rate(instance, solution, d) / (load * share) for d, share in instance.mix.items()}
    return {"load": load, "phase": phase(load, bounds), "cascade_share": shares, **describe(instance, solution)}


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
        "loads": [at_load(instance, load, bounds) for load in loads],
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


def read_cascades(analysis: dict, domain: str) -> list[tuple[int, int, float, float, float, float, float]] | None:
    """(gate cap, specialist cap, P[I], referral gain, E[prompt tokens | I], E[Z | I], E[Z^2 | I]) of every
    cascade whose gate refers some question, or None for an analysis written before the cascade fields."""
    if "cascades" not in analysis:
        return None
    where = f"analysis cascades/{domain}"
    try:
        pairs = []
        for gate_key, entry in analysis["cascades"][domain].items():
            pi = _number(entry["P[I]"], f"P[I] at gate cap {gate_key}", 0., 1.)
            for key, pair in entry["specialist"].items():
                at = f"gate cap {gate_key}, specialist cap {key}"
                gain = _number(pair["referral_gain"]["mean"], f"referral gain at {at}", -1., 1.)
                m = pair["moments_given_I"]
                if pi == 0:  # Nothing is referred, so the cascade is gate service.
                    if m is not None or gain != 0:
                        raise ValueError(f"a referral without referred questions at {at}")
                    continue
                ez = _number(m["E[Z]"], f"E[Z | I] at {at}")
                ez2 = _number(m["E[Z^2]"], f"E[Z^2 | I] at {at}", ez * ez * (1 - TOLERANCE))
                pairs.append((int(gate_key), int(key), pi, gain, _number(m["E[prompt_tokens]"], f"prompt length at {at}"),
                              ez, ez2))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed {where}: {exc}") from exc
    return pairs


def check_run(plan: dict) -> None:
    """Refuse any input that is not a Stage 2 development run."""
    if not isinstance(plan, dict) or plan.get("study") != "stage2-collect" or plan.get("split") != "dev":
        split = plan.get("split") if isinstance(plan, dict) else None
        raise ValueError(f"phase predictions take a Stage 2 dev run only, not split {split!r}")


def physics_tiers(physics: dict) -> tuple[Tier, Tier]:
    if physics.get("compatible") is not True:
        raise ValueError("a compatible measured physics probe is required")
    return Tier.from_probe(physics["tiers"]["gate"]), Tier.from_probe(physics["tiers"]["specialist"])


Rate = Callable[[float], float]  # Per-stream decode rate [tokens/s] with N visits running.


def probe_rate(tier: Tier) -> Rate:
    """Linear between the probe's measured knots and constant beyond them, as Tier.rate, for any real N."""
    running, rates = zip(*tier.knots)
    return lambda n: float(np.interp(n, running, rates))


@dataclass(frozen=True)
class StepLaw:
    """r(N) = 1/(step + slope N): each running visit adds slope seconds to every decode step.

    N r(N) then rises and is concave, with elasticity step/(step + slope N), which falls with N.
    """

    step: float  # [s/token]
    slope: float  # [s/token per running visit]

    def __call__(self, running: float) -> float:
        return 1 / (self.step + self.slope * running)


def capacity_physics(aggregate: dict) -> tuple[StepLaw, float]:
    """The specialist's rate law and effective memory factor u from the Stage 1 capacity test.

    aggregate is the test's aggregate.json. Each cell records the per-stream rate at
    each running count and the seconds spent there. Seconds per token are fitted as
    step + slope N by least squares weighted by those seconds, over every cell and
    count. u is the mean share of the KV pool in use over the cells where memory bound.
    """
    try:
        if aggregate["complete"] is not True:
            raise ValueError("the capacity test is not complete")
        summaries = [cell["summary"] for cell in aggregate["cells"]]
        points = [(int(n), _number(v["seconds"], "seconds at a running count"),
                   _number(v["tokens_per_stream_second"], "per-stream rate", TOLERANCE))
                  for summary in summaries for n, v in summary["stream_rate_by_running"].items()]
        memory = [_number(s["mean_kv_fraction"], "KV fraction", TOLERANCE, 1.)
                  for s in summaries if s["binding"] == "memory"]
        if not memory:
            raise ValueError("no cell where memory bound")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed capacity aggregate: {exc}") from exc
    running, seconds, rates = (np.asarray(x, float) for x in zip(*points))
    slope, step = np.polyfit(running, 1 / rates, 1, w=np.sqrt(seconds))
    if not (step > 0 and slope >= 0):
        raise ValueError(f"capacity rates do not fall with the running count: step {step}, slope {slope}")
    return StepLaw(float(step), float(slope)), fmean(memory)


def _on(tier: int, value, empty) -> tuple:
    """A pair by tier that holds value on one tier and empty on the other."""
    return (value, empty) if tier == GATE else (empty, value)


def build(analysis: dict, plan: dict, tiers: tuple[Tier, Tier], rates: tuple[Rate, Rate], domains: Sequence[str], *,
          specialist_slots: int, pool_fraction: float, memory_factor: float | None = None,
          delay_cost: float = 0.) -> Instance:
    """The program on a dev run: classes are domains in the panel's mix, the gate as probed.

    memory_factor None gives the T1 bound, and a factor u gives the prediction mode.
    """
    check_run(plan)
    counts = plan["questions_per_domain"]
    if not domains or len(set(domains)) != len(domains) or any(d not in counts for d in domains):
        raise ValueError(f"domains must be distinct panel domains: {list(domains)!r}")
    if type(specialist_slots) is not int or specialist_slots < 1:
        raise ValueError(f"invalid specialist slots: {specialist_slots!r}")
    _number(pool_fraction, "pool fraction", TOLERANCE, 1.)
    bound = memory_factor is None
    u = 1. if bound else _number(memory_factor, "memory factor", TOLERANCE, 1.)
    _number(delay_cost, "delay cost")
    slots = (tiers[GATE].max_num_seqs, specialist_slots)
    memory = (u * tiers[GATE].capacity, u * pool_fraction * tiers[SPECIALIST].capacity)
    total = sum(counts[d] for d in domains)

    def visit(j: int, prompt: float, ez: float, ez2: float) -> tuple[float, float, float]:
        """Slot-time in the slot row, memory-time in the memory row and slot-time in the delay."""
        slot, mem = footprint(tiers[j], rates[j](slots[j]), prompt, ez, ez2)
        if slot <= 0:
            raise ValueError(f"zero slot-time on the {TIERS[j]}")
        running = 1. if bound else max(1., min(slots[j], memory[j] * slot / mem))
        held, mem = footprint(tiers[j], rates[j](running), prompt, ez, ez2)
        return slot, mem, held

    actions = []
    for domain in domains:
        gate = {}  # Cap -> quality and the three footprints of a gate visit.
        for j, name in enumerate(TIERS):
            cells = read_cells(analysis, name, domain)
            quality = isotonic([c[1] for c in cells], [c[2] for c in cells])
            for (cap, _, _, prompt, ez, ez2), r in zip(cells, quality):
                slot, mem, held = visit(j, prompt, ez, ez2)
                actions.append(Action(domain, _on(j, cap, None), r - delay_cost * held, _on(j, slot, 0.), _on(j, mem, 0.)))
                if j == GATE:
                    gate[cap] = (r, slot, mem, held)
        menu = {a.cap for a in actions if a.domain == domain and a.tier == SPECIALIST}
        for gate_cap, cap, pi, gain, prompt, ez, ez2 in read_cascades(analysis, domain) or ():
            if gate_cap not in gate or cap not in menu:
                raise ValueError(f"cascade caps ({gate_cap}, {cap}) for {domain} are not on the direct menus")
            r, gate_slot, gate_mem, gate_held = gate[gate_cap]
            slot, mem, held = visit(SPECIALIST, prompt, ez, ez2)
            actions.append(Action(domain, (gate_cap, cap), r + gain - delay_cost * (gate_held + pi * held),
                                  (gate_slot, pi * slot), (gate_mem, pi * mem)))
    return Instance(tuple(actions), {d: counts[d] / total for d in domains}, slots, memory)
