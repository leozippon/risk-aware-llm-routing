"""Online dual-resource routing policies: Closed-Loop Primal-Dual, Two-Price Index, and Baselines.

Implements:
- Proposition 12 Closed-Loop Lyapunov Drift-Plus-Penalty (`PrimalDualPolicy`) with virtual and
  physical slot/KV work backlogs, Bernstein F_2 third-moment KKT risk surcharge, and online EWMA
  GPU speed tracking (`RateTracker`).
- safety-margined `TwoPriceIndexPolicy` with explicit `decline` (index = 0) in the augmented menu
  A_{i,0} and primal-support deficit tracking (preventing overload at rho > rho_hat).
- Single-price c*mu ablation (`SlotPriceOnlyPolicy`, kappa_j = 0), static randomized/cascade
  policies, prediction-free queue/memory baselines, and hindsight `clairvoyant_upper_bound`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
import random
from typing import Any, Literal, Protocol

from .analysis import is_unresolved
from .benchmark import PartitionSpec, Question, classify_prompt
from .fluid import GATE, RATE_FLOOR, SPECIALIST, Action, Instance, Solution, solve, solve_margined
from .physics import TIERS, TierPhysics, VisitMoments

POLICY_NAMES = (
    "primal-dual",
    "two-price",
    "slot-only",
    "static-randomized",
    "static-cascade",
    "always-specialist",
    "always-gate",
    "jsq",
    "least-kv",
)


@dataclass(frozen=True)
class Decision:
    """Action assigned to an arrival before its first visit begins (Assumption A3)."""

    kind: Literal["direct", "cascade", "decline"]
    gate_cap: int | None = None
    specialist_cap: int | None = None
    referral_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.kind == "decline":
            if self.gate_cap is not None or self.specialist_cap is not None:
                raise ValueError("decline decision cannot carry tier caps")
        elif self.kind == "direct":
            if (self.gate_cap is None) == (self.specialist_cap is None):
                raise ValueError("direct decision requires a cap on exactly one tier")
        elif self.kind == "cascade":
            if self.gate_cap is None or self.specialist_cap is None:
                raise ValueError("cascade decision requires caps on both gate and specialist")
        else:
            raise ValueError(f"unknown decision kind: {self.kind!r}")

    @classmethod
    def decline(cls) -> Decision:
        return cls("decline", None, None)

    @classmethod
    def direct_gate(cls, cap: int = 0) -> Decision:
        return cls("direct", cap, None)

    @classmethod
    def direct_specialist(cls, cap: int) -> Decision:
        return cls("direct", None, cap)

    @classmethod
    def cascade(cls, gate_cap: int, specialist_cap: int, threshold: float = 0.5) -> Decision:
        return cls("cascade", gate_cap, specialist_cap, threshold)

    @classmethod
    def from_action(cls, action: Action) -> Decision:
        if action.is_cascade:
            return cls(
                "cascade",
                action.caps[GATE],
                action.caps[SPECIALIST],
                0.5 if action.threshold is None else float(action.threshold),
            )
        if action.tier == GATE:
            assert action.caps[GATE] is not None
            return cls.direct_gate(action.caps[GATE])
        assert action.caps[SPECIALIST] is not None
        return cls.direct_specialist(action.caps[SPECIALIST])


@dataclass(frozen=True)
class OpenVisit:
    """Non-anticipating progress of one currently active or queued visit."""

    request_index: int
    running: bool
    generated: int
    decoded: int


@dataclass(frozen=True)
class ClusterSnapshot:
    """Observable cluster telemetry available to the router at time `time`."""

    time: float
    tier_states: tuple[tuple[int, int, float], tuple[int, int, float]]
    decoded_tokens_total: tuple[float | None, float | None] | None = None
    open_visits: tuple[tuple[OpenVisit, ...], tuple[OpenVisit, ...]] = ((), ())


class RoutingPolicy(Protocol):
    """Unified non-anticipating online routing and admission interface."""

    name: str

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision: ...

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None: ...


@dataclass
class RateTracker:
    """Online EWMA tracker of per-tier GPU decode speed multiplier psi_j(t) in [min_scale, max_scale]."""

    tiers: tuple[TierPhysics, TierPhysics] | None
    replicas: int = 1
    tau_seconds: float = 15.0
    min_window_seconds: float = 2.0
    min_scale: float = 0.4
    max_scale: float = 2.5
    ref_prefill_seconds: tuple[float, float] = (0.0, 0.0)
    ref_decode_tokens: tuple[float, float] = (0.0, 0.0)
    serial_prefill_stall: bool = True
    scales: list[float] = field(default_factory=lambda: [1.0, 1.0])
    _prev_time: float | None = field(default=None, init=False)
    _prev_running: list[int] = field(default_factory=lambda: [0, 0], init=False)
    _window_start: list[float | None] = field(default_factory=lambda: [None, None], init=False)
    _window_tokens: list[float | None] = field(default_factory=lambda: [None, None], init=False)
    _running_sec: list[float] = field(default_factory=lambda: [0.0, 0.0], init=False)

    @classmethod
    def from_instance(
        cls,
        instance: Instance,
        *,
        replicas: int = 1,
        tau_seconds: float = 15.0,
    ) -> RateTracker:
        ref_pre = [0.0, 0.0]
        ref_tok = [0.0, 0.0]
        for j in (GATE, SPECIALIST):
            vms = [a.primitives[j] for a in instance.actions if a.primitives[j] is not None and a.slot[j] > 0]
            if vms:
                ref_pre[j] = math.fsum(vm.tau_pre for vm in vms) / len(vms)
                ref_tok[j] = math.fsum(vm.alpha0 for vm in vms) / len(vms)
        return cls(
            instance.tiers,
            replicas=replicas,
            tau_seconds=tau_seconds,
            ref_prefill_seconds=(ref_pre[0], ref_pre[1]),
            ref_decode_tokens=(ref_tok[0], ref_tok[1]),
            serial_prefill_stall=not instance.bound_mode,
        )

    def update(self, snapshot: ClusterSnapshot) -> tuple[float, float]:
        if self.tiers is None or snapshot.decoded_tokens_total is None:
            return self.scales[0], self.scales[1]
        now = snapshot.time
        dt = 0.0 if self._prev_time is None else max(0.0, now - self._prev_time)
        for j in (GATE, SPECIALIST):
            cur_tok = snapshot.decoded_tokens_total[j]
            cur_run = snapshot.tier_states[j][0]
            if dt > 0.0:
                self._running_sec[j] += 0.5 * (self._prev_running[j] + cur_run) * dt
            if self._window_start[j] is None and cur_tok is not None:
                self._window_start[j] = now
                self._window_tokens[j] = cur_tok
                self._running_sec[j] = 0.0
            elif (
                self._window_start[j] is not None
                and self._window_tokens[j] is not None
                and cur_tok is not None
                and now - self._window_start[j] >= self.min_window_seconds - 1e-9
            ):
                win_dt = now - self._window_start[j]
                tok_delta = cur_tok - self._window_tokens[j]
                if self._running_sec[j] >= 0.5 * self.min_window_seconds and tok_delta > 0.0 and win_dt > 0.0:
                    mean_run = self._running_sec[j] / win_dt
                    per_rep = max(1.0, min(float(self.tiers[j].max_num_seqs), mean_run / self.replicas))
                    base_rate = self.tiers[j].rate(per_rep)
                    if self.ref_decode_tokens[j] > 0.0 and self.ref_prefill_seconds[j] > 0.0:
                        n_stall = per_rep if self.serial_prefill_stall else 1.0
                        ref_rate = base_rate / (
                            1.0 + n_stall * self.ref_prefill_seconds[j] * base_rate / self.ref_decode_tokens[j]
                        )
                    else:
                        ref_rate = base_rate
                    obs_scale = (tok_delta / self._running_sec[j]) / ref_rate
                    clipped = min(self.max_scale, max(self.min_scale, obs_scale))
                    alpha = 1.0 - math.exp(-win_dt / self.tau_seconds)
                    self.scales[j] = (1.0 - alpha) * self.scales[j] + alpha * clipped
                self._window_start[j] = now
                self._window_tokens[j] = cur_tok
                self._running_sec[j] = 0.0
            self._prev_running[j] = cur_run
        self._prev_time = now
        return self.scales[0], self.scales[1]


def _classify(question: Question, instance: Instance, partition_spec: PartitionSpec | None) -> str:
    if partition_spec is not None:
        p_tok = question.prompt_tokens[0] if question.prompt_tokens is not None else 0
        return classify_prompt(partition_spec, question.question, p_tok, domain=question.domain)
    if question.domain in instance.mix:
        return question.domain
    if "all" in instance.mix:
        return "all"
    return next(iter(instance.mix))


def _action_base_held(action: Action, instance: Instance) -> tuple[float, float]:
    """Return nominal (gate_held_seconds, specialist_held_seconds) at speed_scale = (1.0, 1.0)."""
    if instance.tiers is None or (action.primitives[0] is None and action.primitives[1] is None):
        return action.slot[0], action.slot[1]
    held = [0.0, 0.0]
    for j in (GATE, SPECIALIST):
        vm = action.primitives[j]
        if vm is None:
            continue
        prob = action.referral_prob if (j == SPECIALIST and action.is_cascade) else 1.0
        tier = instance.tiers[j]
        b_j, mu_j = instance.slots[j], instance.memory[j]
        if instance.bound_mode:
            s_h, _, _ = vm.footprints(tier.rate(1.0), stall_concurrency=1.0)
        else:
            s_full, f_full, _ = vm.footprints(tier.rate(b_j), stall_concurrency=b_j)
            running = max(1.0, min(b_j, mu_j * s_full / f_full)) if f_full > 0 else b_j
            s_h, _, _ = vm.footprints(tier.rate(running), stall_concurrency=running)
        held[j] = prob * s_h
    return held[0], held[1]


def _scaled_metrics(
    action: Action,
    instance: Instance,
    scales: tuple[float, float],
    base_held: tuple[float, float] | None = None,
) -> tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (net_value, slot_S, mem_F, mem2_F2) rescaled by live GPU speed multipliers."""
    if scales == (1.0, 1.0):
        return action.value, action.slot, action.memory, action.memory2
    inv0, inv1 = 1.0 / scales[0], 1.0 / scales[1]
    slot = (action.slot[0] * inv0, action.slot[1] * inv1)
    mem = (action.memory[0] * inv0, action.memory[1] * inv1)
    mem2 = (action.memory2[0] * inv0, action.memory2[1] * inv1)
    if instance.delay_cost == 0.0:
        return action.value, slot, mem, mem2
    h0, h1 = _action_base_held(action, instance) if base_held is None else base_held
    base_r = (
        action.quality - instance.fallback_value
        if (action.quality > 0.0 or instance.fallback_value != 0.0)
        else action.value + instance.delay_cost * (h0 + h1)
    )
    val = base_r - instance.delay_cost * (h0 * inv0 + h1 * inv1)
    return val, slot, mem, mem2


def _rescaled_instance(instance: Instance, scales: tuple[float, float], mix: Mapping[str, float] | None = None) -> Instance:
    if scales == (1.0, 1.0) and mix is None:
        return instance
    new_actions = []
    for a in instance.actions:
        val, slot, mem, mem2 = _scaled_metrics(a, instance, scales)
        new_actions.append(replace(a, value=val, slot=slot, memory=mem, memory2=mem2))
    return replace(instance, actions=tuple(new_actions), mix=instance.mix if mix is None else mix)


class TwoPriceIndexPolicy:
    """Safety-margined Two-Price Index Policy with augmented `decline` support and deficit tracking."""

    def __init__(
        self,
        instance: Instance,
        *,
        load: float,
        replicas: int = 1,
        z: float = 1.0,
        conservative_sigma: bool = False,
        resolve_interval: float | None = None,
        partition_spec: PartitionSpec | None = None,
        track_rate: bool = True,
        name: str = "two-price",
    ) -> None:
        if load <= 0 or not math.isfinite(load):
            raise ValueError(f"TwoPriceIndexPolicy requires positive finite load, got {load!r}")
        if replicas < 1:
            raise ValueError("replicas must be >= 1")
        self.name = name
        self.base_instance = instance
        self.initial_load = float(load)
        self.replicas = replicas
        self.z = float(z)
        self.conservative_sigma = conservative_sigma
        self.resolve_interval = resolve_interval
        self.partition_spec = partition_spec
        self.track_rate = track_rate
        self.rate_tracker = RateTracker.from_instance(instance, replicas=replicas)

        self._actions_by_cls: dict[str, list[tuple[int, Action]]] = defaultdict(list)
        for idx, act in enumerate(instance.actions):
            self._actions_by_cls[act.cls].append((idx, act))

        self._class_arrivals: CounterLike = defaultdict(int)
        self._choice_counts: dict[str, dict[int | None, int]] = defaultdict(lambda: defaultdict(int))
        self._window_start: float | None = None
        self._last_resolve_time: float | None = None
        self._window_arrivals: dict[str, int] = defaultdict(int)

        self.solution: Solution = solve_margined(
            instance,
            self.initial_load,
            z=self.z,
            replicas=self.replicas,
            conservative_sigma=self.conservative_sigma,
        )
        self._support_shares = self._build_support_shares(self.base_instance, self.solution, self.initial_load)

    @staticmethod
    def _build_support_shares(
        instance: Instance,
        solution: Solution,
        load: float,
    ) -> dict[str, list[tuple[int | None, float]]]:
        """Build primal-support target shares over A_{i,0} = A_i U {None (decline)}."""
        shares: dict[str, list[tuple[int | None, float]]] = {}
        for cls, lam_share in instance.mix.items():
            offered = load * lam_share
            entries: list[tuple[int | None, float]] = []
            served_rate = 0.0
            for idx, act in enumerate(instance.actions):
                if act.cls == cls and solution.rates[idx] > RATE_FLOOR:
                    entries.append((idx, solution.rates[idx]))
                    served_rate += solution.rates[idx]
            decline_rate = max(0.0, offered - served_rate)
            if decline_rate > RATE_FLOOR or not entries:
                entries.append((None, max(decline_rate, 1.0 if not entries else 0.0)))
            tot = math.fsum(r for _, r in entries)
            shares[cls] = [(key, r / tot) for key, r in entries]
        return shares

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        if self.track_rate:
            self.rate_tracker.update(snapshot)

    def _maybe_resolve(self, now: float) -> None:
        if self.resolve_interval is None:
            return
        if self._window_start is None:
            self._window_start = now
            self._last_resolve_time = now
            return
        assert self._last_resolve_time is not None
        if now - self._last_resolve_time < self.resolve_interval:
            return
        elapsed = now - self._window_start
        tot_arr = sum(self._window_arrivals.values())
        if elapsed > 1.0 and tot_arr >= 5:
            est_load = tot_arr / (elapsed * self.replicas)
            # Smooth observed class mix slightly with prior mix so zero-count classes remain valid.
            prior_weight = 5.0
            denom = tot_arr + prior_weight
            est_mix = {
                c: (self._window_arrivals.get(c, 0) + prior_weight * self.base_instance.mix[c]) / denom
                for c in self.base_instance.mix
            }
            scales = tuple(self.rate_tracker.scales) if self.track_rate else (1.0, 1.0)
            inst = _rescaled_instance(self.base_instance, (scales[0], scales[1]), mix=est_mix)
            self.solution = solve_margined(
                inst,
                est_load,
                z=self.z,
                replicas=self.replicas,
                conservative_sigma=self.conservative_sigma,
            )
            self._support_shares = self._build_support_shares(inst, self.solution, est_load)
            # Reset tracking deficits on re-solve so new shares take effect immediately.
            self._class_arrivals.clear()
            self._choice_counts.clear()
            self._window_start = now
            self._window_arrivals.clear()
        self._last_resolve_time = now

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        self.observe_telemetry(snapshot)
        self._maybe_resolve(snapshot.time)
        cls = _classify(question, self.base_instance, self.partition_spec)
        self._window_arrivals[cls] += 1
        self._class_arrivals[cls] += 1
        n_cls = self._class_arrivals[cls]

        support = self._support_shares[cls]
        if len(support) == 1:
            chosen_key = support[0][0]
        else:
            counts = self._choice_counts[cls]
            # Pick primal-support action (including decline=None!) furthest below its target share.
            chosen_key = max(
                support,
                key=lambda item: (item[1] - counts[item[0]] / n_cls, item[1]),
            )[0]
        self._choice_counts[cls][chosen_key] += 1
        if chosen_key is None:
            return Decision.decline()
        return Decision.from_action(self.base_instance.actions[chosen_key])


CounterLike = dict[str, int]


class PrimalDualPolicy:
    """Proposition 12 Closed-Loop Dual-Resource Lyapunov Drift-Plus-Penalty Controller.

    Maintains O(1) continuous-time virtual slot-work and KV space-time work queues per tier,
    coupled with physical engine queue floors, online EWMA GPU decode-rate adaptation, and
    Bernstein F_2 third-moment KKT risk pricing. Requires zero knowledge of arrival rate rho
    when `warm_start_load is None`.
    """

    def __init__(
        self,
        instance: Instance,
        *,
        replicas: int = 1,
        v_scale: float = 2.0,
        sqrt_scaling: bool = True,
        z_risk: float = 0.5,
        warm_start_load: float | None = None,
        target_drain_seconds: float = 0.0,
        physical_anchor: bool = True,
        track_rate: bool = True,
        memory_priced: bool = True,
        partition_spec: PartitionSpec | None = None,
        name: str = "primal-dual",
    ) -> None:
        if replicas < 1:
            raise ValueError("replicas must be >= 1")
        if v_scale <= 0 or not math.isfinite(v_scale):
            raise ValueError("v_scale must be positive and finite")
        if z_risk < 0 or not math.isfinite(z_risk):
            raise ValueError("z_risk must be nonnegative and finite")
        self.name = name
        self.instance = instance
        self.replicas = replicas
        self.v_scale = float(v_scale)
        self.sqrt_scaling = sqrt_scaling
        self.z_risk = float(z_risk)
        self.target_drain_seconds = float(target_drain_seconds)
        self.physical_anchor = physical_anchor
        self.track_rate = track_rate
        self.memory_priced = memory_priced
        self.partition_spec = partition_spec
        self.rate_tracker = RateTracker.from_instance(instance, replicas=replicas)

        self._actions_by_cls: dict[str, list[tuple[int, Action]]] = defaultdict(list)
        for idx, act in enumerate(instance.actions):
            self._actions_by_cls[act.cls].append((idx, act))

        # Characteristic value and visit footprint scales for dimensionally invariant Lyapunov pricing.
        pos_vals = [a.value for a in instance.actions if a.value > 0]
        self._delta_scale = max(pos_vals) if pos_vals else 1.0
        self._min_slot = [0.0, 0.0]
        self._min_mem = [0.0, 0.0]
        self._ref_slot = [1.0, 1.0]
        self._ref_mem = [1.0, 1.0]
        self._ref_sigma = [1.0, 1.0]
        for j in (GATE, SPECIALIST):
            s_pos = [a.slot[j] for a in instance.actions if a.slot[j] > 0]
            f_pos = [a.memory[j] for a in instance.actions if a.memory[j] > 0]
            self._min_slot[j] = min(s_pos) if s_pos else 0.0
            self._min_mem[j] = min(f_pos) if f_pos else 0.0
            self._ref_slot[j] = (math.fsum(s_pos) / len(s_pos)) if s_pos else max(1.0, instance.slots[j])
            self._ref_mem[j] = (math.fsum(f_pos) / len(f_pos)) if f_pos else max(1.0, instance.memory[j])

        sat = solve(instance)
        for j in (GATE, SPECIALIST):
            self._ref_sigma[j] = max(1e-6, sat.sigma_memory[j])

        # Metric weights w_{j,S} = Delta_max / bar_S_j^2 and w_{j,F} = Delta_max / bar_F_j^2
        # give exact units [eta_j] = value / (slot*s) and [kappa_j] = value / (MiB*s).
        self._w_slot = [self._delta_scale / (self._ref_slot[j] ** 2) for j in (GATE, SPECIALIST)]
        self._w_mem = [self._delta_scale / (self._ref_mem[j] ** 2) for j in (GATE, SPECIALIST)]

        v_cluster0 = self.replicas * (self.v_scale / (math.sqrt(self.replicas) if self.sqrt_scaling else 1.0))
        if warm_start_load is not None:
            if not memory_priced:
                relaxed = replace(instance, memory=(1e15, 1e15))
                warm = solve(relaxed, warm_start_load)
            else:
                warm = solve(instance, warm_start_load)
            eta0 = (warm.prices.get("gate:slots", 0.0), warm.prices.get("specialist:slots", 0.0))
            kappa0 = (
                (0.0, 0.0)
                if not memory_priced
                else (warm.prices.get("gate:memory", 0.0), warm.prices.get("specialist:memory", 0.0))
            )
        else:
            eta0 = (0.0, 0.0)
            kappa0 = (0.0, 0.0)

        # Warm-start initializes virtual work queues Q(0) so dual prices can adapt both up and down.
        self.virtual_slot_work = [eta0[j] * v_cluster0 / self._w_slot[j] for j in (GATE, SPECIALIST)]
        self.virtual_memory_work = [kappa0[j] * v_cluster0 / self._w_mem[j] for j in (GATE, SPECIALIST)]
        self.last_prices = {
            "gate:slots": eta0[0],
            "specialist:slots": eta0[1],
            "gate:memory": kappa0[0],
            "specialist:memory": kappa0[1],
        }
        self._base_held = tuple(_action_base_held(a, instance) for a in instance.actions)
        self._last_time: float | None = None
        self._scaled_cache_key: tuple[float, float] | None = None
        self._scaled_table: list[tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]] = []

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        if self.track_rate:
            self.rate_tracker.update(snapshot)

    def _get_scaled_table(
        self,
        scales: tuple[float, float],
    ) -> list[tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]]:
        key = (round(scales[0], 3), round(scales[1], 3))
        if key != self._scaled_cache_key:
            self._scaled_table = [
                _scaled_metrics(a, self.instance, key, h)
                for a, h in zip(self.instance.actions, self._base_held, strict=True)
            ]
            self._scaled_cache_key = key
        return self._scaled_table

    def _drain_and_anchor(self, snapshot: ClusterSnapshot) -> tuple[tuple[float, float], tuple[float, float]]:
        now = snapshot.time
        dt = 0.0 if self._last_time is None else max(0.0, now - self._last_time)
        self._last_time = now
        scales = (self.rate_tracker.scales[0], self.rate_tracker.scales[1]) if self.track_rate else (1.0, 1.0)

        v_cluster = self.replicas * (self.v_scale / (math.sqrt(self.replicas) if self.sqrt_scaling else 1.0))
        etas = [0.0, 0.0]
        kappas = [0.0, 0.0]

        for j in (GATE, SPECIALIST):
            b_tot = self.replicas * self.instance.slots[j]
            mu_tot = self.replicas * self.instance.memory[j]
            # Drain virtual work at cluster capacity (slot-s/s and MiB-s/s).
            self.virtual_slot_work[j] = max(0.0, self.virtual_slot_work[j] - b_tot * dt)
            self.virtual_memory_work[j] = max(0.0, self.virtual_memory_work[j] - mu_tot * dt)

            if self.physical_anchor:
                _, waiting, _ = snapshot.tier_states[j]
                if waiting > 0:
                    floor_s = waiting * (self._min_slot[j] / scales[j])
                    floor_f = waiting * (self._min_mem[j] / scales[j])
                    self.virtual_slot_work[j] = max(self.virtual_slot_work[j], floor_s)
                    self.virtual_memory_work[j] = max(self.virtual_memory_work[j], floor_f)

            eff_work_s = max(0.0, self.virtual_slot_work[j] - b_tot * self.target_drain_seconds)
            eff_work_f = max(0.0, self.virtual_memory_work[j] - mu_tot * self.target_drain_seconds)
            etas[j] = (self._w_slot[j] * eff_work_s) / v_cluster
            kappas[j] = (self._w_mem[j] * eff_work_f) / v_cluster if self.memory_priced else 0.0

        self.last_prices = {
            "gate:slots": etas[0],
            "specialist:slots": etas[1],
            "gate:memory": kappas[0],
            "specialist:memory": kappas[1],
        }
        return (etas[0], etas[1]), (kappas[0], kappas[1])

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        self.observe_telemetry(snapshot)
        etas, kappas = self._drain_and_anchor(snapshot)
        raw_scales = (self.rate_tracker.scales[0], self.rate_tracker.scales[1]) if self.track_rate else (1.0, 1.0)
        table = self._get_scaled_table(raw_scales)
        assert self._scaled_cache_key is not None
        scales = self._scaled_cache_key
        cls = _classify(question, self.instance, self.partition_spec)
        candidates = self._actions_by_cls[cls]

        root_n = math.sqrt(self.replicas)
        best_index = 0.0  # Explicit `decline` action in A_{i,0} has index identically 0.0.
        best_action: Action | None = None
        best_work = ((0.0, 0.0), (0.0, 0.0))

        for act_idx, act in candidates:
            val, slot, mem, mem2 = table[act_idx]
            cost = 0.0
            risk_mem = [0.0, 0.0]
            for j in (GATE, SPECIALIST):
                rf = mem[j]
                if self.z_risk > 0.0 and self.memory_priced and mem2[j] > 0.0:
                    sigma_scaled = self._ref_sigma[j] / math.sqrt(scales[j])
                    rf += (self.z_risk / (2.0 * root_n * sigma_scaled)) * mem2[j]
                risk_mem[j] = rf
                cost += etas[j] * slot[j] + kappas[j] * rf
            idx = val - cost
            if idx > best_index or (best_action is not None and math.isclose(idx, best_index, abs_tol=1e-12) and val > best_action.value):
                best_index = idx
                best_action = act
                best_work = (slot, (risk_mem[0], risk_mem[1]))

        if best_action is None:
            return Decision.decline()

        slot_used, mem_used = best_work
        for j in (GATE, SPECIALIST):
            self.virtual_slot_work[j] += slot_used[j]
            self.virtual_memory_work[j] += mem_used[j]
        return Decision.from_action(best_action)


class SlotPriceOnlyPolicy:
    """Single-price generalized c*mu ablation setting KV memory shadow price kappa_j = 0."""

    def __init__(
        self,
        instance: Instance,
        *,
        load: float | None = None,
        replicas: int = 1,
        mode: Literal["fluid", "primal-dual"] = "fluid",
        z: float = 1.0,
        v_scale: float = 2.0,
        partition_spec: PartitionSpec | None = None,
        track_rate: bool = True,
    ) -> None:
        self.name = "slot-only"
        relaxed = replace(instance, memory=(1e15, 1e15))
        if mode == "fluid":
            if load is None:
                raise ValueError("SlotPriceOnlyPolicy(mode='fluid') requires load")
            self._delegate: RoutingPolicy = TwoPriceIndexPolicy(
                relaxed,
                load=load,
                replicas=replicas,
                z=z,
                partition_spec=partition_spec,
                track_rate=track_rate,
                name=self.name,
            )
        else:
            self._delegate = PrimalDualPolicy(
                instance,
                replicas=replicas,
                v_scale=v_scale,
                z_risk=0.0,
                warm_start_load=load,
                memory_priced=False,
                partition_spec=partition_spec,
                track_rate=track_rate,
                name=self.name,
            )

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        self._delegate.observe_telemetry(snapshot)

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        return self._delegate.decide(question, snapshot)


class StaticRandomizedPolicy:
    """Open-loop randomized routing sampling i.i.d. from the fluid LP plan x_{ia} / (rho Lambda_i)."""

    def __init__(
        self,
        instance: Instance,
        *,
        load: float,
        replicas: int = 1,
        z: float = 0.0,
        seed: int = 0,
        partition_spec: PartitionSpec | None = None,
    ) -> None:
        self.name = "static-randomized"
        self.instance = instance
        self.partition_spec = partition_spec
        self._rng = random.Random(f"static-randomized:{seed}")
        sol = solve_margined(instance, load, z=z, replicas=replicas) if z > 0 else solve(instance, load)
        self._cdf: dict[str, list[tuple[float, Decision]]] = {}
        for cls, share in instance.mix.items():
            offered = load * share
            cum = 0.0
            table: list[tuple[float, Decision]] = []
            for act, r in zip(instance.actions, sol.rates):
                if act.cls == cls and r > RATE_FLOOR and offered > 0:
                    cum = min(1.0, cum + r / offered)
                    table.append((cum, Decision.from_action(act)))
            if cum < 1.0 - 1e-12 or not table:
                table.append((1.0, Decision.decline()))
            else:
                table[-1] = (1.0, table[-1][1])
            self._cdf[cls] = table

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        cls = _classify(question, self.instance, self.partition_spec)
        u = self._rng.random()
        for threshold, dec in self._cdf[cls]:
            if u <= threshold:
                return dec
        return self._cdf[cls][-1][1]


class StaticCascadePolicy:
    """Fixed cascade (gate_cap, specialist_cap, referral_threshold) for every arrival."""

    def __init__(
        self,
        instance: Instance | None = None,
        *,
        gate_cap: int = 0,
        specialist_cap: int | None = None,
        referral_threshold: float = 0.5,
    ) -> None:
        self.name = "static-cascade"
        if specialist_cap is None and instance is not None:
            # Select pooled idle-optimal cascade cap from the instance menu.
            cascades = [a for a in instance.actions if a.is_cascade and a.caps[GATE] == gate_cap]
            if cascades:
                by_spec: dict[tuple[int, float], float] = defaultdict(float)
                for a in cascades:
                    assert a.caps[SPECIALIST] is not None
                    tau = 0.5 if a.threshold is None else float(a.threshold)
                    by_spec[a.caps[SPECIALIST], tau] += instance.mix.get(a.cls, 0.0) * a.value
                (best_spec, best_tau) = max(by_spec, key=by_spec.__getitem__)
                specialist_cap, referral_threshold = best_spec, best_tau
        self._decision = Decision.cascade(gate_cap, 4096 if specialist_cap is None else specialist_cap, referral_threshold)

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        return self._decision


class AlwaysSpecialistPolicy:
    """Prediction-free default routing every arrival directly to the specialist at full depth."""

    def __init__(self, cap: int = 4096) -> None:
        self.name = "always-specialist"
        self._decision = Decision.direct_specialist(cap)

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        return self._decision


class AlwaysGatePolicy:
    """Prediction-free baseline routing every arrival directly to the frontline gate."""

    def __init__(self, cap: int = 0) -> None:
        self.name = "always-gate"
        self._decision = Decision.direct_gate(cap)

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        return self._decision


class JoinShortestQueuePolicy:
    """Prediction-free Join-the-Shortest-Queue comparing normalized slot occupancy + backlog."""

    def __init__(
        self,
        *,
        gate_slots: float = 8.0,
        specialist_slots: float = 8.0,
        replicas: int = 1,
        gate_cap: int = 0,
        specialist_cap: int = 4096,
    ) -> None:
        self.name = "jsq"
        self._denom = (replicas * gate_slots, replicas * specialist_slots)
        self._gate_dec = Decision.direct_gate(gate_cap)
        self._spec_dec = Decision.direct_specialist(specialist_cap)

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        (rg, wg, _), (rs, ws, _) = snapshot.tier_states
        load_g = (rg + wg) / self._denom[0]
        load_s = (rs + ws) / self._denom[1]
        return self._gate_dec if load_g <= load_s else self._spec_dec


class LeastKVPolicy:
    """Prediction-free Least-KV-Occupancy baseline comparing live KV fractions."""

    def __init__(self, *, gate_cap: int = 0, specialist_cap: int = 4096) -> None:
        self.name = "least-kv"
        self._gate_dec = Decision.direct_gate(gate_cap)
        self._spec_dec = Decision.direct_specialist(specialist_cap)

    def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
        pass

    def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
        (rg, wg, kv_g), (rs, ws, kv_s) = snapshot.tier_states
        return self._gate_dec if (kv_g, wg, rg) <= (kv_s, ws, rs) else self._spec_dec


def make_policy(
    name: str,
    instance: Instance,
    *,
    load: float,
    replicas: int = 1,
    partition_spec: PartitionSpec | None = None,
    z: float = 1.0,
    v_scale: float = 2.0,
    seed: int = 0,
    specialist_max_cap: int | None = None,
) -> RoutingPolicy:
    """Factory constructing any registered policy by canonical name."""
    spec_caps = [a.cap for a in instance.actions if a.tier == SPECIALIST and a.cap is not None]
    gate_caps = [a.cap for a in instance.actions if a.tier == GATE and a.cap is not None]
    max_spec = (max(spec_caps) if spec_caps else 4096) if specialist_max_cap is None else specialist_max_cap
    min_gate = min(gate_caps) if gate_caps else 0

    if name == "primal-dual":
        return PrimalDualPolicy(
            instance,
            replicas=replicas,
            v_scale=v_scale,
            warm_start_load=load,
            partition_spec=partition_spec,
        )
    if name == "two-price":
        return TwoPriceIndexPolicy(
            instance,
            load=load,
            replicas=replicas,
            z=z,
            partition_spec=partition_spec,
        )
    if name == "slot-only":
        return SlotPriceOnlyPolicy(
            instance,
            load=load,
            replicas=replicas,
            z=z,
            partition_spec=partition_spec,
        )
    if name == "static-randomized":
        return StaticRandomizedPolicy(
            instance,
            load=load,
            replicas=replicas,
            z=0.0,
            seed=seed,
            partition_spec=partition_spec,
        )
    if name == "static-cascade":
        return StaticCascadePolicy(instance, gate_cap=min_gate)
    if name == "always-specialist":
        return AlwaysSpecialistPolicy(cap=max_spec)
    if name == "always-gate":
        return AlwaysGatePolicy(cap=min_gate)
    if name == "jsq":
        return JoinShortestQueuePolicy(
            gate_slots=instance.slots[GATE],
            specialist_slots=instance.slots[SPECIALIST],
            replicas=replicas,
            gate_cap=min_gate,
            specialist_cap=max_spec,
        )
    if name == "least-kv":
        return LeastKVPolicy(gate_cap=min_gate, specialist_cap=max_spec)
    raise ValueError(f"unknown policy name {name!r}; expected one of {POLICY_NAMES}")


def clairvoyant_upper_bound(
    events: Sequence[tuple[float, Mapping[str, Any]]],
    tiers: tuple[TierPhysics, TierPhysics],
    *,
    replicas: int = 1,
    gate_max_cap: int | None = 0,
    specialist_max_cap: int | None = None,
    referral_thresholds: Sequence[float] = (0.5,),
    bound_mode: bool = True,
    delay_cost: float = 0.0,
    fallback_value: float = 0.0,
    duration: float | None = None,
) -> dict:
    """Hindsight fluid upper bound treating each realized trace event as its own singleton class."""
    if not events:
        raise ValueError("clairvoyant_upper_bound requires nonempty events")
    n_events = len(events)
    horizon = (
        duration
        if duration is not None
        else max(events[-1][0] - events[0][0], 1e-6) * (n_events / max(1, n_events - 1))
    )
    if horizon <= 0:
        raise ValueError("horizon duration must be positive")
    load_per_replica = n_events / (horizon * replicas)

    slots = (float(tiers[GATE].max_num_seqs), float(tiers[SPECIALIST].max_num_seqs))
    memory = (
        tiers[GATE].effective_memory_mib(bound_mode),
        tiers[SPECIALIST].effective_memory_mib(bound_mode),
    )

    def single_fp(tier_idx: int, obs: Mapping[str, Any]) -> tuple[float, float, float, float, VisitMoments]:
        p = int(obs["prompt_tokens"])
        z = int(obs.get("completion_tokens", obs.get("tokens")))
        vm = VisitMoments.from_observations(tiers[tier_idx], [p], [z])
        r_full = tiers[tier_idx].rate(slots[tier_idx])
        stall_full = 1.0 if bound_mode else slots[tier_idx]
        s_row, f_full, _ = vm.footprints(r_full, stall_concurrency=stall_full)
        if bound_mode:
            s_held, f_row, f2_row = vm.footprints(tiers[tier_idx].rate(1.0), stall_concurrency=1.0)
        else:
            running = max(1.0, min(slots[tier_idx], memory[tier_idx] * s_row / f_full)) if f_full > 0 else slots[tier_idx]
            s_held, f_row, f2_row = vm.footprints(tiers[tier_idx].rate(running), stall_concurrency=running)
        return s_row, f_row, f2_row, s_held, vm

    # Deduplicate identical question rows in the trace to keep the hindsight LP compact and exact.
    counts_by_qid: dict[str, int] = defaultdict(int)
    rows_by_qid: dict[str, Mapping[str, Any]] = {}
    for _, row in events:
        qid = str(row["id"])
        counts_by_qid[qid] += 1
        rows_by_qid[qid] = row

    mix = {qid: cnt / n_events for qid, cnt in counts_by_qid.items()}
    actions: list[Action] = []

    for qid, row in rows_by_qid.items():
        gate_raw = row["gate"]
        gate_arms = (
            {int(k): v for k, v in gate_raw.items()}
            if "prompt_tokens" not in gate_raw
            else {0: gate_raw}
        )
        if gate_max_cap is not None:
            gate_arms = {c: v for c, v in gate_arms.items() if c <= gate_max_cap}
        gate_arms = {
            c: v
            for c, v in gate_arms.items()
            if tiers[GATE].reserved_mib(int(v["prompt_tokens"]), int(v.get("completion_tokens", v.get("tokens"))))
            <= tiers[GATE].capacity_mib * (1.0 + 1e-12)
        }
        spec_arms = {int(k): v for k, v in row["specialist"].items()}
        if specialist_max_cap is not None:
            spec_arms = {c: v for c, v in spec_arms.items() if c <= specialist_max_cap}
        spec_arms = {
            c: v
            for c, v in spec_arms.items()
            if tiers[SPECIALIST].reserved_mib(
                int(v["prompt_tokens"]), int(v.get("completion_tokens", v.get("tokens")))
            )
            <= tiers[SPECIALIST].capacity_mib * (1.0 + 1e-12)
        }

        gate_fp: dict[int, tuple[float, float, float, float, float, VisitMoments, Mapping[str, Any]]] = {}
        for c, obs in sorted(gate_arms.items()):
            q_val = float(bool(obs["correct"]))
            sr, fr, f2r, sh, vm = single_fp(GATE, obs)
            actions.append(
                Action(
                    cls=qid,
                    caps=(c, None),
                    quality=q_val,
                    value=(q_val - fallback_value) - delay_cost * sh,
                    slot=(sr, 0.0),
                    memory=(fr, 0.0),
                    memory2=(f2r, 0.0),
                    primitives=(vm, None),
                )
            )
            gate_fp[c] = (q_val, sr, fr, f2r, sh, vm, obs)

        spec_fp: dict[int, tuple[float, float, float, float, float, VisitMoments]] = {}
        for c, obs in sorted(spec_arms.items()):
            q_val = float(bool(obs["correct"]))
            sr, fr, f2r, sh, vm = single_fp(SPECIALIST, obs)
            actions.append(
                Action(
                    cls=qid,
                    caps=(None, c),
                    quality=q_val,
                    value=(q_val - fallback_value) - delay_cost * sh,
                    slot=(0.0, sr),
                    memory=(0.0, fr),
                    memory2=(0.0, f2r),
                    primitives=(None, vm),
                )
            )
            spec_fp[c] = (q_val, sr, fr, f2r, sh, vm)

        for gc, (qg, sgr, fgr, fg2r, sgh, vmg, g_obs) in gate_fp.items():
            for tau in referral_thresholds:
                ref = is_unresolved(g_obs, tau)
                if not ref:
                    # Resolved on gate: identical to gate-only action.
                    continue
                for sc, (qs, ssr, fsr, fs2r, ssh, vms) in spec_fp.items():
                    actions.append(
                        Action(
                            cls=qid,
                            caps=(gc, sc),
                            threshold=tau,
                            quality=qs,
                            value=(qs - fallback_value) - delay_cost * (sgh + ssh),
                            slot=(sgr, ssr),
                            memory=(fgr, fsr),
                            memory2=(fg2r, fs2r),
                            referral_prob=1.0,
                            primitives=(vmg, vms),
                        )
                    )

    inst = Instance(
        actions=tuple(actions),
        mix=mix,
        slots=slots,
        memory=memory,
        tiers=tiers,
        bound_mode=bound_mode,
        fallback_value=fallback_value,
        delay_cost=delay_cost,
        partition_scheme="clairvoyant",
    )
    sol = solve(inst, load_per_replica)
    return {
        "load_per_replica": load_per_replica,
        "horizon_seconds": horizon,
        "replicas": replicas,
        "per_replica_value_rate": sol.value,
        "cluster_value_rate": replicas * sol.value,
        "per_arrival_net_value": (replicas * sol.value) / (n_events / horizon),
        "per_arrival_total_welfare": (replicas * sol.value) / (n_events / horizon) + fallback_value,
        "binding": list(sol.binding),
    }
