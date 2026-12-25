"""Coupled dual-resource LLM serving physics, KV paging, and vLLM V1 scheduler observers.

Units are seconds, MiB, and tokens. A visit on tier j with p prompt tokens and Z decoded
tokens allocates 16-token KV pages for its prompt, executes a token-proportional prefill
t_pre(p) = t_0 + p / r_pre, and decodes Z tokens at batch-dependent per-stream rate r_j(N).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
from statistics import fmean, mean, median
from time import monotonic
from typing import Any

import numpy as np

TIERS = ("gate", "specialist")
GATE, SPECIALIST = 0, 1
KINDS = ("slots", "memory")
MIB = 2**20
TOLERANCE = 1e-9

# Measured vLLM V1 A100 prefill / prefix-rebuild throughput (~60 microseconds per token).
DEFAULT_PREFILL_RATE = 1.0 / 60e-6

ALLOCATOR_TRACE_ENV = "TRIAGE_ALLOCATOR_TRACE"
LEGACY_ALLOCATOR_TRACE_ENV = "STAGE1_ALLOCATOR_TRACE"
SCHEDULER_EVENTS_ENV = "TRIAGE_SCHEDULER_EVENTS"
LEGACY_SCHEDULER_EVENTS_ENV = "STAGE1_LIVE_SCHEDULER_EVENTS"


class Incompatible(RuntimeError):
    """The model or serving engine did not satisfy the physical telemetry contract."""


def _check_int(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_float(value: Any, name: str, *, positive: bool = False, allow_inf: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    val = float(value)
    if math.isnan(val) or (math.isinf(val) and (not allow_inf or val < 0)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if val < 0 or (positive and val <= 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}, got {value!r}")
    return val


@dataclass(frozen=True)
class StepLaw:
    """Concave batch decode law r(N) = 1 / (step + slope * N) [tokens / stream-second].

    Total token throughput N r(N) = N / (step + slope * N) is strictly increasing and
    concave in running concurrency N, with elasticity step / (step + slope * N) in (0, 1].
    """

    step: float
    slope: float

    def __post_init__(self) -> None:
        _check_float(self.step, "StepLaw.step", positive=True)
        _check_float(self.slope, "StepLaw.slope", positive=False)

    def __call__(self, running: float) -> float:
        n = _check_float(running, "running concurrency", positive=True)
        return 1.0 / (self.step + self.slope * n)

    def throughput(self, running: float) -> float:
        n = _check_float(running, "running concurrency", positive=True)
        return n / (self.step + self.slope * n)

    def elasticity(self, running: float) -> float:
        n = _check_float(running, "running concurrency", positive=True)
        return self.step / (self.step + self.slope * n)


def capacity_physics(aggregate: Mapping[str, Any]) -> tuple[StepLaw, float]:
    """Fit StepLaw and effective saturation KV factor u from a capacity test aggregate."""
    try:
        if aggregate.get("complete") is not True:
            raise ValueError("capacity aggregate is not complete")
        summaries = [cell["summary"] for cell in aggregate["cells"]]
        points = [
            (
                int(n),
                _check_float(v["seconds"], "seconds at running count", positive=False),
                _check_float(v["tokens_per_stream_second"], "per-stream decode rate", positive=True),
            )
            for summary in summaries
            for n, v in summary["stream_rate_by_running"].items()
        ]
        points = [(n, sec, r) for n, sec, r in points if n >= 1 and sec > 0]
        if len(points) < 2:
            raise ValueError("at least two positive-exposure running counts are required")
        memory_fractions = [
            _check_float(s["mean_kv_fraction"], "mean_kv_fraction", positive=True)
            for s in summaries
            if s.get("binding") == "memory"
        ]
        if not memory_fractions or any(u > 1.0 + TOLERANCE for u in memory_fractions):
            raise ValueError("no valid memory-bound cells in capacity aggregate")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed capacity aggregate: {exc}") from exc

    running, seconds, rates = (np.asarray(col, dtype=float) for col in zip(*points))
    slope, step = np.polyfit(running, 1.0 / rates, 1, w=np.sqrt(seconds))
    if not (step > 0 and slope >= -TOLERANCE):
        raise ValueError(f"capacity decode rates do not follow a nonincreasing StepLaw: step={step}, slope={slope}")
    return StepLaw(float(step), max(0.0, float(slope))), min(1.0, float(fmean(memory_fractions)))


@dataclass(frozen=True)
class TierPhysics:
    """Physical capacity and service-rate law for one serving tier."""

    name: str
    gamma: float
    capacity_mib: float
    setup_seconds: float
    prefill_rate: float
    fixed_mib: float
    block_tokens: int
    max_num_seqs: int
    rate_law: StepLaw | tuple[tuple[int, float], ...]
    memory_factor: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TierPhysics.name must be a nonempty string")
        _check_float(self.gamma, "gamma", positive=True)
        _check_float(self.capacity_mib, "capacity_mib", positive=True)
        _check_float(self.setup_seconds, "setup_seconds", positive=False)
        _check_float(self.prefill_rate, "prefill_rate", positive=True, allow_inf=True)
        _check_float(self.fixed_mib, "fixed_mib", positive=False)
        _check_int(self.block_tokens, "block_tokens", 1)
        _check_int(self.max_num_seqs, "max_num_seqs", 1)
        u = _check_float(self.memory_factor, "memory_factor", positive=True)
        if u > 1.0 + TOLERANCE:
            raise ValueError(f"memory_factor must be in (0, 1], got {self.memory_factor!r}")
        if not isinstance(self.rate_law, StepLaw):
            if not isinstance(self.rate_law, tuple) or not self.rate_law:
                raise ValueError("rate_law must be a StepLaw or nonempty tuple of (batch, rate) knots")
            prev = 0
            for batch, rate in self.rate_law:
                _check_int(batch, "knot batch size", 1)
                _check_float(rate, "knot decode rate", positive=True)
                if batch <= prev:
                    raise ValueError("rate_law knots must have strictly increasing batch sizes")
                prev = batch

    @classmethod
    def from_probe(
        cls,
        probe: Mapping[str, Any],
        *,
        name: str = "tier",
        capacity_aggregate: Mapping[str, Any] | None = None,
        max_num_seqs: int | None = None,
        pool_fraction: float = 1.0,
        memory_factor: float | None = None,
        prefill_rate: float | None = None,
    ) -> TierPhysics:
        slots = _check_int(
            probe["max_num_seqs"] if max_num_seqs is None else max_num_seqs,
            "max_num_seqs",
            1,
        )
        frac = _check_float(pool_fraction, "pool_fraction", positive=True)
        if frac > 1.0 + TOLERANCE and max_num_seqs is None:
            # Allow pool_fraction > 1 in synthetic scaling studies, require positive.
            pass
        raw_prefill = probe.get("prefill_rate") if prefill_rate is None else prefill_rate
        eff_prefill = (
            DEFAULT_PREFILL_RATE
            if raw_prefill is None
            else _check_float(raw_prefill, "prefill_rate", positive=True, allow_inf=True)
        )
        raw_setup = _check_float(probe["setup_seconds"], "setup_seconds", positive=False)
        if "setup_ttft_32_prompt_seconds" in probe and prefill_rate is None and "prefill_rate" not in probe:
            # Keep total TTFT on the probed 32-token synthetic prompt exact.
            setup = max(0.0, raw_setup - (0.0 if math.isinf(eff_prefill) else 32.0 / eff_prefill))
        else:
            setup = raw_setup

        law: StepLaw | tuple[tuple[int, float], ...]
        measured_u = 1.0
        if capacity_aggregate is not None:
            law, measured_u = capacity_physics(capacity_aggregate)
        else:
            raw_knots = probe.get("measured_rates") or probe.get("rate_by_batch")
            if not isinstance(raw_knots, Mapping) or not raw_knots:
                raise ValueError("probe requires measured_rates or rate_by_batch")
            parsed: dict[int, float] = {}
            for key, val in raw_knots.items():
                b = int(key)
                if str(b) != str(key) or b < 1:
                    raise ValueError(f"invalid batch size key {key!r}")
                parsed[b] = _check_float(val, "measured decode rate", positive=True)
            law = tuple(sorted(parsed.items()))

        u = measured_u if memory_factor is None else _check_float(memory_factor, "memory_factor", positive=True)
        return cls(
            name=name,
            gamma=_check_float(probe["gamma_mib_per_token"], "gamma_mib_per_token", positive=True),
            capacity_mib=_check_float(probe["capacity_mib"], "capacity_mib", positive=True) * frac,
            setup_seconds=setup,
            prefill_rate=eff_prefill,
            fixed_mib=_check_float(probe.get("fixed_mib_per_sequence", 0.0), "fixed_mib_per_sequence"),
            block_tokens=_check_int(probe.get("block_tokens", 16), "block_tokens", 1),
            max_num_seqs=slots,
            rate_law=law,
            memory_factor=u,
        )

    def rate(self, running: float, *, speed_scale: float = 1.0) -> float:
        n = _check_float(running, "running concurrency", positive=True)
        scale = _check_float(speed_scale, "speed_scale", positive=True)
        if isinstance(self.rate_law, StepLaw):
            base = self.rate_law(n)
        else:
            xs, ys = zip(*self.rate_law)
            base = float(np.interp(n, xs, ys))
        return scale * base

    def throughput_elasticity(self, running: float) -> float:
        """Elasticity d log(N r(N)) / d log N at running concurrency N."""
        n = _check_float(running, "running concurrency", positive=True)
        if isinstance(self.rate_law, StepLaw):
            return self.rate_law.elasticity(n)
        delta = max(1e-4, 1e-3 * n)
        lo = max(1.0, n - delta)
        hi = n + delta
        if hi == lo:
            return 1.0
        g_lo = lo * self.rate(lo)
        g_hi = hi * self.rate(hi)
        return max(0.0, min(1.0, math.log(g_hi / g_lo) / math.log(hi / lo)))

    def prefill_seconds(self, tokens: int) -> float:
        n = _check_int(tokens, "prefill tokens", 0)
        extra = 0.0 if math.isinf(self.prefill_rate) else n / self.prefill_rate
        return self.setup_seconds + extra

    def reserved_mib(self, prompt_tokens: int, generated_tokens: int = 0) -> float:
        total = _check_int(prompt_tokens, "prompt_tokens", 0) + _check_int(generated_tokens, "generated_tokens", 0)
        pages = (total + self.block_tokens - 1) // self.block_tokens if total > 0 else 0
        return self.fixed_mib + self.gamma * self.block_tokens * pages

    def effective_memory_mib(self, bound_mode: bool = False) -> float:
        return self.capacity_mib if bound_mode else self.memory_factor * self.capacity_mib


def tiers_from_probe(
    physics_report: Mapping[str, Any],
    *,
    capacity_aggregate: Mapping[str, Any] | None = None,
    gate_slots: int | None = None,
    specialist_slots: int | None = None,
    gate_pool_fraction: float = 1.0,
    specialist_pool_fraction: float = 1.0,
    memory_factor: float | None = None,
    prefill_rate: float | None = None,
) -> tuple[TierPhysics, TierPhysics]:
    """Construct (gate, specialist) TierPhysics from a physics report and optional capacity test."""
    if physics_report.get("compatible") is not True:
        raise ValueError("a compatible measured physics report is required")
    _, measured_u = capacity_physics(capacity_aggregate) if capacity_aggregate is not None else (None, 1.0)
    u = measured_u if memory_factor is None else memory_factor
    gate = TierPhysics.from_probe(
        physics_report["tiers"]["gate"],
        name="gate",
        max_num_seqs=gate_slots,
        pool_fraction=gate_pool_fraction,
        memory_factor=u,
        prefill_rate=prefill_rate,
    )
    specialist = TierPhysics.from_probe(
        physics_report["tiers"]["specialist"],
        name="specialist",
        capacity_aggregate=capacity_aggregate,
        max_num_seqs=specialist_slots,
        pool_fraction=specialist_pool_fraction,
        memory_factor=u,
        prefill_rate=prefill_rate,
    )
    return gate, specialist


@dataclass(frozen=True)
class VisitMoments:
    """Rate-free joint sample moments of (prompt_tokens, decoded_tokens) on one tier."""

    n: int
    tau_pre: float
    mu_pre1: float
    mu_pre2: float
    alpha0: float
    alpha1: float
    alpha2: float
    max_z: int
    max_mib: float
    mean_prompt_tokens: float = 0.0
    mean_m0_mib: float = 0.0
    mean_z2: float = 0.0
    mean_z3: float = 0.0
    mean_pz: float = 0.0

    def __post_init__(self) -> None:
        _check_int(self.n, "VisitMoments.n", 1)
        for field_name in ("tau_pre", "mu_pre1", "mu_pre2", "alpha0", "alpha1", "alpha2", "max_mib"):
            _check_float(getattr(self, field_name), f"VisitMoments.{field_name}", positive=False)
        _check_int(self.max_z, "VisitMoments.max_z", 0)

    @classmethod
    def from_observations(
        cls,
        tier: TierPhysics,
        prompts: Sequence[int],
        outputs: Sequence[int],
    ) -> VisitMoments:
        if len(prompts) != len(outputs) or not prompts:
            raise ValueError("prompts and outputs must be nonempty sequences of equal length")
        tau_list, mp1_list, mp2_list = [], [], []
        a0_list, a1_list, a2_list = [], [], []
        m0_list, z2_list, z3_list, pz_list, peak_list = [], [], [], [], []
        max_z = 0
        for raw_p, raw_z in zip(prompts, outputs, strict=True):
            p = _check_int(raw_p, "prompt_tokens", 0)
            z = _check_int(raw_z, "completion_tokens", 0)
            m0 = tier.reserved_mib(p, 0)
            t_pre = tier.prefill_seconds(p)
            tau_list.append(t_pre)
            mp1_list.append(m0 * t_pre)
            mp2_list.append(m0 * m0 * t_pre)
            a0_list.append(float(z))
            a1_list.append(m0 * z + 0.5 * tier.gamma * z * z)
            a2_list.append(((m0 + tier.gamma * z) ** 3 - m0**3) / (3.0 * tier.gamma))
            m0_list.append(m0)
            z2_list.append(float(z * z))
            z3_list.append(float(z**3))
            pz_list.append(float(p * z))
            peak_list.append(tier.reserved_mib(p, z))
            if z > max_z:
                max_z = z
        return cls(
            n=len(prompts),
            tau_pre=fmean(tau_list),
            mu_pre1=fmean(mp1_list),
            mu_pre2=fmean(mp2_list),
            alpha0=fmean(a0_list),
            alpha1=fmean(a1_list),
            alpha2=fmean(a2_list),
            max_z=max_z,
            max_mib=max(peak_list),
            mean_prompt_tokens=fmean(prompts),
            mean_m0_mib=fmean(m0_list),
            mean_z2=fmean(z2_list),
            mean_z3=fmean(z3_list),
            mean_pz=fmean(pz_list),
        )

    def footprints(self, rate: float, *, stall_concurrency: float = 1.0) -> tuple[float, float, float]:
        """Return (S [s], F [MiB s], F_2 [MiB^2 s]) at decode rate r and prefill-stall concurrency."""
        r = _check_float(rate, "decode rate", positive=True)
        n_stall = _check_float(stall_concurrency, "stall_concurrency", positive=True)
        if n_stall < 1.0 - TOLERANCE:
            raise ValueError(f"stall_concurrency must be >= 1.0, got {stall_concurrency!r}")
        extra_stall = max(0.0, n_stall - 1.0) * self.tau_pre
        mean_dec_m1 = (
            self.alpha1 / self.alpha0
            if self.alpha0 > 0
            else (self.mu_pre1 / self.tau_pre if self.tau_pre > 0 else 0.0)
        )
        mean_dec_m2 = (
            self.alpha2 / self.alpha0
            if self.alpha0 > 0
            else (self.mu_pre2 / self.tau_pre if self.tau_pre > 0 else 0.0)
        )
        slot_s = n_stall * self.tau_pre + self.alpha0 / r
        mem_f = self.mu_pre1 + extra_stall * mean_dec_m1 + self.alpha1 / r
        mem_f2 = self.mu_pre2 + extra_stall * mean_dec_m2 + self.alpha2 / r
        return slot_s, mem_f, mem_f2


# --- Hardware Probe Geometry & Scheduler Event Helpers ---

PROBE_BATCHES = (1, 2, 4, 8)
PROBE_REPEATS = 2
DISCOVERY_BYTES = 8 * 2**30


def pool_geometry(total: int, idle_free: int, tensors: Sequence[int], groups: Sequence[Mapping[str, Any]]) -> dict:
    """Validate uniform physical block slicing on one GPU allocator pool."""
    if total < 2 or idle_free != total - 1 or not tensors or any(n <= 0 or n % total for n in tensors):
        raise Incompatible("cannot map allocator block IDs to uniform physical tensor slices")
    if not groups or any(g["block_tokens"] < 1 for g in groups):
        raise Incompatible("missing allocator group geometry")
    return {
        "total_blocks": total,
        "allocatable_blocks": idle_free,
        "tensor_bytes": list(tensors),
        "bytes_per_block": sum(tensors) // total,
        "groups": [dict(g) for g in groups],
    }


def describe_group(group: Any, kind: str) -> dict:
    spec = group.kv_cache_spec
    desc = {
        "kind": kind,
        "block_tokens": spec.block_size,
        "layers": len(group.layer_names),
        "padded_bytes_per_layer_page": spec.page_size_bytes,
    }
    if kind == "full_attention":
        desc["logical_bytes_per_layer_page"] = spec.real_page_size_bytes
    elif kind == "mamba":
        desc["logical_bytes_per_layer_page"] = sum(
            math.prod(shape) * dtype.itemsize for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
        )
    return desc


def attention_page(pool: Mapping[str, Any], hybrid: bool = False) -> int:
    groups = pool["groups"]
    kinds = {g["kind"] for g in groups}
    expected = {"full_attention", "mamba"} if hybrid else {"full_attention"}
    if kinds != expected:
        raise Incompatible(f"unexplained allocator group kinds: {sorted(kinds)}")
    sizes = {g["block_tokens"] for g in groups if g["kind"] == "full_attention"}
    if len(sizes) != 1:
        raise Incompatible("no single attention page length for this serving layout")
    return int(sizes.pop())


def probe_lengths(page: int, context: int) -> list[int]:
    return sorted(
        {
            n
            for n in (32, page - 1, page, page + 1, 2 * page - 1, 2 * page, 4 * page, context // 4, context // 2, context - 32)
            if 1 <= n <= context - 32
        }
    )


def constrained_bytes(pool: Mapping[str, Any], singleton_peaks: Sequence[int], repeats: int = PROBE_REPEATS) -> int:
    if len(singleton_peaks) != repeats or len(set(singleton_peaks)) != 1 or min(singleton_peaks) <= 0:
        raise Incompatible("full-context singleton high-water mark did not repeat")
    return int((1 + 2 * singleton_peaks[0]) * pool["bytes_per_block"])


def fit_growth(pool: Mapping[str, Any], waves: Sequence[tuple[int, Sequence[Mapping[str, Any]]]], hybrid: bool, context: int) -> dict:
    """Audit active allocated KV pages against page-rounded token lengths."""
    page = attention_page(pool, hybrid)
    groups = pool["groups"]
    points, firsts = [], []
    crosses: set[int] = set()
    replicates: dict[int, list[int]] = {}
    fixed: set[tuple[int, ...]] = set()
    for prompt, rows in waves:
        seq = []
        for row in rows:
            if not row["running"]:
                continue
            if row["running"] != 1 or row["waiting"] or row["denials"] or row["preemptions"]:
                raise Incompatible("singleton allocation was not isolated")
            x, _, counts = row["seq"][0]
            if len(counts) != len(groups) or sum(counts) != row["used"]:
                raise Incompatible("per-sequence pages do not reconcile to occupied pool blocks")
            if any(n != math.ceil(x / page) for n, g in zip(counts, groups) if g["kind"] == "full_attention"):
                raise Incompatible("attention pages disagree with observed token boundaries")
            recurrent = tuple(n for n, g in zip(counts, groups) if g["kind"] == "mamba")
            if any(n <= 0 for n in recurrent):
                raise Incompatible("missing active recurrent state")
            fixed.add(recurrent)
            seq.append((x, row["used"]))
        if not seq or not any(x == prompt for x, _ in seq):
            raise Incompatible("no aligned end-of-prefill observation")
        at_prompt = next(p for p in seq if p[0] == prompt)
        firsts.append(at_prompt)
        replicates.setdefault(prompt, []).append(at_prompt[1])
        crosses.update(
            x for (x, y), (xx, yy) in zip(seq, seq[1:]) if x >= prompt and xx == x + 1 and yy > y and x % page == 0
        )
        points.extend(seq)
    if (
        len(fixed) != 1
        or len(crosses) < 2
        or set(replicates) != set(probe_lengths(page, context))
        or any(len(v) != PROBE_REPEATS or len(set(v)) != 1 for v in replicates.values())
        or max((x for x, _ in points), default=0) < context - 1
    ):
        raise Incompatible("unidentified fixed state, nonrepeated lengths, or insufficient decode boundary range")
    xs = [math.ceil(x / page) * page for x, _ in firsts]
    ys = [y for _, y in firsts]
    if len(set(xs)) < 4 or max(ys) - min(ys) < 3:
        raise Incompatible("cannot resolve growing occupancy above page quantization")
    mx, my = mean(xs), mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    intercept = my - slope * mx
    residual = max(abs(y - intercept - slope * (math.ceil(x / page) * page)) for x, y in points)
    fixed_blocks = sum(fixed.pop())
    if slope <= 0 or residual > 1e-6 or abs(intercept - fixed_blocks) > 1e-6:
        raise Incompatible("rounded-token residuals or fitted intercept cannot be explained by observed groups")
    scale = pool["bytes_per_block"] / MIB
    return {
        "gamma_mib_per_token": slope * scale,
        "fixed_mib_per_sequence": fixed_blocks * scale,
        "capacity_mib": pool["allocatable_blocks"] * scale,
        "block_tokens": page,
        "growth_fit": {
            "method": "OLS on repeated end-of-prefill points vs page-rounded tokens",
            "measured_prompts": replicates,
            "allocated_decode_boundaries": sorted(crosses),
            "resident_range": [min(x for x, _ in points), max(x for x, _ in points)],
            "observations": len(points),
            "fixed_blocks": fixed_blocks,
            "max_rounded_residual_blocks": residual,
            "max_unrounded_residual_mib": max(abs(y - intercept - slope * x) for x, y in points) * scale,
        },
    }


def decode_window(rows: Sequence[Mapping[str, Any]], batch: int) -> dict:
    def decoding(r: Mapping[str, Any]) -> bool:
        return (
            r["running"] == batch
            and len(r["seq"]) == batch
            and not r["waiting"]
            and not r["preemptions"]
            and all(scheduled == 1 and x > 32 for x, scheduled, _ in r["seq"])
        )

    intervals = [s["t"] - r["t"] for r, s in zip(rows, rows[1:]) if decoding(r) and decoding(s)]
    if any(dt <= 0 for dt in intervals):
        raise Incompatible("nonpositive scheduler time interval")
    return {
        "intervals": len(intervals),
        "seconds": sum(intervals),
        "max_running": max((r["running"] for r in rows), default=0),
    }


def fit_rates(windows: Mapping[int, Sequence[Mapping[str, Any]]], batches: Sequence[int] = PROBE_BATCHES) -> tuple[dict[str, float], dict[int, float]]:
    measured: dict[int, float] = {}
    for b in batches:
        samples = windows.get(b, ())
        if len(samples) == PROBE_REPEATS and all(s["intervals"] >= 16 and s["seconds"] > 0 for s in samples):
            measured[b] = median(s["intervals"] / s["seconds"] for s in samples)
    max_b = max(batches)
    if 1 not in measured or max_b not in measured:
        raise Incompatible(f"batch 1 or {max_b} lacks sustained per-stream decode samples")
    values: dict[str, float] = {}
    for b in range(1, max_b + 1):
        lo = max(k for k in measured if k <= b)
        hi = min(k for k in measured if k >= b)
        values[str(b)] = measured[lo] if lo == hi else measured[lo] + (measured[hi] - measured[lo]) * (b - lo) / (hi - lo)
    return values, measured


def pressure_summary(rows: Sequence[Mapping[str, Any]], pool: Mapping[str, Any]) -> dict:
    denom = pool["allocatable_blocks"]
    preemptions = sum(r["preemptions"] for r in rows)
    denials = sum(r["denials"] for r in rows)
    return {
        "max_running": max(r["running"] for r in rows),
        "max_waiting": max(r["waiting"] for r in rows),
        "peak_kv_fraction": max(r["used"] for r in rows) / denom,
        "seconds_near_exhaustion": sum(s["t"] - r["t"] for r, s in zip(rows, rows[1:]) if r["used"] / denom >= 0.9),
        "preemptions": preemptions,
        "allocation_denials": denials,
        "observed_allocator_contention": bool(denials or preemptions),
    }


def summarize_scheduler_events(path: Path | None, start: float, end: float) -> dict:
    """Summarize sparse scheduler denial, preemption, and resume events in [start, end]."""
    if path is None:
        return {"status": "missing", "reason": "no scheduler observer"}
    denials = preemptions = 0
    blocked: list[float] = []
    try:
        with path.open(encoding="utf-8") as file:
            if not file.readline().endswith("\n"):
                raise ValueError("missing pool header")
            for line in file:
                if not line.endswith("\n"):
                    raise ValueError("partial scheduler event")
                match json.loads(line):
                    case [t, "deny"] if math.isfinite(t):
                        denials += int(start <= t <= end)
                    case [t, "preempt"] if math.isfinite(t):
                        preemptions += int(start <= t <= end)
                    case [t, "resume", since] if math.isfinite(since) and math.isfinite(t) and since <= t:
                        if start <= since <= t <= end:
                            blocked.append(t - since)
                    case _:
                        raise ValueError("invalid scheduler event")
        if len(blocked) > preemptions:
            raise ValueError("more resumes than preemptions in window")
    except (OSError, ValueError, TypeError):
        return {"status": "missing", "reason": "scheduler event stream unreadable or incomplete"}
    total = math.fsum(blocked) if blocked else None
    return {
        "status": "observed",
        "allocation_denials": denials,
        "preemptions": preemptions,
        "unresumed_n": preemptions - len(blocked),
        "preemption_blocked": {
            "n": len(blocked),
            "sum_seconds": total,
            "mean_seconds": total / len(blocked) if total is not None else None,
            "max_seconds": max(blocked, default=None),
        },
    }


def __getattr__(name: str) -> Any:
    """Lazily expose vLLM V1 scheduler observers so CPU/OR workflows never import vLLM/CUDA."""
    if name not in ("AllocatorObserverScheduler", "EventObserverScheduler"):
        raise AttributeError(name)
    from vllm.v1.core.sched.scheduler import Scheduler  # type: ignore[import-not-found]
    from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind  # type: ignore[import-not-found]

    if name == "AllocatorObserverScheduler":

        class AllocatorObserverScheduler(Scheduler):
            """Per-step vLLM V1 allocator and scheduled-token observer."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                trace_path = os.environ.get(ALLOCATOR_TRACE_ENV) or os.environ[LEGACY_ALLOCATOR_TRACE_ENV]
                mgr = self.kv_cache_manager
                cfg = mgr.kv_cache_config
                pool = mgr.block_pool
                self._trace = Path(trace_path).open("x", encoding="utf-8", buffering=256 * 1024)
                self._budget = pool.get_num_free_blocks()
                geometry = pool_geometry(
                    cfg.num_blocks,
                    self._budget,
                    [t.size for t in cfg.kv_cache_tensors],
                    [describe_group(g, get_kv_cache_spec_kind(g.kv_cache_spec).value) for g in cfg.kv_cache_groups],
                )
                self._trace.write(json.dumps(geometry) + "\n")
                self._trace.flush()
                self._denials = 0
                self._native_allocate = mgr.allocate_slots
                mgr.allocate_slots = self._observe_allocation

            def _observe_allocation(self, *args: Any, **kwargs: Any) -> Any:
                result = self._native_allocate(*args, **kwargs)
                self._denials += int(result is None)
                return result

            def schedule(self) -> Any:
                self._denials = 0
                out = super().schedule()
                mgr = self.kv_cache_manager
                seq = [
                    (
                        r.num_computed_tokens,
                        out.num_scheduled_tokens.get(r.request_id, 0),
                        [sum(not b.is_null for b in grp) for grp in mgr.get_blocks(r.request_id).blocks],
                    )
                    for r in self.running
                ]
                if seq or self.waiting or self.skipped_waiting or out.preempted_req_ids:
                    self._trace.write(
                        json.dumps(
                            {
                                "t": monotonic(),
                                "running": len(seq),
                                "waiting": len(self.waiting) + len(self.skipped_waiting),
                                "preemptions": len(out.preempted_req_ids or ()),
                                "denials": self._denials,
                                "used": self._budget - mgr.block_pool.get_num_free_blocks(),
                                "seq": seq,
                            }
                        )
                        + "\n"
                    )
                return out

            def update_from_output(self, *args: Any, **kwargs: Any) -> Any:
                out = super().update_from_output(*args, **kwargs)
                if not self.get_num_unfinished_requests():
                    self._trace.write(
                        json.dumps(
                            {
                                "t": monotonic(),
                                "running": 0,
                                "waiting": 0,
                                "preemptions": 0,
                                "denials": 0,
                                "used": self._budget - self.kv_cache_manager.block_pool.get_num_free_blocks(),
                                "seq": [],
                            }
                        )
                        + "\n"
                    )
                    self._trace.flush()
                return out

        AllocatorObserverScheduler.__qualname__ = name
        globals()[name] = AllocatorObserverScheduler
        return AllocatorObserverScheduler

    class EventObserverScheduler(Scheduler):
        """Low-overhead sparse denial/preemption/resume observer for live benchmarks."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if self.use_v2_model_runner or self.scheduler_config.async_scheduling:
                raise ValueError("live scheduler observation requires synchronous legacy V1")
            events_path = os.environ.get(SCHEDULER_EVENTS_ENV) or os.environ[LEGACY_SCHEDULER_EVENTS_ENV]
            mgr = self.kv_cache_manager
            cfg = mgr.kv_cache_config
            geometry = pool_geometry(
                cfg.num_blocks,
                mgr.block_pool.get_num_free_blocks(),
                [t.size for t in cfg.kv_cache_tensors],
                [describe_group(g, get_kv_cache_spec_kind(g.kv_cache_spec).value) for g in cfg.kv_cache_groups],
            )
            self._events_path = Path(events_path)
            self._events_file = self._events_path.open("x", encoding="utf-8", buffering=1)
            self._events_file.write(json.dumps(geometry) + "\n")
            self._preempted_at: dict[str, float] = {}
            self._native_allocate = mgr.allocate_slots
            mgr.allocate_slots = self._observe_allocation

        def _event(self, *fields: Any) -> None:
            if not self._events_file.closed:
                try:
                    self._events_file.write(json.dumps(fields) + "\n")
                except OSError:
                    logging.getLogger(__name__).warning("scheduler event write failed", exc_info=True)
                    try:
                        self._events_file.close()
                    except OSError:
                        pass
                    try:
                        self._events_path.unlink(missing_ok=True)
                    except OSError:
                        pass

        def _observe_allocation(self, *args: Any, **kwargs: Any) -> Any:
            result = self._native_allocate(*args, **kwargs)
            if result is None:
                self._event(monotonic(), "deny")
            return result

        def _preempt_request(self, request: Any, timestamp: Any) -> Any:
            result = super()._preempt_request(request, timestamp)
            now = monotonic()
            self._preempted_at[request.request_id] = now
            self._event(now, "preempt")
            return result

        def schedule(self) -> Any:
            result = super().schedule()
            if self._preempted_at and (resumed := result.scheduled_cached_reqs.resumed_req_ids):
                now = monotonic()
                for request_id in resumed:
                    if (since := self._preempted_at.pop(request_id, None)) is not None:
                        self._event(now, "resume", since)
            return result

        def _free_request(self, request: Any, delay_free_blocks: bool = False) -> Any:
            result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
            if self._preempted_at:
                self._preempted_at.pop(request.request_id, None)
            return result

    EventObserverScheduler.__qualname__ = name
    globals()[name] = EventObserverScheduler
    return EventObserverScheduler
