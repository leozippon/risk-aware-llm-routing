# Dual-resource operations research control for LLM routing and reasoning depth

This repository implements the theoretical solver, discrete-event simulator, live vLLM evaluation runner, and Zenith cluster workflows for the revision of MSOM-2026-0277 ([revision-map.md](docs/revision-map.md)). The earlier submission snapshot is preserved at tag [review-version-2026-02-09](https://github.com/leozippon/risk-aware-llm-routing/tree/review-version-2026-02-09).

## Operational problem and core results

An automatic LLM endpoint assigns each arriving request a model tier (fast gatekeeper or reasoning specialist), a reasoning token cap, and optionally a conditional gate-to-specialist referral. Continuous-batching engines enforce two coupled limits per tier: sequence slots \(B_j = n b_j\) and KV-cache memory \(M_j = n \mu_j\) that grows linearly as each request decodes. Because memory accumulates over service, slot demand scales with \(E[Z]\), mean KV demand scales with \(E[Z^2]\), and KV occupancy variance scales with \(E[Z^3]\).

The [problem formulation](docs/problem-formulation.md) and [proofs](docs/theory-proofs.md) establish four structural and algorithmic results without black-box neural RL or trained neural routers:

- Finite-\(n\) fluid upper bound and moment hierarchy (T1, T5). Sample-path area conservation proves \(W \le n V^*_{\text{bound}}(\rho)\) under batch-dependent decode rates \(r_j(N)\) and prefill stalls, and proves that finite reasoning caps restore \(\sqrt{n}\) KV concentration under heavy-tailed (\(2 < \alpha < 3\)) lengths.
- Four-phase reasoning cap and hardware kink pinning (T2, T3, Prop 10). Growing KV (\(\gamma > 0\)) creates a unique balance cap \(\bar\ell\) solving \(f(\bar\ell) = \tilde\mu/b\). On the specialist-saturated plateau between specialist and gate saturation, the optimal cap is pinned at \(\bar\ell\) across an open elasticity band, insensitive to load, delay cost, and local quality perturbations. Memory-bound compression is strictly slower than slot-bound compression, and multi-class heterogeneity can reverse both cap monotonicity and slot-vs-memory binding order.
- Non-monotone cascading (T4). Optimal gate-to-specialist cascading rises from zero at light load as the specialist fills, then decays after gate saturation.
- Closed-loop dual-resource Lyapunov control (Prop 6, 11, 12) and zero-ML partitions (Prop 9). An \(O(1)\)-per-arrival virtual-work primal-dual controller (`PrimalDualPolicy`) coupled with online token-rate tracking (`RateTracker`) and Bernstein third-moment risk pricing achieves an \(O(\sqrt{n})\) optimality gap and \(O(1/\sqrt{n})\) drain-time backlog without knowing arrival rates or traffic mix. Nested deterministic prompt partitions (`blind`, `geometry`, `domain`, `domain_length`) isolate the exact dual value of request information \(V^*(\mathcal P_f) - V^*(\mathcal P_c)\).

## Verified A100 hardware and out-of-sample evidence

- [Allocator physics and live preemption](docs/results/allocator-physics.md): Measured active 16-token KV page growth on A100-80GB under vLLM 0.22.0 (`0.109375` MiB/tok on Qwen3-1.7B, `0.140625` MiB/tok on Qwen3-8B), documented up to 40% inter-run GPU speed drift across allocations (motivating online `RateTracker`), and measured live eviction rebuild at ~60 µs/tok via prefill rather than re-decode.
- [Slot, KV-memory and open-loop T5 variance validation](docs/results/capacity-validation.md): All 16 closed-loop `(slots, KV pool, cap)` cells on Qwen3-8B matched \(n^* = \min(B, M/f)\) within 15% and matched predicted binding resources (0.8% cross-GPU concurrency spread despite 10%–16% speed variation); live open-loop Poisson arrivals verified \(\lambda F\) mean KV within 0.2%–4.9% and \(\lambda F_2\) variance within 2.2%–22.9% across unsaturated cells (3.7x–4.6x naive \(E[Z]^3\) underprediction; 12/12 cells supported in 2,000-arrival DES).
- [Answer elicitation and held-out panel verification](docs/results/answer-elicitation.md): Resolved Qwen3 BPE boundary collisions (`<answer` vs `<answer>`) across 10,080 graded visits on the disjoint 420-question `dev-final` and `heldout-final` panels, confirming <5% fast-gate parse failure (`3.40%` dev, `4.83%` held-out) and +40.24 pp [+35.10, +45.38] out-of-sample specialist reasoning gain from cap 0 to 4,096.
- [Fluid phase diagram and zero-ML partition value](docs/results/phase-diagram.md): Verified 73.7x–77.2x fast-gate capacity expansion, dimensionless \(M/B\) balance-cap invariance within 1 token, \(k(\bar\ell)/f(\bar\ell) \in [1.09, 3.04]\), non-monotone rise-then-fall cascade shares, and zero-ML `geometry` matching oracle `domain_length` to five decimal places while outperforming oracle `domain` alone.
- [Live two-A100 and many-server policy benchmarks](docs/results/policy-benchmark.md): Across 14 live two-A100 out-of-sample cells (`2,240` requests, zero censored), dual-price policies eliminated all `372–398` live KV preemptions suffered by `slot-only` (\(\kappa = 0\)) to deliver 6.8x–7.3x higher 30 s SLO goodput (`61–299` µs decision time), `primal-dual` achieved 0 live preemptions and #1 SLO goodput (`0.149`/s) under a 6.25x traffic burst, paired DES matched live A100 welfare down to `0.0006`, and out-of-sample scaling across \(n = 1..64\) replicas reached 92.7% of the Theorem 1 fluid upper bound.

## Repository layout

- `src/triage/`: nine acyclic core modules (`physics.py`, `judge.py`, `benchmark.py`, `serving.py`, `analysis.py`, `fluid.py`, `policy.py`, `simulation.py`, `live.py`).
- `scripts/`: seven semantic CLI entry points (`setup-judge.py`, `build-benchmark.py`, `probe-physics.py`, `collect-panel.py`, `verify-capacity.py`, `compute-phase-map.py`, `run-routing.py`) plus hardened low-priority Zenith zone-5 runners (`zenith-job.sh`, `zenith-entry.sh`).
- `tests/`: nine matching unit and integration test modules (`tests/test_*.py`).
- `docs/`: [summary.md](docs/summary.md), [problem-formulation.md](docs/problem-formulation.md), [theory-proofs.md](docs/theory-proofs.md), [validation-protocol.md](docs/validation-protocol.md), [revision-map.md](docs/revision-map.md), [results/](docs/results/), and [logbook/](docs/logbook/).

## Quick start

```bash
python3 -m pip install -e '.[data,test]'
python3 -m pytest -q
```

See [docs/validation-protocol.md](docs/validation-protocol.md) for the full V1/V2/V3 simulation and Zenith A100 execution commands. Model weights, private question labels, WASI judge binaries, and raw run logs are stored outside the repository.
