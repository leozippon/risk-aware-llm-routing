# Dual-resource operations research control for LLM routing and reasoning depth

This repository implements the theoretical solver, discrete-event simulator, live vLLM evaluation runner, and Zenith cluster workflows for the revision of MSOM-2026-0277. The earlier submission snapshot is preserved at tag [review-version-2026-02-09](https://github.com/leozippon/risk-aware-llm-routing/tree/review-version-2026-02-09).

## Operational problem and core results

An automatic LLM endpoint assigns each arriving request a model tier (fast gatekeeper or reasoning specialist), a reasoning token cap, and optionally a conditional gate-to-specialist referral. Continuous-batching engines enforce two coupled limits per tier: sequence slots \(B_j = n b_j\) and KV-cache memory \(M_j = n \mu_j\) that grows linearly as each request decodes. Because memory accumulates over service, slot demand scales with \(E[Z]\), mean KV demand scales with \(E[Z^2]\), and KV occupancy variance scales with \(E[Z^3]\).

The [problem formulation](docs/problem-formulation.md) and [proofs](docs/theory-proofs.md) establish four structural and algorithmic results without black-box neural RL or trained neural routers:

- Finite-\(n\) fluid upper bound and moment hierarchy (T1, T5). Sample-path area conservation proves \(W \le n V^*_{\text{bound}}(\rho)\) under batch-dependent decode rates \(r_j(N)\) and prefill stalls, and proves that finite reasoning caps restore \(\sqrt{n}\) KV concentration under heavy-tailed (\(2 < \alpha < 3\)) lengths.
- Four-phase reasoning cap and hardware kink pinning (T2, T3, Prop 10). Growing KV (\(\gamma > 0\)) creates a unique balance cap \(\bar\ell\) solving \(f(\bar\ell) = \tilde\mu/b\). On the specialist-saturated plateau between specialist and gate saturation, the optimal cap is pinned at \(\bar\ell\) across an open elasticity band, insensitive to load, delay cost, and local quality perturbations. Memory-bound compression is strictly slower than slot-bound compression, and multi-class heterogeneity can reverse both cap monotonicity and slot-vs-memory binding order.
- Non-monotone cascading (T4). Optimal gate-to-specialist cascading rises from zero at light load as the specialist fills, then decays after gate saturation.
- Closed-loop dual-resource Lyapunov control (Prop 6, 11, 12) and zero-ML partitions (Prop 9). An \(O(1)\)-per-arrival virtual-work primal-dual controller (`PrimalDualPolicy`) coupled with online token-rate tracking (`RateTracker`) and Bernstein third-moment risk pricing achieves an \(O(\sqrt{n})\) optimality gap and \(O(1/\sqrt{n})\) drain-time backlog without knowing arrival rates or traffic mix. Nested deterministic prompt partitions (`blind`, `geometry`, `domain`, `domain_length`) isolate the exact dual value of request information \(V^*(\mathcal P_f) - V^*(\mathcal P_c)\).

## Verified A100 hardware evidence

- [Allocator physics and live preemption](docs/results/allocator-physics.md): Measured active 16-token KV page growth on A100-80GB under vLLM 0.22.0 (`0.109375` MiB/tok on Qwen3-1.7B, `0.140625` MiB/tok on Qwen3-8B), documented up to 40% inter-run GPU speed drift across allocations (motivating online `RateTracker`), and measured live eviction rebuild at ~60 µs/tok via prefill rather than re-decode.
- [Slot and KV-memory capacity validation](docs/results/capacity-validation.md): All 16 closed-loop `(slots, KV pool, cap)` cells on Qwen3-8B matched \(n^* = \min(B, M/f)\) within 15% and matched predicted binding resources; concurrency varied by at most 0.8% across GPUs despite 10%–16% speed variation; omitting \(E[Z^2]\) would have failed four of five 8/16-slot memory-bound cells by 14%–23%; and real vLLM left 2%–11% unused KV headroom (\(u \in [0.887, 0.982]\)).
- [Answer elicitation and parseability audit](docs/results/answer-elicitation.md): Resolved Qwen3 BPE boundary collisions (`<answer` vs `<answer>`) on the 420-question three-domain development benchmark (`dev-final`), isolating a +43.3 pp [38.1, 48.5] specialist accuracy gain from cap 0 to 4,096 and diagnosing tight-cap code comment spillover.

## Repository layout

- `src/triage/`: nine acyclic core modules (`physics.py`, `judge.py`, `benchmark.py`, `serving.py`, `analysis.py`, `fluid.py`, `policy.py`, `simulation.py`, `live.py`).
- `scripts/`: seven semantic CLI entry points (`setup-judge.py`, `build-benchmark.py`, `probe-physics.py`, `collect-panel.py`, `verify-capacity.py`, `compute-phase-map.py`, `run-routing.py`) plus hardened low-priority Zenith zone-5 runners (`zenith-job.sh`, `zenith-entry.sh`).
- `tests/`: nine matching unit and integration test modules (`tests/test_*.py`).
- `docs/`: [summary.md](docs/summary.md), [problem-formulation.md](docs/problem-formulation.md), [theory-proofs.md](docs/theory-proofs.md), [validation-protocol.md](docs/validation-protocol.md), [results/](docs/results/), and [logbook/](docs/logbook/).

## Quick start

```bash
python3 -m pip install -e '.[data,test]'
python3 -m pytest -q
```

See [docs/validation-protocol.md](docs/validation-protocol.md) for the full V1/V2/V3 simulation and Zenith A100 execution commands. Model weights, private question labels, WASI judge binaries, and raw run logs are stored outside the repository.
