# Architecture and project overview

This project models online LLM request routing, discretionary reasoning budgets, and two-tier gate-to-specialist cascading as a dual-resource stochastic service system under coupled sequence-slot and growing KV-cache memory limits. The design replaces the black-box distributional RL approach of the initial MSOM-2026-0277 submission with proved fluid phase structure, closed-loop Lyapunov primal-dual control, zero-ML observable prompt partitions, and direct hardware validation on vLLM 0.22.0 and A100-80GB GPUs ([revision-map.md](revision-map.md)).

## Mathematical and algorithmic core

The [problem formulation](problem-formulation.md) and [theory proofs](theory-proofs.md) organize the theory around four components:

1. Serving physics and moment hierarchy (T1, T5). Active visits on tier \(j \in \{g, s\}\) occupy one of \(n b_j\) slots and grow linearly in 16-token KV pages at slope \(\gamma_j\) inside effective memory \(n u_j \mu_j\), decoding at concave batch throughput \(N r_j(N)\) with token-proportional prefill and eviction rebuild. Expected slot demand uses \(E[Z]\), mean KV demand uses \(E[Z^2]\) plus prompt-output covariance \(E[m_0(p) Z]\), and KV variance uses \(E[Z^3]\). Finite reasoning caps restore \(\sqrt{n}\) concentration when uncapped lengths have infinite-variance tails (\(2 < \alpha < 3\)).
2. Fluid phase diagram (T2, T3, T4, Prop 10). Solving the four-resource-row fluid LP traces exact parametric breakpoints across load \(\rho\). Growing KV produces a unique balance cap \(\bar\ell\) where both tier rows bind simultaneously, pinning specialist depth on the Phase III plateau inside an open elasticity band. Optimal cascading rises during specialist saturation and falls once the gate fills, while multi-class heterogeneity can reverse cap monotonicity and binding-row order between windows.
3. Closed-loop online control (Prop 6, 11, 12). Two \(O(1)\)-per-arrival controllers implement the dual structure without neural RL: `TwoPriceIndexPolicy` (margined fluid LP with augmented `decline` menu \(\mathcal A_{i,0}\) and primal-support deficit tie-tracking) and `PrimalDualPolicy` (Proposition 12 virtual-work slot and KV queues with positive metric weights \((w_{j,S}, w_{j,F})\) and Bernstein third-moment risk pricing, achieving an \(O(\sqrt{n})\) optimality gap and \(O(1/\sqrt{n})\) drain-time backlog without knowing \(\rho\) or \(\Lambda\)). Both pair with an EWMA `RateTracker` reading live `/metrics` token counters to absorb up to 40% cross-GPU decode-speed drift.
4. Zero-ML prompt partitions (Prop 9). Four nested deterministic partitions (`blind`, `geometry`, `domain`, `domain_length`) and discrete gate referral thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) measure the exact dual value of prompt information \(V^*(\mathcal P_f) - V^*(\mathcal P_c)\) without any trained router.

## Codebase structure

The implementation under `src/triage/` follows a nine-module acyclic architecture:

- `physics.py`: `TierPhysics`, `StepLaw`, effective pool factor \(u\), joint `(p, Z)` `VisitMoments` footprints \((S, F, F_2)\) with paging and prefill stalls, and vLLM V1 scheduler observers.
- `judge.py`: sandboxed CPython 3.13 WASI / Wasmtime code evaluator, checksum verification, and cgroup-quota concurrency control.
- `benchmark.py`: pinned three-domain panel builder (420 dev / 420 held-out MATH+AIME, MMLU-Pro, LiveCodeBench), strict `<answer` and code-fence parser, and zero-ML prompt partitions.
- `serving.py`: loopback vLLM 0.22.0 HTTP client, Qwen3 `AnswerLogitsProcessor`, `/metrics` scraper, and multi-GPU server supervisor.
- `analysis.py`: parseability gate checks, isotonic and upper-concave-envelope fits, `(E[Z], E[Z^2], E[Z^3], E[pZ])` moments, and paired conditional cascade summaries across \(\tau\).
- `fluid.py`: four-row fluid LP solver, reduced plateau solver, exact supergradient-intersection parametric load-path tracer, common-rate balance-cap solver, single-sequence KV pool feasibility guard, and phase-map builder.
- `policy.py`: `RateTracker`, `PrimalDualPolicy`, `TwoPriceIndexPolicy`, `SlotPriceOnlyPolicy` (\(\kappa = 0\)), `StaticRandomizedPolicy`, `StaticCascadePolicy`, `AlwaysSpecialistPolicy`, `AlwaysGatePolicy`, `JoinShortestQueuePolicy`, `LeastKVPolicy`, and the clairvoyant fluid upper bound.
- `simulation.py`: multi-replica (\(n \ge 1\)) paged continuous-batching discrete-event simulator with token-proportional prefill/rebuild, serial prefill stalls, exact occupancy timelines, stationary and bursty arrival schedules, and batch-means confidence intervals.
- `live.py`: live vLLM open-loop runners for V1 occupancy variance, V2 plateau invariance, and V3 paired-CRN two-tier benchmarks with non-circular simulator comparison.

Seven CLI scripts in `scripts/` (`setup-judge.py`, `build-benchmark.py`, `probe-physics.py`, `collect-panel.py`, `verify-capacity.py`, `compute-phase-map.py`, `run-routing.py`) expose these modules, supported by hardened low-priority zone-5 Zenith wrappers (`zenith-job.sh`, `zenith-entry.sh`).

## Empirical status

All planned hardware and out-of-sample simulation validations in [validation-protocol.md](validation-protocol.md) are complete and documented in five result reports:

- [allocator-physics.md](results/allocator-physics.md): 16-token KV page growth slopes, 40% inter-run GPU speed drift, and ~60 µs/tok prefill eviction rebuilds on A100-80GB.
- [capacity-validation.md](results/capacity-validation.md): 16/16 closed-loop saturation capacity cells (`0.8%` cross-GPU spread) plus live A100 open-loop Poisson T5 mean (`0.2%–4.9%`) and variance (`2.2%–22.9%`, 3.7x–4.6x naive \(E[Z]^3\) underprediction) and 12/12 2,000-arrival DES cells.
- [answer-elicitation.md](results/answer-elicitation.md): 10,080 graded visits across disjoint `dev-final` (5,040) and `heldout-final` (5,040) panels, passing <5% fast-gate parse failure (`3.40%` dev, `4.83%` held-out) with +40.24 pp out-of-sample specialist reasoning lift.
- [phase-diagram.md](results/phase-diagram.md): 73.7x–77.2x fast-gate \(\rho_g\) expansion, dimensionless \(M/B\) balance-cap pinning, UCE S-curve diagnostics, T4 rise-then-fall cascade shares, and Proposition 9 zero-ML `geometry` valuation matching oracle `domain_length`.
- [policy-benchmark.md](results/policy-benchmark.md): 14 live two-A100 out-of-sample routing cells (`2,240` requests, zero censored, 6.8x–7.3x SLO goodput gain over `slot-only`, 0 live preemptions for `primal-dual` under a 6.25x burst, `<300` µs decision time, `0.0006` live-vs-DES fidelity) plus \(n = 1..64\) multi-replica convergence to 92.7% of the Theorem 1 fluid bound.

Progress entries live in [docs/logbook/](logbook/).
