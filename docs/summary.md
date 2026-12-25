# Architecture and project overview

This project models online LLM request routing, discretionary reasoning budgets, and two-tier gate-to-specialist cascading as a dual-resource stochastic service system under coupled sequence-slot and growing KV-cache memory limits. The design replaces the black-box distributional RL approach of the initial MSOM-2026-0277 submission with proved fluid phase structure, closed-loop Lyapunov primal-dual control, zero-ML observable prompt partitions, and direct hardware validation on vLLM and A100-80GB GPUs.

## Mathematical and algorithmic core

The [problem formulation](problem-formulation.md) and [theory proofs](theory-proofs.md) organize the theory around four components:

1. Serving physics and moment hierarchy (T1, T5). Active visits on tier \(j \in \{g, s\}\) occupy one of \(n b_j\) slots and grow linearly in 16-token KV pages at slope \(\gamma_j\) inside effective memory \(n u_j \mu_j\), decoding at concave batch throughput \(N r_j(N)\) with token-proportional prefill and eviction rebuild. Expected slot demand uses \(E[Z]\), mean KV demand uses \(E[Z^2]\) plus prompt-output covariance \(E[m_0(p) Z]\), and KV variance uses \(E[Z^3]\). Finite reasoning caps restore \(\sqrt{n}\) concentration when uncapped lengths have infinite-variance tails (\(2 < \alpha < 3\)).
2. Fluid phase diagram (T2, T3, T4, Prop 10). Solving the four-resource-row fluid LP traces exact parametric breakpoints across load \(\rho\). Growing KV produces a unique balance cap \(\bar\ell\) where both tier rows bind simultaneously, pinning specialist depth on the Phase III plateau inside an open elasticity band. Optimal cascading rises during specialist saturation and falls once the gate fills, while multi-class heterogeneity can reverse cap monotonicity and binding-row order between windows.
3. Closed-loop online control (Prop 6, 11, 12). Two \(O(1)\)-per-arrival controllers implement the dual structure without neural RL: `TwoPriceIndexPolicy` (margined fluid LP with augmented `decline` menu \(\mathcal A_{i,0}\) and primal-support deficit tie-tracking) and `PrimalDualPolicy` (Proposition 12 virtual-work slot and KV queues with Bernstein third-moment risk pricing, achieving an \(O(\sqrt{n})\) optimality gap and \(O(1/\sqrt{n})\) drain-time backlog without knowing \(\rho\) or \(\Lambda\)). Both pair with an EWMA `RateTracker` reading live `/metrics` token counters to absorb up to 40% cross-GPU decode-speed drift.
4. Zero-ML prompt partitions (Prop 9). Four nested deterministic partitions (`blind`, `geometry`, `domain`, `domain_length`) and discrete gate referral thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) measure the exact dual value of prompt information \(V^*(\mathcal P_f) - V^*(\mathcal P_c)\) without any trained router.

## Codebase structure

The implementation under `src/triage/` follows a nine-module acyclic architecture:

- `physics.py`: `TierPhysics`, `StepLaw`, effective pool factor \(u\), joint `(p, Z)` `VisitMoments` footprints \((S, F, F_2)\) with paging and prefill stalls, and vLLM V1 scheduler observers.
- `judge.py`: sandboxed CPython 3.13 WASI / Wasmtime code evaluator, checksum verification, and cgroup-quota concurrency control.
- `benchmark.py`: pinned three-domain panel builder (420 dev / 420 held-out MATH+AIME, MMLU-Pro, LiveCodeBench), strict `<answer` and code-fence parser, and zero-ML prompt partitions.
- `serving.py`: loopback vLLM 0.22.0 HTTP client, Qwen3 `AnswerLogitsProcessor`, `/metrics` scraper, and multi-GPU server supervisor.
- `analysis.py`: parseability gate checks, isotonic and upper-concave-envelope fits, `(E[Z], E[Z^2], E[Z^3], E[pZ])` moments, and paired conditional cascade summaries across \(\tau\).
- `fluid.py`: four-row fluid LP solver, reduced plateau solver, exact supergradient-intersection parametric load-path tracer, common-rate balance-cap solver, and phase-map builder.
- `policy.py`: `RateTracker`, `PrimalDualPolicy`, `TwoPriceIndexPolicy`, `SlotPriceOnlyPolicy` (\(\kappa = 0\)), `StaticRandomizedPolicy`, `StaticCascadePolicy`, `AlwaysSpecialistPolicy`, `AlwaysGatePolicy`, `JoinShortestQueuePolicy`, `LeastKVPolicy`, and the clairvoyant fluid upper bound.
- `simulation.py`: multi-replica (\(n \ge 1\)) paged continuous-batching discrete-event simulator with token-proportional prefill/rebuild, serial prefill stalls, stationary and bursty arrival schedules, and batch-means confidence intervals.
- `live.py`: live vLLM open-loop runners for V1 occupancy variance, V2 plateau invariance, and V3 paired-CRN two-tier benchmarks.

Seven CLI scripts in `scripts/` (`setup-judge.py`, `build-benchmark.py`, `probe-physics.py`, `collect-panel.py`, `verify-capacity.py`, `compute-phase-map.py`, `run-routing.py`) expose these modules, supported by hardened low-priority zone-5 Zenith wrappers (`zenith-job.sh`, `zenith-entry.sh`).

## Empirical status

Hardware physics measurements on A100-80GB are recorded in [allocator-physics.md](results/allocator-physics.md), [capacity-validation.md](results/capacity-validation.md), and [answer-elicitation.md](results/answer-elicitation.md). The 5,040-visit three-domain development dataset (`dev-final`) is collected and audited. Next executions follow [validation-protocol.md](validation-protocol.md): held-out panel collection, V1 open-loop occupancy variance on A100, V2 phase-diagram and live plateau spot checks, and V3 multi-replica and live two-GPU policy benchmarks. Progress entries live in [docs/logbook/](logbook/).
