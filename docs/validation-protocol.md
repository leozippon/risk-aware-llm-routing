# Validation protocol

This document records the planned validation of the dual-resource model, phase diagram, and online controllers specified in [problem-formulation.md](problem-formulation.md). The V1, V2 and V3 sections describe intended tests and criteria, not claims that all tests ran or passed. The execution status below identifies the evidence and remaining gaps. For future held-out tests, freeze predictions before execution and use low-priority GPU jobs for serving, with grading and fluid analysis on CPUs.

## Benchmark panel and split isolation

The three-domain benchmark is built once by `scripts/build-benchmark.py` from pinned Hugging Face revisions verified by byte count and SHA-256 checksum before any row is read:

| Domain | Source | Eligible pool | Dev split | Held-out split |
|---|---|---:|---:|---:|
| Math | MATH test levels 4–5 (exact rational final answer) + AIME 2024–2025 | 1,970 | 150 | 150 |
| Multiple choice | MMLU-Pro test (physics, chemistry, engineering, 4–10 options) | 3,399 | 150 | 150 |
| Code | LiveCodeBench v6 AtCoder stdin/stdout (easy and medium, 8–16 hidden cases) | 249 | 120 | 120 |

Questions are deduplicated by normalized text, capped at 3,700 UTF-8 bytes, and ordered by salted SHA-256 round robin over strata. No question used during earlier development enters `heldout/`. Both splits contain 420 disjoint questions; `heldout/` was reserved for held-out evaluation.

Answer elicitation uses greedy decoding (seed 0, prefix caching disabled) with vLLM 0.22.0's native `thinking_token_budget` across six reasoning caps \(\ell \in \{0, 512, 1024, 2048, 4096, 8192\}\) (cap 0 uses the non-thinking template). A per-request logits processor (`triage.serving.AnswerLogitsProcessor`) forces `<answer` without its trailing `>` for math and multiple choice, preserving Qwen3's native merged BPE tokens `>A`–`>J`, `>-`, `>\`, and `>$` ([answer-elicitation.md](results/answer-elicitation.md)), and forces a fenced `python` block for code, blocking end-of-message until the first closing marker or the end of the answer window (64 tokens for math/MC, 1,024 tokens for code). Unclosed or unparseable responses receive zero credit without retry. Code answers execute offline in the verified CPython 3.13 WASI / Wasmtime sandbox (`scripts/setup-judge.py`, `triage.judge`), capping worker count at the cgroup CPU quota.

Collection uses `scripts/collect-panel.py` (GPU decode with `--prior-cells-dir` resume, followed by local CPU `--grade-only`). Each gate visit records `low_decile_confidence` across its written answer tokens so referral thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) can be evaluated without re-collection. Development panel `dev-final` (5,040 visits) already satisfies the paired reasoning-gain criterion (+43.3 pp, 95% CI [38.1, 48.5] from cap 0 to 4,096) and confirms that under fast-gate triage (`gate_max_cap = 0`), active-menu parse failure stays below 5%.

## Zero-ML prompt partitions and endogenous self-triage

To test Proposition 9 without any trained neural router, `triage.benchmark` defines four zero-ML observable partitions. In routing evaluations, length cutoffs are fitted on `dev`:

1. `blind` (\(\mathcal P_0\), 1 class `all`): prediction-free baseline.
2. `geometry` (\(\mathcal P_1\), 6 classes): deterministic regex text shape (`io_spec`, `option_list`, `symbolic_stem`) crossed with `short`/`long` prompt length at within-shape development medians.
3. `domain` (\(\mathcal P_2\), 3 classes): oracle benchmark domain (`math`, `mc`, `code`).
4. `domain_length` (\(\mathcal P_{2\times L}\), 6 classes): oracle domain crossed with `short`/`long` prompt length.

Each partition is evaluated jointly with discrete gate confidence thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) in the cascade menu \((\ell_g, \ell_s, \tau)\).

## V1 plan for dual-resource physics and occupancy variance (`scripts/probe-physics.py`, `scripts/verify-capacity.py`)

Part A (closed-loop saturation capacity) tests \(n^* = \min(B, uM/f)\), cross-GPU concurrency invariance (within 0.8%), second-moment necessity, and concave `StepLaw` throughput \(N r(N)\).

Part B tests Theorem 5's moment hierarchy under open-loop Poisson arrivals on one A100-80GB running Qwen3-8B (`scripts/verify-capacity.py`):

- Settings: slot limit \(B = 32\), full pool 2,601 MiB, caps \(\ell \in \{512, 4096\}\), and open-loop Poisson arrival rates chosen so predicted \(E[K] + 3\sqrt{\operatorname{Var}(K)} < 0.90 M\).
- Window: at least 200 mean visit durations after warm-up, recording time spent at 32 running and the observed decode-rate range.
- Predictions: computed from the run's own lengths, prompt-output cross-moments \(E[m_0(p) Z]\), and observed decode rate using `VisitMoments.footprints`.
- Pass criterion: observed mean KV occupancy within 10% of \(\lambda F\) and observed KV variance within 30% of \(\lambda F_2\) at both caps (30% is approximately two standard errors over 200 durations).
- Refutation criterion: either metric outside tolerance at either cap, or observed variance closer to the mean-length prediction replacing \(E[Z^2], E[Z^3]\) with powers of \(E[Z]\).

## V2 plan for fluid phase diagram and plateau invariance (`scripts/compute-phase-map.py`, `scripts/run-routing.py`)

The planned procedure freezes before held-out evaluation the development phase map across fast-gate (`--gate-max-cap 0`, default) and unrestricted-gate ablations, `bound` vs `prediction` modes, referral thresholds \(\tau\), and all four zero-ML partitions (`blind`, `geometry`, `domain`, `domain_length`). For every tested \((\rho, \tilde\mu/b)\), it registers the Proposition 10 parametric breakpoints, optimal cap mix, cascade share, binding rows, UCE hull membership, and the T3 balance cap \(\bar\ell\) and rate-adjusted elasticity band \([\varepsilon_S, \varepsilon_F^{\text{eff}}]\).

- Simulation check: the calibrated discrete-event simulator (`triage.simulation`) searches cap mixes directly across the \((\rho, \tilde\mu/b)\) grid without invoking the fluid LP. Pass: at every load the empirical optimum lies in the registered phase within one menu step of the registered caps, and on each Phase III plateau specialist rate and cap mix shift by less than 5% across load.
- Live hardware spot check: one A100-80GB runs Qwen3-8B at \(B = 8\) and half pool (1,300.5 MiB, 162.6 MiB/slot), crediting unadmitted requests with measured gate quality (representing a slack gate). At loads \(0.5\rho_2\), \(1.5\rho_2\), and \(3.0\rho_2\), `scripts/run-routing.py --mode live` executes the fluid plan alongside its shallower and deeper adjacent-cap neighbors (128–256 arrivals/cell, common random numbers). Pass: at both plateau loads (\(1.5\rho_2, 3.0\rho_2\)) the registered plan earns the highest value and its served rate and cap mix agree within 15%. Rescoring the same traces across delay costs \(c\) and gate credits inside the registered pinning band must keep the same winner, while rescoring at zero credit (saturated gate with shedding) must shift the winner to the shallower neighbor whenever registered \(\ell^{**} < \bar\ell\).

## V3 plan for online policy benchmark, multi-replica scaling and bursts (`scripts/run-routing.py`)

The planned multi-replica discrete-event simulation (`--mode sim`, \(n \in \{1, 4, 16, 64\}\) replicas) and live two-A100 hardware execution (`--mode live`, \(n = 1\), 256 paired arrivals per cell) compare all controllers under common random numbers on fresh held-out questions across five stationary loads spanning Phase I (\(\rho < \rho_1\)) through Phase IV saturation (\(\rho > \hat\rho\)) plus a non-stationary step-burst schedule \(\rho(t)\) (light → 2.5× overload burst → recovery) and an inter-run speed-drift stress test.

Policies compared:

1. `PrimalDualPolicy` (Proposition 12 closed-loop dual-resource Lyapunov controller with `RateTracker` and Bernstein \(F_2\) risk term; both prior-free and fluid-warm-started variants).
2. `TwoPriceIndexPolicy` (Propositions 6 & 11 margined LP index with primal-support deficit tie-tracking, explicit `decline` in \(\mathcal A_{i,0}\), and `RateTracker`).
3. `SlotPriceOnlyPolicy` (\(\kappa_j \equiv 0\) generalized \(c\mu\) ablation isolating the KV-memory shadow price).
4. `StaticRandomizedPolicy` (unmargined fluid LP stationary shares without re-estimation).
5. `StaticCascadePolicy`, `AlwaysSpecialistPolicy` (full depth, prediction-free default), `AlwaysGatePolicy`, `JoinShortestQueuePolicy`, and `LeastKVPolicy`.
6. Clairvoyant fluid upper bound (`clairvoyant_upper_bound`, T1 benchmark using realized lengths as classes).

Metrics reported with 20-block batch-means 95% confidence intervals (`triage.simulation.batch_means_ci`): realized net value, accuracy, mean / P95 / P99 / CVaR95 sojourn latency, TTFT, TPOT, KV preemptions, decline share, decision latency (µs), and SLO goodput.

Pass criteria:

- No implementable baseline beats `PrimalDualPolicy` or `TwoPriceIndexPolicy` with a paired 95% interval excluding zero at any tested load.
- At memory-bound saturated loads (\(\kappa_s > 0\)), both dual-price policies beat `AlwaysSpecialistPolicy`, `StaticCascadePolicy`, and `SlotPriceOnlyPolicy` with paired intervals excluding zero.
- Under the non-stationary arrival burst \(\rho(t)\) and 40% GPU speed drift, `PrimalDualPolicy` tracks live capacity and prevents unbounded queue blowup without knowing \(\rho(t)\).
- Across multi-replica simulation \(n \in \{1, 4, 16, 64\}\), the scaled optimality gap \((n V^*(\rho) - W)/\sqrt{n}\) stays bounded and does not grow with \(n\).

## Execution status and remaining checks

- The V1 development and held-out panels each contain 5,040 visits. Closed-loop capacity met its registered tolerance in 16 cells. The live open-loop run used 60 arrivals per cell and caps 0, 1,024, 4,096 and 8,192. The plan called for a 200-duration window at caps 512 and 4,096. Four nontrivial unsaturated cells met the stated mean and variance tolerances, but two variances were closer to the mean-length proxy. A separate 2,000-arrival simulation covered 12 cells. The planned live V1 criteria therefore remain open. See [capacity validation](results/capacity-validation.md) and [answer elicitation](results/answer-elicitation.md).
- The V2 fitted maps and their corrected prompt-length calculations are reported in [phase diagram](results/phase-diagram.md). The held-out map fits held-out medians and is not a frozen development prediction. The planned direct simulation search and the live adjacent-cap plateau and rescoring checks are not established by that report and remain open.
- The V3 [policy benchmark](results/policy-benchmark.md) reports 14 live cells at two stationary settings and one burst setting, with 160 arrivals per cell, plus simulations including scaling and burst with speed drift. This differs from the planned five-load, 256-arrival live matrix. The reported intervals apply to individual policies. Scaling uses one seed per setting and does not establish a bounded asymptotic gap. The full V3 pass criteria remain open, including paired comparisons, the complete load matrix and evidence for long-run burst recovery.

Historical routing results used a different gate prompt length for calibration and classification. The current implementation uses cap zero for both, or the smallest gate cap when zero is absent. The [phase diagram](results/phase-diagram.md) reports corrected maps. Historical [policy benchmark](results/policy-benchmark.md) results have not been recalculated with the corrected selection.

## Execution commands

Use the reproduction commands in [phase diagram](results/phase-diagram.md#reproduction-commands) and [policy benchmark](results/policy-benchmark.md#reproduction-commands) for the documented maps and routing runs. They supply the required physics and capacity inputs and place `--gpus` before `start` for live jobs. The live open-loop capacity command also requires `--physics` pointing to a probe output. These commands cover the configurations listed in each report.
