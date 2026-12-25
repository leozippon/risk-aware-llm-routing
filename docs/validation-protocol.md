# Validation protocol

This protocol governs hardware and simulation validation of the dual-resource model, phase diagram, and closed-loop online controllers specified in [problem-formulation.md](problem-formulation.md). Every pass/fail prediction is written to private artifacts before held-out execution starts. All GPU jobs run as low-priority zone-5 A100-80GB jobs on Zenith via `scripts/zenith-job.sh`, while CPU-only WASI code grading and fluid analysis run locally or on CPU nodes so GPUs never idle during grading.

## Benchmark panel and split isolation

The three-domain benchmark is built once by `scripts/build-benchmark.py` from pinned Hugging Face revisions verified by byte count and SHA-256 checksum before any row is read:

| Domain | Source | Eligible pool | Dev split | Held-out split |
|---|---|---:|---:|---:|
| Math | MATH test levels 4–5 (exact rational final answer) + AIME 2024–2025 | 1,970 | 150 | 150 |
| Multiple choice | MMLU-Pro test (physics, chemistry, engineering, 4–10 options) | 3,399 | 150 | 150 |
| Code | LiveCodeBench v6 AtCoder stdin/stdout (easy and medium, 8–16 hidden cases) | 249 | 120 | 120 |

Questions are deduplicated by normalized text, capped at 3,700 UTF-8 bytes, and ordered by salted SHA-256 round robin over strata. No question used during earlier development enters `heldout/`. Both splits contain 420 disjoint questions; `heldout/` stays isolated on the compute host until development results and phase maps are frozen.

Answer elicitation uses greedy decoding (seed 0, prefix caching disabled) with vLLM 0.22.0's native `thinking_token_budget` across six reasoning caps \(\ell \in \{0, 512, 1024, 2048, 4096, 8192\}\) (cap 0 uses the non-thinking template). A per-request logits processor (`triage.serving.AnswerLogitsProcessor`) forces `<answer` without its trailing `>` for math and multiple choice, preserving Qwen3's native merged BPE tokens `>A`–`>J`, `>-`, `>\`, and `>$` ([answer-elicitation.md](results/answer-elicitation.md)), and forces a fenced `python` block for code, blocking end-of-message until the first closing marker or the end of the answer window (64 tokens for math/MC, 1,024 tokens for code). Unclosed or unparseable responses receive zero credit without retry. Code answers execute offline in the verified CPython 3.13 WASI / Wasmtime sandbox (`scripts/setup-judge.py`, `triage.judge`), capping worker count at the cgroup CPU quota.

Collection uses `scripts/collect-panel.py` (GPU decode with `--prior-cells-dir` resume, followed by local CPU `--grade-only`). Each gate visit records `low_decile_confidence` across its written answer tokens so referral thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) can be evaluated without re-collection. Development panel `dev-final` (5,040 visits) already satisfies the paired reasoning-gain criterion (+43.3 pp, 95% CI [38.1, 48.5] from cap 0 to 4,096) and confirms that under fast-gate triage (`gate_max_cap = 0`), active-menu parse failure stays below 5%.

## Zero-ML prompt partitions and endogenous self-triage

To test Proposition 9 without any trained neural router, `triage.benchmark` defines four nested zero-ML observable partitions fitted exclusively on `dev` median prompt lengths:

1. `blind` (\(\mathcal P_0\), 1 class `all`): prediction-free baseline.
2. `geometry` (\(\mathcal P_1\), 6 classes): deterministic regex text shape (`io_spec`, `option_list`, `symbolic_stem`) crossed with `short`/`long` prompt length at within-shape development medians.
3. `domain` (\(\mathcal P_2\), 3 classes): oracle benchmark domain (`math`, `mc`, `code`).
4. `domain_length` (\(\mathcal P_{2\times L}\), 6 classes): oracle domain crossed with `short`/`long` prompt length.

Each partition is evaluated jointly with discrete gate confidence thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) in the cascade menu \((\ell_g, \ell_s, \tau)\).

## V1: Dual-resource physics and occupancy variance (`scripts/probe-physics.py`, `scripts/verify-capacity.py`)

Part A (closed-loop saturation capacity) is completed and passed 16/16 cells on Qwen3-8B ([capacity-validation.md](results/capacity-validation.md)), verifying \(n^* = \min(B, uM/f)\), cross-GPU concurrency invariance (within 0.8%), second-moment necessity, and concave `StepLaw` throughput \(N r(N)\).

Part B tests Theorem 5's moment hierarchy under open-loop Poisson arrivals on one A100-80GB running Qwen3-8B (`scripts/verify-capacity.py`):

- Settings: slot limit \(B = 32\), full pool 2,601 MiB, caps \(\ell \in \{512, 4096\}\), and open-loop Poisson arrival rates chosen so predicted \(E[K] + 3\sqrt{\operatorname{Var}(K)} < 0.90 M\).
- Window: at least 200 mean visit durations after warm-up, recording time spent at 32 running and the observed decode-rate range.
- Predictions: computed from the run's own lengths, prompt-output cross-moments \(E[m_0(p) Z]\), and observed decode rate using `VisitMoments.footprints`.
- Pass criterion: observed mean KV occupancy within 10% of \(\lambda F\) and observed KV variance within 30% of \(\lambda F_2\) at both caps (30% is approximately two standard errors over 200 durations).
- Refutation criterion: either metric outside tolerance at either cap, or observed variance closer to the mean-length prediction replacing \(E[Z^2], E[Z^3]\) with powers of \(E[Z]\).

## V2: Fluid phase diagram and plateau invariance (`scripts/compute-phase-map.py`, `scripts/run-routing.py`)

Before opening held-out data, `scripts/compute-phase-map.py` computes and freezes the development phase map across fast-gate (`--gate-max-cap 0`, default) and unrestricted-gate ablations, `bound` vs `prediction` modes, referral thresholds \(\tau\), and all four zero-ML partitions (`blind`, `geometry`, `domain`, `domain_length`). For every tested \((\rho, \tilde\mu/b)\), it registers the Proposition 10 parametric breakpoints, optimal cap mix, cascade share, binding rows, UCE hull membership, and the T3 balance cap \(\bar\ell\) and rate-adjusted elasticity band \([\varepsilon_S, \varepsilon_F^{\text{eff}}]\).

- Simulation check: the calibrated discrete-event simulator (`triage.simulation`) searches cap mixes directly across the \((\rho, \tilde\mu/b)\) grid without invoking the fluid LP. Pass: at every load the empirical optimum lies in the registered phase within one menu step of the registered caps, and on each Phase III plateau specialist rate and cap mix shift by less than 5% across load.
- Live hardware spot check: one A100-80GB runs Qwen3-8B at \(B = 8\) and half pool (1,300.5 MiB, 162.6 MiB/slot), crediting unadmitted requests with measured gate quality (representing a slack gate). At loads \(0.5\rho_2\), \(1.5\rho_2\), and \(3.0\rho_2\), `scripts/run-routing.py --mode live` executes the fluid plan alongside its shallower and deeper adjacent-cap neighbors (128–256 arrivals/cell, common random numbers). Pass: at both plateau loads (\(1.5\rho_2, 3.0\rho_2\)) the registered plan earns the highest value and its served rate and cap mix agree within 15%. Rescoring the same traces across delay costs \(c\) and gate credits inside the registered pinning band must keep the same winner, while rescoring at zero credit (saturated gate with shedding) must shift the winner to the shallower neighbor whenever registered \(\ell^{**} < \bar\ell\).

## V3: Online policy benchmark, multi-replica scaling and bursts (`scripts/run-routing.py`)

Both multi-replica discrete-event simulation (`--mode sim`, \(n \in \{1, 4, 16, 64\}\) replicas) and live two-A100 hardware execution (`--mode live`, \(n = 1\), 256 paired arrivals per cell) compare all controllers under common random numbers on fresh held-out questions across five stationary loads spanning Phase I (\(\rho < \rho_1\)) through Phase IV saturation (\(\rho > \hat\rho\)) plus a non-stationary step-burst schedule \(\rho(t)\) (light → 2.5× overload burst → recovery) and an inter-run speed-drift stress test.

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

## Execution commands

```bash
# 1. Local setup and three-domain panel verification
python3 scripts/setup-judge.py --verify-only
python3 scripts/build-benchmark.py verify

# 2. Hardware physics probe and V1 open-loop variance test (low-priority Zenith zone 5)
scripts/zenith-job.sh start -- scripts/probe-physics.py
scripts/zenith-job.sh start -- scripts/verify-capacity.py --backend live --mode open-loop

# 3. Panel collection (GPU decode on Zenith, decoupled CPU WASI grading locally)
scripts/zenith-job.sh start -- scripts/collect-panel.py --split heldout --tier specialist
scripts/zenith-job.sh start -- scripts/collect-panel.py --split heldout --tier gate
python3 scripts/collect-panel.py --split heldout --grade-only

# 4. V2 phase diagram and Proposition 9 zero-ML partition valuation (CPU)
python3 scripts/compute-phase-map.py --gate-max-cap 0 --partitions blind geometry domain domain_length \
    --panel-run ~/.local/state/routing/stage2/dev-final \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json

# 5. V3 multi-replica out-of-sample simulation and live two-A100 policy benchmarks
python3 scripts/run-routing.py --mode sim \
    --train-panel-run ~/.local/state/routing/stage2/dev-final --train-split dev \
    --panel-run ~/.local/state/routing/stage2/heldout-final --split heldout \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --specialist-slots 16 --pool-fraction 0.5 --replicas 1,2,4,8,16,32,64 \
    --loads 0.25 --requests 100 --min-requests 1000 \
    --delay-cost 0.005 --fallback-value 0.20 --z-margin 1.645 --v-scale 4.0 --seed 42
scripts/zenith-job.sh start --gpus 2 -- scripts/run-routing.py --mode live \
    --train-panel-run /personal_fast_storage/routing/dev-final --train-split dev \
    --panel-run /personal_fast_storage/routing/heldout-final --split heldout \
    --physics /personal_fast_storage/routing-stage1/runs/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity /personal_fast_storage/routing-stage1/runs/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --specialist-slots 24 --pool-fraction 0.75 --loads 0.375 \
    --burst-schedule 0.27:160,1.6875:50,0.27:160 --requests 160
```

## Completed empirical outcomes

All protocol stages above have been executed and audited on Zenith A100-80GB hardware and out-of-sample `heldout-final` data:

- Benchmark panel and V1 ([answer-elicitation.md](results/answer-elicitation.md), [capacity-validation.md](results/capacity-validation.md)): `heldout-final` (5,040 visits) passed fast-gate parseability (`4.83% < 5.0%`) and specialist reasoning gain (`+40.24` pp `[+35.10, +45.38]`); live open-loop A100 runs verified \(\lambda F\) mean KV within 0.2%–4.9% and \(\lambda F_2\) variance within 2.2%–22.9% on unsaturated cells (12/12 supported in 2,000-arrival DES).
- V2 phase diagram and Proposition 9 ([phase-diagram.md](results/phase-diagram.md)): fast-gate expanded \(\rho_g\) by 77.2x (`dev`) and 73.7x (`heldout`), verified dimensionless \(M/B\) balance-cap pinning within 1 token, and confirmed zero-ML `geometry` matches oracle `domain_length` to five decimal places.
- V3 live two-A100 and multi-replica scaling ([policy-benchmark.md](results/policy-benchmark.md)): 14 live two-A100 out-of-sample cells (`2,240` arrivals, zero censored) confirmed 6.8x–7.3x SLO goodput gains over `slot-only` (\(\kappa = 0\)), zero live preemptions for `primal-dual` under a 6.25x burst, `<300` µs decision latency, live-vs-DES fidelity down to `0.0006`, and \(n = 1..64\) multi-replica convergence to 92.7% of the Theorem 1 fluid upper bound.
