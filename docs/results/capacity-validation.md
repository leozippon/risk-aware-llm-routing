# Dual-resource slot and KV-memory capacity validation

A closed-loop single-A100 test (`NdzBZrgwkr` and nine resumed predecessor jobs across five GPUs, labeled A to E) tested the dual resource constraints of the [problem formulation](../problem-formulation.md#model) on Qwen3-8B under vLLM 0.22.0 with 16-token pages and prefix caching disabled. Across 16 `(slots, KV pool, reasoning cap)` cells, mean running concurrency matched \(n^* = \min(B, M/f)\) within the registered 15% tolerance in all 16 cells, every non-boundary cell matched its predicted binding resource, concurrency varied by at most 0.8% across GPUs despite 10%–16% decode-speed differences, and omitting output-length variance (mean-length planning) would have failed four of five memory-bound cells at eight and 16 slots.

## Registered 16-cell saturation result

Each cell ran a closed loop over 96 development math and code questions in a fixed shuffled order with \(2B\) requests kept in flight until the window held enough completed visits for at most 5% relative standard error in \(f = F/S\). Predictions were registered before execution from unscored development token counts and the measured slope \(\gamma = 0.140625\) MiB/token, with the full pool at 2,601 MiB and the half pool at 1,300.5 MiB (578 blocks, one full 9,248-token context). Slots are judged binding when all \(B\) slots are occupied for at least half the stationary window; cells where \(M/f\) lies within 15% of \(B\) (marked near) judge concurrency only.

| Slots \(B\) | Pool \(M\) | Cap \(\ell\) | Predicted \(n^*\) | Mean running | Error | Slots full | Observed binding | Verdict |
|---:|---|---:|---|---:|---:|---:|---|---|
| 8 | full | 0 | 8 (slots) | 8.00 | 0.0% | 1.00 | slots | pass |
| 8 | full | 512 | 8 (slots) | 8.00 | 0.0% | 1.00 | slots | pass |
| 8 | full | 2,048 | 8 (slots) | 7.92 | −1.0% | 0.94 | slots | pass |
| 8 | full | 4,096 | 7.31 (memory, near) | 6.25 | −14.5% | 0.41 | memory (not judged) | pass |
| 8 | half | 0 | 8 (slots) | 8.00 | 0.0% | 1.00 | slots | pass |
| 8 | half | 512 | 8 (slots) | 7.63 | −4.6% | 0.81 | slots | pass |
| 8 | half | 2,048 | 5.60 (memory) | 4.90 | −12.4% | 0.15 | memory | pass |
| 8 | half | 4,096 | 3.66 (memory) | 3.12 | −14.5% | 0.04 | memory | pass |
| 16 | full | 0 | 16 (slots) | 16.00 | 0.0% | 1.00 | slots | pass |
| 16 | full | 512 | 16 (slots) | 15.60 | −2.5% | 0.84 | slots | pass |
| 16 | full | 2,048 | 11.19 (memory) | 10.13 | −9.5% | 0.08 | memory | pass |
| 16 | full | 4,096 | 7.31 (memory) | 6.63 | −9.3% | 0.03 | memory | pass |
| 32 | full | 0 | 29.93 (memory, near) | 29.85 | −0.3% | 0.37 | memory (not judged) | pass |
| 32 | full | 512 | 19.18 (memory) | 18.85 | −1.7% | 0.00 | memory | pass |
| 32 | full | 2,048 | 11.19 (memory) | 11.18 | −0.1% | 0.00 | memory | pass |
| 32 | full | 4,096 | 7.31 (memory) | 7.09 | −3.0% | 0.00 | memory | pass |

All 16 cells completed with zero failed requests, drained cleanly, and passed. Two eight-slot cells at cap 4,096 passed near the tolerance boundary (−14.46% and −14.55%). The two configurations with identical memory per slot \(M/B\) (8 slots with half pool, and 16 slots with full pool) exhibited the same binding resource at every cap and matched normalized occupancy \(n/B\): 1.00, 0.95, 0.61 and 0.39 versus 1.00, 0.98, 0.63 and 0.41. This confirms that the dimensionless ratio \(M/B\) governs the slot-to-memory transition.

## Cross-GPU invariance of concurrency

Across all 11 run directories (105 saved cell files, 26 distinct measurements after deduplicating resumed copies), ten cells were measured independently on two different A100 GPUs. All 26 measurements passed.

| Cell | GPUs | Mean running | Per-stream tok/s | Visits/s | Exact length match | Preemptions |
|---|---|---:|---:|---:|---:|---:|
| 8 slots, full, cap 0 | A / C | 8.00 / 8.00 | 46.8 / 46.7 | 1.041 / 1.039 | 76% | 0 / 0 |
| 8 slots, full, cap 512 | B / C | 8.00 / 8.00 | 45.6 / 46.2 | 0.351 / 0.354 | 69% | 0 / 0 |
| 8 slots, full, cap 2,048 | B / C | 7.97 / 7.92 | 43.6 / 45.4 | 0.138 / 0.143 | 48% | 7 / 12 |
| 8 slots, full, cap 4,096 | B / C | 6.25 / 6.25 | 42.1 / 44.3 | 0.065 / 0.068 | 100% | 132 / 132 |
| 8 slots, half, cap 0 | B / C | 8.00 / 8.00 | 43.1 / 46.9 | 0.957 / 1.042 | 77% | 1 / 1 |
| 8 slots, half, cap 512 | B / C | 7.65 / 7.63 | 44.3 / 47.3 | 0.329 / 0.344 | 63% | 50 / 53 |
| 8 slots, half, cap 2,048 | B / C | 4.94 / 4.90 | 43.7 / 45.9 | 0.087 / 0.087 | 43% | 217 / 217 |
| 8 slots, half, cap 4,096 | B / D | 3.14 / 3.12 | 44.5 / 46.9 | 0.034 / 0.036 | 36% | 336 / 341 |
| 16 slots, full, cap 0 | B / D | 16.00 / 16.00 | 40.3 / 44.2 | 1.794 / 1.960 | 78% | 0 / 0 |
| 16 slots, full, cap 512 | B / D | 15.50 / 15.60 | 40.3 / 41.9 | 0.569 / 0.610 | 63% | 54 / 47 |

Mean running concurrency agreed within 0.8% across every GPU pair even while per-stream decode speed varied by up to 10% between paired GPUs (and GPU E ran 14%–16% slower than GPU C at matched running counts). Where all greedy lengths matched (8 slots, full, cap 4,096), both GPUs triggered the exact same 132 preemptions and agreed on mean running to 0.1% despite a 5% speed gap. This validates the cancellation of decode rate \(r\) in \(f = F/S\) when setup time is small.

## Memory-bound shortfall, second-moment necessity and effective pool factor

In any saturated cell, \(\text{mean running} / n^* = u \cdot (f_{\text{plan}} / f_{\text{window}})\), where \(u\) is the time-averaged fraction of KV blocks occupied. The nine memory-bound cells decompose as follows (long-visit share is the 90th-percentile final KV of a single visit divided by the pool; mean-length factor is true \(f\) divided by \(f\) computed with \(E[Z]^2\) in place of \(E[Z^2]\)).

| Cell | Running / \(n^*\) | KV in use \(u\) | Plan / window \(f\) | Long-visit share | Preemptions / visit | Recomputed / needed tok | Mean-length factor | Sim / live running |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 slots, full, cap 4,096 (near) | 0.855 | 0.891 | 0.960 | 0.31 | 1.58 | 0.50 | 1.118 | 1.002 |
| 8 slots, half, cap 2,048 | 0.876 | 0.916 | 0.956 | 0.41 | 2.47 | 0.74 | 1.057 | 0.999 |
| 8 slots, half, cap 4,096 | 0.855 | 0.887 | 0.964 | 0.62 | 3.97 | 1.06 | 1.120 | 0.999 |
| 16 slots, cap 2,048 | 0.905 | 0.963 | 0.941 | 0.20 | 2.94 | 0.70 | 1.059 | 0.997 |
| 16 slots, cap 4,096 | 0.907 | 0.944 | 0.961 | 0.31 | 3.54 | 0.88 | 1.114 | 0.996 |
| 32 slots, cap 0 (near) | 0.997 | 0.965 | 1.034 | 0.06 | 0.62 | 0.31 | 1.106 | 1.002 |
| 32 slots, cap 512 | 0.983 | 0.982 | 1.001 | 0.12 | 2.38 | 0.72 | 1.096 | 1.008 |
| 32 slots, cap 2,048 | 0.999 | 0.970 | 1.030 | 0.20 | 3.81 | 0.88 | 1.053 | 1.002 |
| 32 slots, cap 4,096 | 0.970 | 0.954 | 1.017 | 0.31 | 4.57 | 1.00 | 1.116 | 0.991 |

Four operational findings follow from this table:

1. Unused KV headroom (\(u\)). Even with a permanent backlog, vLLM leaves 1.8% to 11.3% of its KV pool idle (\(u\) averages 0.941 across the nine cells). Unused space tracks the single-visit pool share (1.8% when a 90th-percentile visit holds 12% of the pool, rising to 11.3% at 62%), not preemption frequency. Because mean running never exceeded \(M/f\) (maximum 0.999), the unscaled memory row remains a valid upper bound for Theorem 1, while operating predictions scale the pool by the effective factor \(\tilde\mu = u\mu\).
2. Low preemption rebuild time. Memory-bound engines evicted 0.62 to 4.57 times per visit and recomputed 0.31 to 1.06 tokens per needed token, yet at the measured ~60 µs/token prefill rebuild rate this churn cost at most about 0.3 s per visit.
3. Second-moment necessity. Replacing \(E[Z^2]\) with \(E[Z]^2\) understates \(f\) by 5.3% to 12.0%. Because unused headroom acts in the same direction, mean-length planning would have missed observed concurrency by 14% to 23% in all five memory-bound 8- and 16-slot cells, failing four under the 15% test rule.
4. Simulator fidelity. Replaying all 26 measurements with the corrected prefill-rebuild rule, observed lengths, and cell decode rates reproduced live mean running within 1% (0.991 to 1.008), KV fraction within 0.006, and whole-cell preemptions within 12% whenever counts exceeded 40.

## Batch-dependent decode throughput

In cap-0 cells where running count remained at or near the slot cap, per-stream decode rate fell slowly with running concurrency while total token throughput \(N r(N)\) rose concavely.

| Running \(N\) | GPU | Per-stream tok/s \(r(N)\) | Total output tok/s \(N r(N)\) | Visits/s |
|---:|---|---:|---:|---:|
| 8 | C | 46.7 | 373 | 1.04 |
| 16 | B | 40.3 | 645 | 1.79 |
| 16 | D | 44.2 | 707 | 1.96 |
| 29.9 | C | 35.8 | 1,068 | 2.95 |

Within-cell throughput elasticity \(d \log(N r(N)) / d \log N\) measured 0.94 on \(N \in [1, 8]\), 0.79–0.89 on \([8, 16]\), 0.72 on \([16, 24]\), and 0.80 across cap-0 cells on GPU C from 8 to 29.9 running. Fitting time per token as a linear step law \(\tau_0 + \tau_1 N\) weighted by dwell time across all capacity-test counts yields 47.2 tok/s at \(N=1\), 43.4 at \(N=8\), 39.8 at \(N=16\) and 34.1 at \(N=32\) (elasticities 0.97, 0.88 and 0.80 at 3, 11 and 20 running). On GPU C at \(N=8\), decode speed also dipped mildly with context length (46.7 tok/s at cap 0 vs 44.0 tok/s at cap 4,096).

## Open-loop Poisson Theorem 5 occupancy mean and variance validation

A separate single-A100 open-loop experiment (`t-20261225171728-h2959`, executed via `scripts/verify-capacity.py --backend live --mode open-loop`) tested Theorem 5's infinite-server KV occupancy moment hierarchy on Qwen3-8B under vLLM 0.22.0 (`B = 32` slots, full 2,601 MiB KV pool, 50 ms Prometheus `/metrics` polling, `EventObserverScheduler`). Across four reasoning caps \(\ell \in \{0, 1024, 4096, 8192\}\) and two Poisson arrival rates \(\lambda \in \{0.04, 0.12\}\) req/s (`N = 60` arrivals per cell), `triage.live.run_v1_occupancy_variance` compared time-averaged KV occupancy \(E[K(t)]\) and occupancy variance \(\operatorname{Var}(K(t))\) over the post-warmup arrival window against Theorem 5's predictions \(\lambda F\) (driven by \(E[Z^2]\) and \(E[m_0(p) Z]\)) and \(\lambda F_2\) (driven by \(E[Z^3]\)), alongside the naive mean-length baseline replacing random lengths by \(E[Z]\).

| Cap \(\ell\) | Offered / window \(\lambda\) (req/s) | Window (s) | Observed \(r\) (tok/s) | Pred \(\lambda F\) (MiB) | Emp \(E[K]\) (MiB) | Mean err | Pred \(\lambda F_2\) (\(\text{MiB}^2\)) | Naive \(E[Z]^3\) (\(\text{MiB}^2\)) | Emp \(\operatorname{Var}(K)\) (\(\text{MiB}^2\)) | Var err | Regime |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.04 / 0.0464 | 1,270 | 55.8 | 3.63 | 3.17 | 12.6% | 354.9 | 76.9 | 292.7 | 17.5% | sparse (<2 pages) |
| 0 | 0.12 / 0.1002 | 569 | 53.2 | 9.30 | 9.76 | 4.9% | 919.6 | 266.1 | 979.0 | 6.5% | unsaturated |
| 1,024 | 0.04 / 0.0344 | 1,655 | 49.8 | 76.99 | 77.16 | 0.2% | 10,485 | 8,983 | 10,253 | 2.2% | unsaturated |
| 1,024 | 0.12 / 0.0994 | 553 | 50.8 | 283.43 | 276.40 | 2.5% | 46,704 | 35,839 | 39,170 | 16.1% | unsaturated |
| 4,096 | 0.04 / 0.0372 | 1,612 | 49.7 | 669.50 | 643.07 | 3.9% | 264,779 | 179,763 | 204,087 | 22.9% | unsaturated |
| 8,192 | 0.04 / 0.0424 | 1,415 | 41.8 | 1,835.52 | 1,351.31 | 26.4% | 1,168,713 | 572,531 | 813,040 | 30.4% | boundary clipping |
| 4,096 | 0.12 / 0.1877 | 314 | 21.8 | 8,050.63 | 2,273.23 | 71.8% | 3,279,097 | 2,181,148 | 254,043 | 92.3% | pool-saturated |
| 8,192 | 0.12 / 0.1141 | 499 | 20.1 | 10,848.27 | 2,141.36 | 80.3% | 7,469,342 | 3,118,216 | 364,654 | 95.1% | pool-saturated |

Three physical regimes appear in the live open-loop data:

1. Unsaturated infinite-server accuracy. In all four unsaturated cells with non-trivial occupancy (`cap 0 @ 0.12`, `cap 1,024 @ 0.04`, `cap 1,024 @ 0.12`, and `cap 4,096 @ 0.04`, where predicted \(E[K] \le 670\) MiB or 26% of the pool), empirical mean KV occupancy agrees with \(\lambda F\) within 0.2% to 4.9% (well inside the 10% tolerance), and empirical KV variance agrees with \(\lambda F_2\) within 2.2% to 22.9% (all inside the 30% variance tolerance). At cap 0, where answer lengths have high relative dispersion across domains, naive mean-length \(E[Z]^3\) underpredicts live KV variance by 3.7x at \(\lambda = 0.12\) (`266.1` vs `979.0` \(\text{MiB}^2\)) and by 4.6x at \(\lambda = 0.04\) (`76.9` vs `292.7` \(\text{MiB}^2\)). In the sparse `cap 0 @ 0.04` cell, mean occupancy is only 3.17 MiB (fewer than two 2.25 MiB pages active on average), so a 0.46 MiB discrete-polling offset produces a 12.6% relative difference while variance remains within 17.5% of \(\lambda F_2\).
2. Finite-sample variance dispersion versus large-sample convergence. With 60 arrivals per live cell (covering roughly 15 to 35 mean visit durations at caps 1,024 and 4,096), sample variance on `cap 1,024 @ 0.12` and `cap 4,096 @ 0.04` experienced negative finite-sample draws (`-16.1%` and `-22.9%` relative to \(\lambda F_2\)) that fell slightly closer to the downward-biased mean-length proxy than to \(\lambda F_2\). Running the calibrated unclipped discrete-event simulator over 2,000 arrivals per cell (`scripts/verify-capacity.py --backend sim`, 12 cells across caps `0, 512, 2,048, 4,096` and rates `0.05, 0.15, 0.30` req/s) eliminates finite-window noise: all 12/12 cells pass (`supported`), with mean KV error 0.0% to 0.6%, variance error 0.7% to 9.0%, and empirical variance strictly closer to \(\lambda F_2\) than to \(E[Z]^3\) in every cell (up to 5.7x naive underprediction).
3. Physical pool-ceiling clipping at high memory load. In the three cells where infinite-server \(E[K] + 3\sqrt{\operatorname{Var}(K)}\) exceeds the 2,601 MiB physical pool (`5,079` MiB at `cap 8,192 @ 0.04`, `13,483` MiB at `cap 4,096 @ 0.12`, and `19,041` MiB at `cap 8,192 @ 0.12`), vLLM's block allocator holds waiting requests and preempts growing sequences at the pool ceiling. Time-averaged KV occupancy at \(\lambda = 0.12\) clips at 2,273.2 MiB (87.4% of pool) and 2,141.4 MiB (82.3% of pool), consistent with the closed-loop effective memory factor \(u \in [0.887, 0.982]\), while per-stream decode speed drops from 50 tok/s to 20.1–21.8 tok/s under continuous batching saturation. This clipping directly motivates Theorem 5(b)'s safety-margined capacity \(\tilde\mu_j - z\sigma_j/\sqrt{n}\) to keep open-loop traffic below the eviction ceiling.

## Limits

These experiments tested one dense model (Qwen3-8B), one vLLM version (0.22.0), and deliberately constrained KV pools (1.3–2.6 GiB) so that memory limits bind at 8–32 slots on single-GPU tasks; the unused share \(1 - u\) scales with single-visit pool share rather than absolute GiB. Live open-loop cells used 60 arrivals per cell to bound low-priority GPU card-hours, leaving 16%–23% sampling dispersion on fourth-moment variance estimates at long caps that resolves to under 9% over 2,000 simulated arrivals. Two-tier routing and closed-loop control under these dual limits are evaluated in [phase-diagram.md](phase-diagram.md) and [policy-benchmark.md](policy-benchmark.md).
