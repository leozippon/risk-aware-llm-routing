# Stage 1 slot and memory capacity test

The [registered test](../study-protocol-stage1.md#slot-and-memory-capacity-test-added-after-the-live-comparison) served only the Qwen3-8B specialist on one A100-80GB with vLLM 0.22.0 and the live comparison's engine flags. Each of 16 cells ran a closed loop over the 96 training and calibration questions with \(2B\) requests outstanding, at one of four reasoning caps and one of four settings of the slot limit \(B\) and the KV pool \(M\). The claim is that a saturated engine runs \(n^*=\min(B,M/f)\) visits on average, where \(f\) is a visit's mean KV memory over its slot time, and that memory binds when \(M/f<B\). These are the slot and memory rows of the [problem formulation](../problem-formulation.md#model).

The job was pre-empted many times and resumed from saved cells. All 11 run directories that wrote a plan hold the identical plan file, and the code differed between their four source revisions only in a refactor that leaves prompts unchanged. The final run reported the claim supported with all 16 cells complete. Its aggregate is the registered result.

## Registered result

Error is mean running divided by \(n^*\), minus one. Slots full is the fraction of the window with all \(B\) slots in use, and slots bind when it is at least one half. "Near" marks cells where \(M/f\) is within 15% of \(B\), where only concurrency is judged. The full pool is 2,601 MiB and the half pool 1,300.5 MiB.

| Slots | Pool | Cap | Predicted \(n^*\) | Mean running | Error | Slots full | Observed binding | Verdict |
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

All 16 cells were tested and passed, so under the registered rule the claim is supported. Every window held at least the required number of completed visits, no visit failed and every trace ended with an empty engine. Two cells passed by about half a point: eight slots with the half pool at cap 4,096 was 14.55% below \(n^*\), and eight slots with the full pool at cap 4,096 was 14.46% below. The two settings with equal \(M/B\) had the same binding resource at every cap, with \(n/B\) of 1.00, 0.95, 0.61 and 0.39 at eight slots and the half pool and 1.00, 0.98, 0.63 and 0.41 at 16 slots and the full pool.

## Reproducibility across GPUs

The run directories hold 105 cell files, but a resumed run copies each completed cell byte for byte, so they contain 26 distinct measurements. Ten cells were measured twice on different GPUs and six once, all 26 passed, and the measurements came from five GPUs, labeled A to E here. The eight-slot cells were repeated because the resume chain broke once.

| Cell | GPUs | Mean running | Per-stream tokens/s | Visits/s | Same output length | Preemptions |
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

Mean running differed between repeats by at most 0.8%. Per-stream decode rate differed by up to 10% and visits per second by up to 9%. GPU E, which ran the last cell, decoded 14% to 16% slower per stream than GPU C at the same running counts with the same pool and cap but a different slot limit. Greedy outputs were only partly repeatable, with 36% to 100% of visits reaching the same length in both measurements. Where every length matched, the two GPUs produced the same 132 preemptions and the same mean running to 0.1% while their speed differed by 5%. Capacity in requests running is therefore stable when tokens per second is not, as the formulation expects when setup time is negligible and the rate cancels in \(f\). The speed spread in this test, up to about 16%, is smaller than the up to 40% between live runs. In the simulator check below, a flat rate up to 56% above the measured ones moved mean running by at most 3.2%.

## Shortfall in memory-bound cells

Mean running equals the mean KV in use divided by the mean KV per running visit. Each cell's ratio to \(n^*\) is therefore exactly the window's KV fraction \(u\) times the planned footprint divided by the footprint observed in the window. The table splits the memory-bound cells of the registered result this way. The long-visit share is the 90th percentile of a visit's final KV (prompt and output) as a share of the pool. Preemptions are counted in the window and recomputed tokens over the whole cell. The mean-length factor is \(f\) divided by the value it takes when \(E[Z^2]\) is replaced by \(E[Z]^2\), with the cell's own lengths.

| Cell | Mean running / \(n^*\) | KV in use \(u\) | Planned / window \(f\) | Long-visit share | Preemptions per visit | Recomputed per needed token | Mean-length factor | Simulator / live |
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

With eight or 16 slots, mean running was 9% to 15% below \(n^*\) in memory-bound cells. With 32 slots it was 0.1% to 3% below. The protocol's scratch simulation, run before the rule was fixed, expected 1% to 14%. Five of the seven memory-bound cells outside the crossover band fall in that range. The half pool at cap 4,096 is half a point beyond its upper end, and 32 slots at cap 2,048 came within 0.1%, closer than its lower end.

The systematic part is pool left unused. While requests waited, the engine held 89% to 98% of its blocks on average. Outside the crossover band the unused share grows with the share of the pool that one long visit holds: 1.8% when a 90th-percentile visit ends at 12% of the pool, 3% to 4% at 20%, 5% to 6% at 31%, 8% at 41% and 11% at 62%. The number of evictions does not track it. At 32 slots and cap 4,096 the engine evicted 4.6 times per visit and left 4.6% of the pool unused, while the half pool at cap 2,048 evicted 2.5 times per visit and left 8.4% unused. The engine recomputed 0.3 to 1.06 tokens for every token it needed once, but a rebuild is a prefill, and at the measured 60 µs per rebuilt token this churn cost at most about 0.3 s per visit.

The other part is the footprint observed in the window, which differed from the plan by −3% to +6%. It has two sources. First, the window holds a subset of the visits. In the eight- and 16-slot cells the visits completed in the window had a footprint 4% to 6% above the plan, within about 1% of the observed footprint, and this adds 4 to 6 points to their shortfall. Over each whole cell the live lengths reproduce \(n^*\) within 1%, or 3.7% at 32 slots and cap 0, so this is sampling rather than drift from the development lengths, and the plan sized each window for a relative standard error of \(f\) of at most 5%. Second, the rate cancels from \(f\) only if it stays constant over a visit's life. In a memory-bound engine few visits run when the resident visits are long, so the per-stream rate is highest when memory per visit is highest, and that phase passes faster. At 32 slots and caps 2,048 and 4,096 the observed footprint was 3% below that of the window's visits, which raised mean running by the same amount. In the simulator, replacing each cell's measured rates of 33 to 50 tokens/s by the probe's flat 51.4 tokens/s lowered mean running by up to 3.2%, most in those two cells.

The second moment matters. Planning with mean length overstates the memory limit by the [factor in the proofs note](../structure.md#one-way-switch-of-the-binding-resource), 1.05 to 1.12 here. The unused pool is about as large as this correction and in the same direction. A mean-length row would have missed mean running by 14% to 23% in the five memory-bound cells with eight or 16 slots and failed four of them under the 15% rule. This comparison was not registered.

The corrected simulator, which rebuilds an evicted visit's output during setup (commit e61d088), was replayed on each of the 26 measurements. Each replay used that measurement's question order, prompt and output lengths, per-stream rates by running count and the probe's 0.021 s setup, with a saturated backlog and the protocol's window rule. Mean running matched within 1% (0.991 to 1.008 of live), the KV fraction within 0.006, and whole-cell preemption counts within 12% wherever there were more than 40. The earlier audit reported agreement within about 8% with a method that is not in the repository. This check uses each run's own lengths and rates, so it is calibration within a run, not a prediction. The simulator admits strictly in order, reserves a resumed visit's prompt and retained output before it runs, evicts the newest visit and pauses admission after an eviction until a visit completes. Those rules are enough to reproduce the unused pool.

For the theory, the fluid memory row is a time average that treats the whole pool as usable whenever requests wait. In no memory-bound cell did mean running exceed \(M/f\), the largest ratio being 0.999, so the row stays an upper bound, which is all T1 uses. As a prediction it is optimistic by the unused share. The honest correction is an effective memory factor \(u\): a saturated engine runs about \(\min(B,uM/f)\) visits, with \(u\) between 0.89 and 0.98 here. The factor comes from the engine's admission and eviction rules, varies with the cap, and falls as one long visit takes a larger share of the pool. It can be measured or simulated but is not derived here.

## Throughput and batch size

In the cap-0 cells the running count stayed at or near the slot limit.

| Running | GPU | Per-stream tokens/s | Output tokens/s | Visits/s |
|---:|---|---:|---:|---:|
| 8 | C | 46.7 | 373 | 1.04 |
| 16 | B | 40.3 | 645 | 1.79 |
| 16 | D | 44.2 | 707 | 1.96 |
| 29.9 | C | 35.8 | 1,068 | 2.95 |

Within a cell and GPU the per-stream rate falls as more visits run, and total output tokens per second rises with diminishing returns. Its elasticity in the running count was 0.94 between 1 and 8 running (half pool at cap 4,096 on GPUs B and D), 0.79 to 0.89 between 8 and 16 (cap 2,048 at 32 slots on C and at 16 slots on D) and 0.72 between 16 and 24 (cap 512 at 32 slots on C). Between the cap-0 cells on GPU C it was 0.80 from 8 to 29.9 running. This supports the batch-dependent rate \(r(N)\) of the formulation's [rate sketch](../problem-formulation.md#t3-kink-pinning-and-four-load-phases-of-the-cap-main-proved-for-one-class), with \(Nr(N)\) increasing and concave, and the elasticity between 8 and 16 is close to the 0.77 estimated from the live runs. Visits per second equaled output tokens per second divided by the window's mean output length within 3% in every measurement. The rate also falls a little with context length. On GPU C at eight running it was 46.7 tokens/s at cap 0 and 44.0 at cap 4,096.

## What is not tested

The test used one dense model, one vLLM version, one seed and question order, and 16-token pages. Six cells were measured once and ten twice, so the spread between GPUs rests on ten pairs. The decomposition, the mean-length comparison and the simulator replay are descriptive and were not registered. The pool is deliberately small, so the unused share found here applies to engines whose long visits fill a similar part of their pool. The test concerns time averages under saturation, not delay or the variance of occupancy, which the T5 run of the validation plan tests.
