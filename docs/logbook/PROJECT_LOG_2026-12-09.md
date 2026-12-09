# 2026-12-09

## Stage 0

Registered the [single-stream comparison](../study-protocol.md) before fitting or evaluating responses. The memory variance surcharge follows from integration; the proposed compression rate and referral collapse require additional assumptions (see [derivation](../structure.md)).

Completed 1,152 isolated cold responses and the paired queue replay on a low-priority Zenith A100. The three splits contained 96 distinct GSM8K questions each. The question-list SHA-256 is `2df1fd0effc3dd2d19d2e929c65e8aa065aa5d8ec920688dbe75ee767bc0099e`. The complete response and simulation files matched their manifest hashes. Independent review reconstructed the seed-level differences and found no split overlap or missing arm. The [results](../results/zenith-stage0.md) distinguish high-load gains over static cascading from the absence of a depth switch caused by generated KV growth.

Completed a separate [two-A100 online comparison](../results/a100-live.md): three policies on the same 12 arrivals, with 35 gate and 16 specialist visits excluding probes. The application used one active stream per tier. After this run the hardware scope was closed on Zenith; no L20 inference was run and no cross-hardware result is claimed.

## Stage 1

Registered the [shared-capacity comparison](../study-protocol-stage1.md) before Stage 1 responses. The newer BF16 Qwen3.5 pair fit the private volume on paper, but its weight transfer did not pass verification. We did not test that pair on SM80 or infer its KV slope from configurations. The fallback was the previously verified Qwen3-1.7B / 8B pair with a new measured pool and batch-dependent rates.

The [allocator measurements](../results/stage1-physics.md) found slopes of 0.109375 and 0.140625 MiB/token in 16-token pages. Eight short streams decoded concurrently. Long simultaneous prompts produced allocator denials and waiting without preemptions. The engine ran in eager mode with synchronous scheduling; these rates apply to that configuration.

Verified the [160-question mixed panel](../results/stage1-panel.md), disjoint normalized statements and the offline WASI programming judge. All 12 pinned source files passed checksum verification. A cold-start timeout and a distinction between the HTTP release string and CUDA wheel version were addressed before collecting the pilot; neither failure produced a benchmark score. All inference jobs used low priority. CPU tests with the HTTP and WASI dependencies enabled passed 145 tests and 36 subtests before the later release-string correction.

The [16-question pilot](../results/stage1-pilot.md) produced 80 paired responses. Specialist arms delivered 4, 4, 3 and 6 correct answers across increasing budgets. Seven of eight math responses in each arm exhausted their 512-token final window without returning a parseable result. The results did not identify an increasing concave quality curve. The primary scoring and control design were retained. A separate calibration-only answer-format check was registered after the pilot; it does not change held-out outcomes.

The complete development export contained 480 responses on 96 questions, including the already scored pilot. The [development freeze](../results/stage1-calibration.md) used 48 calibration questions to set three live rates and six replay rates. High depth delivered 21/48 correct versus 14/48 at none, but the first increase in budget reduced the count to 13/48. The fixed representative selected no reasoning throughout; a direct-specialist memory-price effect appeared only in the lowest score bin at full expert occupancy in the no-wait slice. Both routing controls had an empty referral region in the registered state slices. Frozen evaluator, controller and sampler hashes matched the published source before the held-out workflow was submitted.

Completed the [calibration-only numerical readout](../results/stage1-answer-format.md). It returned a parseable number on all 32 saved math prefix/depth pairs. The correct counts at the four depths changed from 1/1/1/1 to 0/1/4/5 out of eight questions per depth. The extra cold calls did not alter the frozen primary fit or any held-out measurement.

The [held-out replay](../results/stage1-replay.md) used 320 measured responses and the previously frozen rates. Across six rates, five seeds and six policies the 180 traces represent repeated draws from 64 questions, not 180,000 distinct tasks. Independent recomputation of the stored seed summaries reproduced all 630 paired estimates and intervals to numerical precision. Four rates gave identical full and constant-footprint results. In the highest-rate replay both pools queued under the full rule, but neither spent time above the 90% KV threshold; least-KV-load did reach expert memory pressure. No fitted low-load referral band disappeared. Live comparisons are a separate experiment.

## Repository

The maintained public repository is [leozippon/risk-aware-llm-routing](https://github.com/leozippon/risk-aware-llm-routing). The [review-version-2026-02-09](https://github.com/leozippon/risk-aware-llm-routing/tree/review-version-2026-02-09) tag preserves the preceding paper-review snapshot. The new implementation is published as a current source snapshot, without importing private development history. Per-question responses, hidden cases, weights and run logs are not distributed here.
