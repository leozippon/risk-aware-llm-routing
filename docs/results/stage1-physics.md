# Stage 1 allocator and service measurements

A low-priority Zenith job ran vLLM 0.22.0 on one A100-80GB. It loaded each dense BF16 model separately. The preferred Qwen3.5 pair had no verified input receipt and was not run; this is not a test of its SM80 kernels. The physics artifact has SHA-256 `24bea3d7c87179c78b7ffdbd8b39caa3a7409ab1dcd06e6f5a8f3fa3fb87fd00`.

The probe counted blocks attached to running requests and checked that those counts reconciled to the physical pool. Repeated singleton prompts and subsequent decode steps crossed 16-token page boundaries. Both tiers had positive measured growth and zero residual blocks against the page-rounded fit. These numbers describe **active allocated pages**, not the change in total CUDA memory reserved by the engine. The chosen pool admits a full 9,248-token singleton; the nominal sequence limit is eight. Prefix caching was off.

| Tier | Usable KV (MiB) | Growth (MiB/token) | 32-token prompt TTFT (ms) | Per-stream decode rate at 1 / 2 / 4 / 8 active (tok/s) |
|---|---:|---:|---:|---:|
| Qwen3-1.7B gate | 2,023 | 0.109375 | 18.55 | 59.35 / 55.03 / 55.15 / 54.95 |
| Qwen3-8B specialist | 2,601 | 0.140625 | 20.68 | 51.44 / 51.73 / 51.71 / 51.38 |

Concurrency for the rate measurements is the number of streams actually decoding, not the number submitted. The rates use repeated short-prompt windows under synchronous eager execution; they should not be carried over to a different engine configuration. In particular, the specialist showed little change in per-stream rate across these windows, not a marked monotone slowdown.

In a separate pressure check, eight requests with half-context prompts arrived together. Each tier reached at most three running requests, up to seven waiting, and 77.08% peak allocated KV. The native allocator denied 248 allocation attempts on each tier; these were repeated scheduler decisions, **not** 248 rejected requests. No preemption occurred and no time was measured above 90% occupancy. A pending long prompt can be unable to fit even while some pages are free. This establishes shared-pool admission competition in the synthetic probe. It does not establish depth compression or a referral transition in the benchmark workload.
