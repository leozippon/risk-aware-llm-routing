# Allocator physics, decode rates and live preemption

Hardware probes and two-GPU open-loop checks on Zenith A100-80GB servers running vLLM 0.22.0 establish four physical facts for the [problem formulation](../problem-formulation.md): KV memory grows linearly in 16-token pages per decoded token, per-stream decode speed varies by up to 40% across GPU runs, vLLM rebuilds an evicted visit's retained output by prefill at roughly 60 µs per token rather than by re-decoding, and an engine can block admission on a large pending prompt while pages remain free.

## Active KV page growth and isolated service probe

One low-priority Zenith job (`jr0MRRkFog`) loaded dense BF16 Qwen3-1.7B (gate) and Qwen3-8B (specialist) separately on one A100-80GB in eager mode with synchronous scheduling and prefix caching disabled. A planned Qwen3.5 hybrid pair did not pass input weight verification and was not tested on SM80; no KV slope was inferred from configuration files. The probe artifact hashes to `24bea3d7c87179c78b7ffdbd8b39caa3a7409ab1dcd06e6f5a8f3fa3fb87fd00`.

The probe counted active KV blocks attached to running requests and reconciled them against the physical pool, rather than reading preallocated device totals from `nvidia-smi`. Repeated singleton prompts and decode steps crossed 16-token page boundaries with zero residual blocks against a linear page-rounded fit. Each tier's pool admitted one full 9,248-token singleton with a nominal slot limit of eight.

| Tier | Usable KV (MiB) | Growth slope \(\gamma\) (MiB/token) | 32-token prompt TTFT (ms) | Per-stream decode rate at 1 / 2 / 4 / 8 active (tok/s) |
|---|---:|---:|---:|---:|
| Qwen3-1.7B gate | 2,023 | 0.109375 | 18.55 | 59.35 / 55.03 / 55.15 / 54.95 |
| Qwen3-8B specialist | 2,601 | 0.140625 | 20.68 | 51.44 / 51.73 / 51.71 / 51.38 |

Concurrency is the number of streams actually decoding, not submitted requests. In these repeated short-prompt windows the specialist decode rate stayed nearly flat from one to eight active streams. Larger concurrency scaling up to 32 active streams was measured in the separate [capacity validation](capacity-validation.md).

In a concurrent pressure check on the same server, eight half-context prompts arrived together. Each tier reached at most three running requests, up to seven waiting, and 77.08% peak allocated KV. The allocator denied 248 repeated scheduling attempts per tier with zero preemptions and zero time above 90% KV. A pending prompt whose initial pages do not fit blocks admission even while a quarter of the pool is free.

## Inter-run GPU speed drift and live preemption cost

Three low-priority Zenith jobs (`eFu5IuOUet`, `DHt2hsSaSP`, `FDPiUm3jCl`) served two-tier open-loop traces on separate pairs of A100-80GB GPUs with up to eight active sequences per tier and prefix caching disabled. Each load sent the same 64 arrivals (seed 1) across six routing policies (1,152 total requests, zero failures) at light (0.04994 req/s), mid/expert (0.29966 req/s) and overload (3.24649 req/s) rates.

Live mean delay differed from isolated-probe replay by −3% to −12% at light load, +14% to +22% at mid load and +18% to +37% at overload. Leaving one policy out to estimate a single live decode rate per tier within each run reduced visit-time error from 4%–22% down to 1%–5%.

| Load job | Offered rate (req/s) | Live gate rate (tok/s) | Live specialist rate (tok/s) | Visit-time error, probe / live rate |
|---|---:|---:|---:|---:|
| Light (`eFu5IuOUet`) | 0.04994 | 63.6 | 52.5 | 4%–11% / 1%–3% |
| Mid (`DHt2hsSaSP`) | 0.29966 | 47.8 | 39.3 | 14%–20% / 2%–3% |
| Overload (`FDPiUm3jCl`) | 3.24649 | 45.8 | 39.4 | 16%–22% / 2%–5% |

At one active stream the gate ran at 64.5 tokens/s in the light job and 50.9 tokens/s in the mid job, so speed is a property of the allocated GPU run rather than the arrival rate. Taking a rate from another run leaves 24%–40% visit-time error between the light job and the other two. Within the overload run the gate slowed about 10% between three and eight active streams. Greedy decoding was also only partly repeatable across runs (35 of 64 live specialist outputs matched recorded lengths exactly at mid load). Because an offline probe cannot predict a future allocation's clock speed, the online controllers track decode speed from live engine token counters during execution.

Under overload (3.24649 req/s) the gate queued under every policy, reaching 17–36 waiting requests with peak gate KV of 30% (slot-limited). Reconstructing first-come-first-served eight-slot waits matched vLLM's own queue-time histogram within 0.2% across all policies and tiers. Re-simulating each overload trace with live lengths and the leave-one-out live rate reproduced peak gate waiting within one request, total gate waiting within 5%, and mean sojourn delay within 1.3 s for every policy (mean absolute paired delay error fell from 2.9–6.2 s with probe rates to 0.16–1.26 s).

One policy (Least KV, which routed specialist visits at full reasoning depth) filled the specialist KV pool to 99.9% under overload, spending 12 s at or above 90% KV with 260 denied allocation attempts and one preemption confirmed by both the Prometheus counter and the scheduler observer. Live, that preempted visit suffered a 6.4 s block and finished 125.7 s after arrival, because vLLM 0.22.0 rebuilds an evicted sequence's retained prefix and output as a single prefill pass at roughly 60 µs per token. An earlier simulator that re-decoded retained output at ~19 ms per token added 103 s of spurious recomputation to the same request (221.0 s total), overcharging each eviction roughly 300-fold. Rebuilding retained output by prefill during setup removed that distortion and brought memory-bound simulation into agreement with live capacity runs.

## Scope and negative findings

The isolated probe's decode rates do not transfer reliably across GPU allocations, and these measurements do not identify the hardware cause of the 40% inter-run spread. In the earlier two-GPU overload runs, the full heuristic controller never exceeded 31% specialist KV occupancy and produced almost identical assignments to its constant-footprint ablation (sending 19 vs 18 of 64 arrivals to the specialist with zero referrals), so those runs did not test KV-memory pricing or reasoning-cap compression. Live preemption cost in open-loop overload rests on a single event; multi-preemption memory saturation is measured in [capacity validation](capacity-validation.md).
