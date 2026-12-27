# December 27, 2026

## Deadlines on one replica

Audited the pooled benchmark against the per-replica service assumptions. A request may fit the pooled free space while exceeding every individual replica's free space. The new admission solver checks residual time and paged KV at each distinct departure. Its output matched exhaustive token execution on 1,000 seeded small states.

For live evaluation we chose simultaneous waves with 2, 6 and 12 second deadlines. The primary outcome is correct responses by deadline divided by all offered requests. A decline, an error and a late answer each earn zero. The four policies use the same prompts and deadlines, with policy order rotated across waves. The idle comparison isolates the effect of accounting for earlier reservations.

## Corrections to the earlier evidence

The earlier live and simulated rankings differ for stationary JSQ and slot-only routing. Historical accuracy included the assigned fallback value on declined requests. The [policy report](../results/policy-benchmark.md) now distinguishes welfare, correct answers, coverage and drain-dependent goodput. The [review map](../revision-map.md) identifies open questions. The non-streaming runner now emits null for time to first token and time per output token because it observes only completion time.

## Prompt calibration

Partition fitting and classification now use the same gate prompt. Reversing graded rows no longer moves the median. Rerunning both [phase maps](../results/phase-diagram.md) changed nine development and seven held-out assignments. The separately fitted information values have small reversals at some loads.

## Keeping a fast answer

The [answer-upgrade analysis](../results/answer-upgrades.md) solves the worst-case replacement problem and checks the formula against finite transport programs. The direct specialist had the best worst-case score at each of three measured-throughput proxies. These budgets reuse prior burst traffic. The replay cannot measure per-request end-to-end latency.
