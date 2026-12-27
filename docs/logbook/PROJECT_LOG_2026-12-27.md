# December 27, 2026

## Deadlines on one replica

Audited the pooled benchmark against the per-replica service assumptions. A request may fit the pooled free space while exceeding every individual replica's free space. The new admission solver checks residual time and paged KV at each distinct departure. Its output matched exhaustive token execution on 1,000 seeded small states.

For live evaluation we chose simultaneous waves with 2, 6 and 12 second deadlines. The primary outcome is correct responses by deadline divided by all offered requests. A decline, an error and a late answer each earn zero. The policies use the same questions and deadlines, with policy order rotated across waves. The idle comparison isolates the effect of accounting for earlier reservations.

## Corrections to the earlier evidence

The earlier live and simulated rankings differ for stationary JSQ and slot-only routing. Historical accuracy included the assigned fallback value on declined requests. The [policy report](../results/policy-benchmark.md) now distinguishes welfare, correct answers, coverage and drain-dependent goodput. The [review map](../revision-map.md) identifies open questions. The non-streaming runner now emits null for time to first token and time per output token because it observes only completion time.

## Prompt calibration

Partition fitting and classification now use the same gate prompt. Reversing graded rows no longer moves the median. Rerunning both [phase maps](../results/phase-diagram.md) changed nine development and seven held-out assignments. The separately fitted information values have small reversals at some loads.

## Keeping a fast answer

The [answer-upgrade analysis](../results/answer-upgrades.md) solves the worst-case replacement problem and checks the formula against finite transport programs. The direct specialist had the best worst-case score at each of three measured-throughput proxies. These budgets reuse prior burst traffic. The replay cannot measure per-request end-to-end latency.

## Planning a burst

The independent replay on 26 waves of 16 requests exposed a loss from allocating deep caps in arrival order. At the fitted rates, guarded admission produced 126 timely correct answers and declined 50 requests. Reserving the shortest viable responses before upgrading produced 132 and declined none. The joint optimizer produced 136 and declined 13. The baseline without reasoning scored 132 with 57 late responses. With 40% longer decode steps it beat both alternatives. The replay treats truncated answers as wrong and assumes clipping preserves the earlier prefix.

The original four-policy submission used source revision `ecc346a`. The follow-up added a comparison of cap zero, guarded admission, reserve-first and joint planning. Both targeted seed 42 and the same six waves. Paired comparisons require a complete set of matching waves.

## Measurement checks

Quota checks previously counted partial results when a storage scan timed out. The nested measurement now fails on a read error or timeout. A separate complete scan measured 52.21 GiB, below the unchanged 92 GiB staging guard.

The integer solver accepted a constructed assignment one nanosecond beyond its deadline. The current solver rechecks every selected cap together against the model and fails on infeasibility. This check was added after the first two submissions and before the successful Zenith rerun. All primary replay scores were unchanged.

Ten further question and deadline reshuffles gave reserve-first 2.7 fewer timely correct answers on average than cap zero and 47.4 fewer misses. Joint planning averaged 0.2 more timely correct answers and 36.5 fewer misses. The [deadline analysis](../results/deadline-routing.md) reports the limits of these comparisons.

Both initial low-priority submissions stopped at input loading. The launcher's legacy default panel lacked the held-out split. Deadline runs now select the complete panel and check both held-out files before submission. We combined the two planned comparisons into one six-policy protocol to share calibration and rotate all six orders evenly. Neither failed run contributes observations.

## Independent choices and joint planning

The live calibration made the best individual choices jointly feasible. The optimizer now checks this condition before calling the integer solver. At the measured rate it held on all 26 replay waves, compared with one at the historical rate. The shortcut preserved the replay decisions and scores. Live timing comes from the version without the shortcut.

## Timely answers and format failures

The low-priority Zenith rerun at `b4647d0` completed six paired waves, or 576 executions of 96 questions. Immediate service and each adaptive policy returned 35 correct answers on time. All 11 late immediate responses arrived by deadline under adaptive service with unclosed code fences. The [live report](../results/deadline-routing.md#live-results) separates timely validity from correctness and latency. Immediate service led on timely validity by 84 to 80 and generated 9,611 fewer tokens.

The replay now measures the change in timely correctness from shortening only final answers. It verifies the gain and loss counts against the independent event calendar and withholds the comparison when either plan exceeds memory. The live comparison checks paired actions, format status and outcome changes. All 66 tests passed.
