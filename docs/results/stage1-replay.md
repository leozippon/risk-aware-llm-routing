# Held-out queue replay under shared KV capacity

Real response lengths and scores drove the replay of 64 unseen questions (32 mathematics, 32 programming), each served once by the gate and at all four specialist budgets. The load manifest was frozen on development data before the held-out phase. Each of six policies received the same 1,000 Poisson arrivals per rate and seed, with five seeds and full drain. The [full comparison](stage1-replay.json) and [phase diagram](stage1-phase.svg) report six offered rates. These are simulation results, distinct from hardware measurements of the individual visits. Before resampling, the gate delivered 21 correct answers on the 64 questions; specialists at none/low/medium/high delivered 20/23/21/23. All visits, including budget and format failures, remained in the denominator.

## The contribution of the quadratic charge

| Offered rate (/s) | Full rule P99 (s) | Constant-footprint P99 (s) | Net value difference, full minus constant [paired 95% interval] | Goodput, full / constant (/s) |
|---:|---:|---:|---:|---:|
| 0.04994 | 17.93 | 17.93 | 0 [0, 0] | 0.0181 / 0.0181 |
| 0.14983 | 18.44 | 18.44 | 0 [0, 0] | 0.0542 / 0.0542 |
| 0.24972 | 18.59 | 18.59 | 0 [0, 0] | 0.0902 / 0.0902 |
| 0.29966 | 18.60 | 18.60 | 0 [0, 0] | 0.1082 / 0.1082 |
| 1.77308 | 24.06 | 24.01 | +0.20 [−0.05, +0.45] | 0.5226 / 0.5204 |
| 3.24649 | 253.32 | 254.83 | +1.40 [−2.49, +5.30] | 0.0533 / 0.0517 |

The price ablation kept the *same* physical allocator, batch rates and convex delay cost. The two pricing rules produced identical reported metrics at the first four rates. At the highest rate the full rule's P99 difference was −1.51 seconds [−5.69, +2.68]; its goodput difference was +0.0016/s [−0.0028, +0.0060]. We do not find an identified net-value or P99 gain from the quadratic charge on this panel. At the highest rate, only one of the five seeds differed between the two rules, including the pressure summaries. All five differed at 1.77308/s, but none of the 21 paired metric intervals at either high rate excluded zero. The intervals condition on these 64 questions and measure arrival/mark variation across seeds, not model or panel uncertainty.

Neither controller chose referral at any offered rate. The full rule used low reasoning on one visit across the five traces at 1.77308/s and two at 3.24649/s. Almost all expert visits used no reasoning. The [calibration state comparison](stage1-calibration.md) explains why the high-complexity representative did not start at high depth even in an idle system. Changing tier assignments as queues build is not the same as compressing a fixed question's budget. Absence of referral already at light load is not a high-load collapse.

## What did change with load?

At 1.77308/s the full rule shifted the fraction sent directly to the gate from 81.90% at light load to 59.96%. Its P99 was 24.06 s, compared with 190.20 s for the mean-rate rule and 385.21 s for static cascading. At the highest offered rate the full rule's P99 was 253.32 s versus 439.59 s for mean rate, but its goodput was **lower** (0.0533 versus 0.1037 correct on-time answers/s). Reducing a deep backlog can improve P99 without maximizing how many easy answers finish in ten seconds. The large finite-trace tails in overload are not stationary percentiles.

Memory pressure was policy-specific. At 3.24649/s, both tiers had waiting work for 55.66% of the full rule's elapsed time on average, yet neither tier spent time at 90% KV. Its average per-seed peak specialist occupancy was about 42%. Least-KV-load, which uses full depth on specialist visits, brought the expert pool to capacity: it averaged about 18% of elapsed time at or above 90% KV there and accumulated 151 simulated expert preemptions across the five traces. Thus the physical system can run out of pages while a policy that mostly uses shallow service remains limited by concurrent service slots. The nominal expert rate did not force expert memory saturation under every policy.

These replays used the original resume rule, under which an evicted visit decoded its retained output again at the decode rate. The [one live eviction](stage1-live.md#queues-under-overload) showed that vLLM rebuilds that output by prefill at negligible cost, so the simulator now rebuilds it during setup. Only Least KV evicted, at the four rates from 0.24972/s up. It averaged 1.2 to 30.2 evictions per trace, and re-decoding cost 85 to 987 visit-seconds per trace. Its results at those rates, including the 151 preemptions and 18% near-full time above, would change under the new rule. They have not been recomputed, because that would reopen the held-out data. The other five policies never evicted, so their results and the full-versus-constant comparison are the same under either rule.

The held-out scored file hashes to `212df5d7b3b0bee6de5e9e7a4b2f78ca622f4e766f177eaef94f092d0ab2de47`; the private six-rate evaluation hashes to `f2ef6feacf94dab5bf6086fdf14111bcdde7af5efcdc1b407cb34da60b389233`. No additional fitting or rate changes followed the holdout.
