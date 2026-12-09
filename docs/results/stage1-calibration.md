# Development freeze: quality, depth and referral

The development run completed all 480 gate/depth responses on 48 training and 48 calibration questions. The pilot observations were reused, not regenerated or counted as additional questions. The held-out split was not used for this fit. The frozen manifest digest is `f33743d7f6f3db582d10507f37adb21d9c3e3602eba4124b576b59c36a51e55b` and the scored development file digest is `2be00710e292abae43b104ff5e244e160c9697d6f72fd147ba44735e91b6bb3b`.

| Calibration measure | Gate | None | Low | Medium | High |
|---|---:|---:|---:|---:|---:|
| Math correct / 24 | 6 | 6 | 4 | 9 | 10 |
| Code correct / 24 | 6 | 8 | 9 | 9 | 11 |
| Math unparseable at final cap / 24 | 17 | 18 | 20 | 15 | 14 |
| Code unparseable at final cap / 24 | 3 | 2 | 9 | 10 | 5 |

Specialist correctness increased from 14/48 with no reasoning to 21/48 at high depth. The intermediate totals were 13 and 18. The individual changes (wrong→right / right→wrong) between adjacent depths were 3/4, 7/2 and 7/4. The registered positive, decreasing-slope criterion failed in both domains. At high depth the pooled total output ranged from 219 to 5,121 tokens, with median 4,475 and P95 5,121. There was stronger upper-tail concentration for code at zero reasoning depth: P95 was 5.02 times the median, and the longest three of 24 outputs accounted for 71.6% of the sum of squared lengths. These finite distributions are truncated and domain-dependent. They do not identify an asymptotic tail law.

## What changes when generated KV is priced?

The fixed-state comparison used an 8-by-8 grid of gate and specialist KV fractions in each of two queue slices. A tier with positive occupancy had two running jobs, and either zero or eight waiting jobs depending on the slice. There are four fitted score bins, each with 12 calibration questions. Grid cells are analytical comparisons, not counts of arrivals that visited a state. All physical parameters and delays stayed fixed between the two pricing rules.

For the registered 90th-percentile question, **the direct specialist selected no reasoning at all 128 grid points under both rules**. At idle in its score bin, none and high delivered 2/12 and 3/12 correct on calibration, with mean total lengths of 478 and 3,812 tokens. Even without a KV price at idle, the priced comparison after quadratic delay cost was 15.78 points for none versus −35.38 for high. There was no high-depth starting point from which to compress. When mode was allowed to change, the two rules made different gate/direct-specialist choices at two of the 128 grid points for that representative.

A narrower memory effect appeared in the lowest score bin. At eight of 512 bin-by-state comparisons, the direct specialist optimum changed from low under constant-footprint pricing to none under full pricing. These were all in the no-wait slice at specialist occupancy 1.00; at the adjacent sampled occupancy 0.95 the full rule still chose low. This locates a switch between sampled states, not a measured threshold in arrival rate. Across the 512 comparisons, the unrestricted mode/budget choice differed in four. In cells where both rules actually selected direct specialist service, they chose the same budget. A switch in the optimum *conditional on using the specialist* is not an end-to-end gain or evidence that real arrivals spend time at full occupancy.

No score bin chose try-then-refer at any of the grid points in either pricing arm, including idle. Gate nonresolution was substantial (23/48, including 18/24 in math), but it is not in itself a reason to refer: the gain on unresolved cases must cover a second cold visit and its serial delay cost. There was no low-load referral band in these fitted slices whose high-load collapse could be demonstrated. The static cascade's pooled calibration-optimal specialist budget was none; it still pays for a second visit on unresolved cases.

## Rates fixed for the held-out comparison

The registered formulas gave live rates of **0.0499431**, **0.2996584** and **3.2464920** arrivals/s. The three additional simulation points are 0.1498292, 0.2497154 and 1.7730752 arrivals/s. The offered rates are labels for the experiment; actual simultaneous queues and memory pressure must be measured for each policy. See the [machine-readable calibration and state comparison](stage1-calibration.json).
