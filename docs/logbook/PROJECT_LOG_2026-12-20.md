# 2026-12-20

Completed the [live comparison at the expert rate](../results/stage1-live.md), which low-priority admission had blocked on 2026-12-09. Live visits were slower than the isolated probe predicted. One live rate per tier, taken from the other policies, reproduced visit times to within 2% to 3%. Submitted the registered light and overload rates as low-priority jobs. Their results are not yet available.

An independent audit reproduced the objective and found no error in the replay or paired statistics. It found that the specialist wait forecast divides queue counts by the full-depth visit rate. Most assigned visits are short, so the forecast is about ten times too high. Mean rate and static triage are also effectively one baseline. A shortest-wait rule is needed. Stage 1 results stand as results for the rule that was frozen.

The absence of a quadratic price effect in Stage 1 follows from its settings. On the 96 development questions the specialist pool holds about 30 no-reasoning jobs and about 7 full-depth jobs, against eight sequence slots. Full depth also costs about 61 points of delay at idle for a 14-point accuracy gain.

A fluid linear program on the same questions, with half the measured specialist pool and a delay coefficient of 0.0003, used all specialist memory up to 0.4 arrivals/s and all specialist slots from 0.6 arrivals/s. Try-then-refer rose from zero to half of arrivals and then fell. This is an in-sample calculation without queueing noise. It motivates the next experiment and contradicts the monotone referral collapse proposed in the [design](../mvp-design.md).
