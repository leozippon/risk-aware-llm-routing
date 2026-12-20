# Stage 1 live check at the expert rate

One low-priority Zenith job ran two vLLM 0.22.0 servers on separate A100-80GB GPUs. Each of six policies received the same 64 open-loop arrivals at the frozen rate of 0.29966 requests/s (seed 1). The engine owned admission and batching, with at most eight sequences per tier. All 384 requests completed. Replay used the same questions and arrival times with previously recorded responses.

| Policy | Gate only / cascade / specialist | Mean delay, live / replay (s) | P95, live / replay (s) | Correct, live / replay | Goodput, live / replay (/s) | Mean absolute paired error (s) |
|---|---:|---:|---:|---:|---:|---:|
| Full rule | 56 / 0 / 8 | 8.05 / 6.59 | 11.4 / 9.3 | 25 / 25 | 0.1100 / 0.1109 | 1.58 |
| Constant footprint | 56 / 0 / 8 | 8.08 / 6.59 | 11.0 / 9.3 | 25 / 25 | 0.1054 / 0.1109 | 1.49 |
| Static cascade | 0 / 64 / 0 | 13.93 / 12.25 | 24.4 / 21.1 | 20 / 22 | 0.0691 / 0.0612 | 3.63 |
| Static triage | 56 / 0 / 8 | 7.93 / 6.59 | 11.2 / 9.3 | 24 / 25 | 0.1055 / 0.1109 | 1.53 |
| Mean rate | 56 / 0 / 8 | 8.06 / 6.59 | 11.3 / 9.3 | 24 / 25 | 0.1055 / 0.1109 | 1.47 |
| Least KV | 57 / 0 / 7 | 16.51 / 13.70 | 82.5 / 68.1 | 21 / 25 | 0.0708 / 0.0680 | 12.60 |

The cascade referred 32 of its 64 requests. Four policies made the same number of assignments to each tier, so this run does not separate them. Small differences among them are repeated-run variation, not policy effects. Least KV had the longest tail because it always uses full reasoning depth on the specialist. Its choices depend on the sampled memory state, and it assigned nine requests differently live and in replay. The cascade's referral outcome differed on seven requests. The other four policies followed the same paths in both.

## Where the timing error comes from

Live mean delay was 14% to 22% longer than replay for every policy. Neither tier had a queue in either version, so the gap comes from the visits themselves. Over the live visits the gate ran at about 47 to 48 tokens/s per stream and the specialist at about 39, against 55 to 59 and 51 to 52 in the [isolated probe](stage1-physics.md). Specialist speed was similar with and without reasoning and changed little with the number of active streams. The run does not identify which difference between the probe and the live servers causes the slowdown.

Replacing the probe rates with one live rate per tier, estimated only from the other five policies, reduced the total absolute error in visit time from 14% to 20% down to 2% to 3%. This check uses the output lengths observed live. It tests the service-time law, not the prediction of lengths or answers, and the policies share the same 64 questions. Outputs were not fully repeatable either: for the full rule, 35 of 64 live lengths matched the recorded length exactly.

## What is not tested

No queue, preemption or near-full specialist memory occurred at this rate. The run therefore does not validate the simulator's queueing, admission or preemption behavior, and it does not test the memory price. P95 values from 64 requests are descriptive.
