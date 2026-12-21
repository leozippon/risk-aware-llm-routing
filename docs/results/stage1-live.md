# Stage 1 live checks at three loads

Each registered load ran as its own low-priority Zenith job with two vLLM 0.22.0 servers on separate A100-80GB GPUs. The three jobs got three different GPU pairs. Each of six policies received the same 64 open-loop arrivals (seed 1) at the light rate of 0.04994, the expert rate of 0.29966 or the overload rate of 3.24649 requests/s. The engine owned admission and batching, with at most eight sequences per tier. All 1,152 requests completed without failures. Replay used the same questions and arrival times with previously recorded responses and the isolated probe's decode rates.

## Outcomes

Paths count gate-only, cascade and direct specialist assignments in the live run. Net value is quality in points minus 0.01 times mean squared delay. Goodput counts correct answers within 10 s per second of the observed window.

| Load | Policy | Paths G / R / S | Mean delay, live / replay (s) | P95, live / replay (s) | Correct, live / replay | Net value, live / replay | Goodput, live / replay (/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Light | Full rule | 56 / 0 / 8 | 6.07 / 6.37 | 8.4 / 9.1 | 26 / 25 | 40.2 / 38.6 | 0.020 / 0.019 |
| | Constant footprint | 56 / 0 / 8 | 6.00 / 6.37 | 8.5 / 9.1 | 26 / 25 | 40.2 / 38.6 | 0.020 / 0.019 |
| | Static cascade | 0 / 64 / 0 | 10.56 / 11.98 | 17.9 / 20.4 | 20 / 22 | 29.7 / 32.3 | 0.012 / 0.011 |
| | Static triage | 56 / 0 / 8 | 6.18 / 6.37 | 8.7 / 9.1 | 26 / 25 | 40.1 / 38.6 | 0.020 / 0.019 |
| | Mean rate | 56 / 0 / 8 | 6.19 / 6.37 | 8.7 / 9.1 | 25 / 25 | 38.6 / 38.6 | 0.019 / 0.019 |
| | Least KV | 54 / 0 / 10 | 14.46 / 16.09 | 68.9 / 71.8 | 25 / 23 | 32.5 / 28.2 | 0.014 / 0.014 |
| Expert | Full rule | 56 / 0 / 8 | 8.05 / 6.59 | 11.4 / 9.3 | 25 / 25 | 38.3 / 38.5 | 0.110 / 0.111 |
| | Constant footprint | 56 / 0 / 8 | 8.08 / 6.59 | 11.0 / 9.3 | 25 / 25 | 38.2 / 38.5 | 0.105 / 0.111 |
| | Static cascade | 0 / 64 / 0 | 13.93 / 12.25 | 24.4 / 21.1 | 20 / 22 | 28.5 / 32.2 | 0.069 / 0.061 |
| | Static triage | 56 / 0 / 8 | 7.93 / 6.59 | 11.2 / 9.3 | 24 / 25 | 36.7 / 38.5 | 0.106 / 0.111 |
| | Mean rate | 56 / 0 / 8 | 8.06 / 6.59 | 11.3 / 9.3 | 24 / 25 | 36.7 / 38.5 | 0.105 / 0.111 |
| | Least KV | 57 / 0 / 7 | 16.51 / 13.70 | 82.5 / 68.1 | 21 / 25 | 23.0 / 32.7 | 0.071 / 0.068 |
| Overload | Full rule | 45 / 0 / 19 | 13.04 / 9.83 | 29.7 / 20.4 | 24 / 25 | 35.1 / 37.8 | 0.290 / 0.405 |
| | Constant footprint | 46 / 0 / 18 | 13.48 / 9.87 | 31.8 / 20.8 | 24 / 25 | 34.8 / 37.8 | 0.299 / 0.405 |
| | Static cascade | 0 / 64 / 0 | 29.53 / 25.00 | 57.1 / 47.1 | 23 / 22 | 24.3 / 26.1 | 0.094 / 0.094 |
| | Static triage | 56 / 0 / 8 | 19.79 / 15.10 | 43.4 / 32.5 | 24 / 25 | 31.9 / 35.8 | 0.192 / 0.228 |
| | Mean rate | 56 / 0 / 8 | 20.10 / 15.10 | 45.6 / 32.5 | 25 / 25 | 33.0 / 35.8 | 0.183 / 0.228 |
| | Least KV | 57 / 0 / 7 | 30.29 / 22.86 | 110.4 / 67.9 | 23 / 20 | 18.5 / 21.9 | 0.060 / 0.070 |

At the light and expert rates no queue formed on either tier, and the full rule, constant footprint, static triage and mean rate made the same assignments. Their differences are one correct answer, which is repeated-run variation in the outputs, not a policy effect. The cascade referred 31 to 32 requests live against 35 in replay. Least KV always uses full reasoning depth on the specialist, which gives it the longest tail. Its choices depend on the sampled memory state, so it assigned two to nine requests differently live and in replay.

Live mean delay was 3% to 12% shorter than replay at the light rate, 14% to 22% longer at the expert rate and 18% to 37% longer at overload. The following sections show that the service rate of each run explains this.

## Service speed

Each visit's time is compared with the simulator's law, a fixed setup time plus output tokens divided by the probe's per-stream rate at the observed number of active streams. The alternative uses one live rate per tier, estimated only from the other five policies at the same load. The error is total absolute visit-time error divided by total observed visit time. Under overload a visit's time excludes its wait in the engine queue. That wait was reconstructed per visit, assuming first-come-first-served admission with eight slots. The reconstructed waits sum to within 0.2% of vLLM's own queue-time histogram for every policy and tier.

| Load | Live gate rate (tokens/s) | Live specialist rate (tokens/s) | Visit-time error, probe / live rate |
|---|---:|---:|---:|
| Light | 63.6 | 52.5 | 4 to 11% / 1 to 3% |
| Expert | 47.8 | 39.3 | 14 to 20% / 2 to 3% |
| Overload | 45.8 | 39.4 | 16 to 22% / 2 to 5% |

The isolated probe measured 55 to 59 tokens/s on the gate and 51 to 52 on the specialist. The light run was faster than the probe on the gate and matched it on the specialist. The other two runs were slower on both tiers. The rate belongs to the run, not to the load. With one active stream the gate ran at 64.5 tokens/s in the light run and 50.9 in the expert run. A rate taken from another run leaves 24% to 40% visit-time error between the light run and the other two, and 2% to 8% between the expert and overload runs. The live-rate correction is therefore calibration within a run, not a prediction. The data do not identify why the GPU pairs differ. Within the overload run the gate slowed about 10% from three to eight active streams, which the probe did not show. The specialist's rate was flat in every run and similar with and without reasoning.

These checks use the output lengths observed live. They test the service-time law, not the prediction of lengths or answers. Outputs were not fully repeatable: at the expert rate, 35 of 64 live lengths for the full rule matched the recorded length exactly.

## Queues under overload

At 3.25 requests/s the gate queued under every policy. The specialist queued only briefly. The table compares the live engines with the replay. Mean waiting is averaged over each version's own window. Queue time per gate visit comes from vLLM's histogram.

| Policy | Gate max waiting, live / replay | Gate mean waiting, live / replay | Live queue time per gate visit (s) | Specialist max waiting, live / replay | Specialist peak KV %, live / replay | Specialist preemptions, live / replay |
|---|---:|---:|---:|---:|---:|---:|
| Full rule | 17 / 15 | 5.4 / 4.4 | 6.2 | 4 / 3 | 31 / 30 | 0 / 0 |
| Constant footprint | 19 / 15 | 5.9 / 4.4 | 6.9 | 3 / 3 | 32 / 27 | 0 / 0 |
| Static cascade | 36 / 33 | 11.8 / 10.9 | 15.6 | 1 / 2 | 22 / 25 | 0 / 0 |
| Static triage | 31 / 27 | 11.8 / 10.2 | 13.2 | 0 / 0 | 24 / 20 | 0 / 0 |
| Mean rate | 30 / 27 | 11.3 / 10.2 | 13.3 | 0 / 0 | 24 / 20 | 0 / 0 |
| Least KV | 32 / 30 | 5.8 / 6.2 | 13.7 | 1 / 0 | 99.9 / 86 | 1 / 0 |

Gate memory peaked at 30%. Queues were slot-limited, which is why the eight-slot reconstruction matches the engine's histogram. The replay's queues were shorter because its service was faster. Re-running the simulator on each live trace with the live paths, live output lengths and the leave-one-out live rate reproduced the overload queues. Peak gate waiting matched to within one request, total gate waiting to within about 5%, and mean delay to within 1.3 s for every policy (13.08 s against 13.04 s for the full rule). Excluding Least KV, the mean absolute paired delay error fell from 2.9 to 6.2 s with probe rates to 0.16 to 1.26 s. Live lengths with probe rates moved the replay's mean delay by at most 1.7 s, so the service rate accounts for most of the replay's gap. The same re-simulation at the light and expert rates cut the paired error from 0.45 to 3.4 s to 0.14 to 0.38 s.

Least KV filled the specialist pool. Memory reached 99.9% and stayed at or above 90% for 12 s, with 260 denied allocation attempts and one preemption. The engine counter and the scheduler observer agree on that preemption, and the server text logs contain no preemption message. The replay with recorded lengths peaked at 86% without eviction. The re-simulation with live lengths also evicted exactly one visit, and the delays point to the same full-depth request. Live, the scheduler observer recorded a 6.4 s block, and the request finished 125.7 s after arrival, about what its length implies plus that block. Recomputation itself took negligible time because vLLM rebuilds the prefix as a prefill. The simulator then resumed an evicted visit by decoding its retained prefix again at the decode rate. That added 103 s of recomputation and put the same request at 221.0 s. The count agreement rests on one event, but the simulator charged that event more than ten times its live cost. Least KV's paired error fell from 7.5 to 2.2 s, and this one request accounts for most of the remainder. The simulator now rebuilds an evicted visit's retained output during its setup time. This re-simulation has not been repeated under the new rule, because the analysis was not saved as a script. The replays with recorded lengths in the tables above never evicted at any load, so they are the same under either rule.

## Policy ranking under overload

By net value the live order was the full rule, constant footprint, mean rate, static triage, static cascade and Least KV. The replay gave the same order, with mean rate and static triage tied because they made identical assignments. Live, those two differed by one correct answer. By mean delay the live and replay orders differ only in swapping static cascade and Least KV.

The full rule sent 19 of 64 arrivals to the specialist, against 8 for static triage and mean rate. This cut mean delay from about 20 s to 13 s and raised goodput from 0.19 and 0.18 to 0.29. The per-arrival saving in delay cost was 3.2 ± 1.0 points against static triage and 3.6 ± 1.2 against mean rate, compared with 2.0 ± 0.6 predicted by the replay. Correct counts were 24, 24 and 25. The net-value differences were 3.2 ± 4.4 and 2.1 ± 2.9 points, and both intervals include zero, because correctness varied between repeated runs on the same questions. The intervals are paired 95% intervals over the 64 arrivals and ignore the correlation that queues create between arrivals. The live data therefore separate the full rule on delay and goodput but not on net value. The full rule and constant footprint made nearly the same choices at every load, so these runs do not test the quadratic charge.

## What is not tested

The probe's rates do not predict live service, and nothing here shows how to predict a run's speed in advance. Eviction frequency under memory pressure rests on one live event, and the specialist pool was full size, so the memory-bound settings of the replay sweeps were not tested. No policy other than Least KV used reasoning depth, so the memory price is not tested. P95 values from 64 requests and one seed are descriptive.
