# Two-A100 online check

A low-priority Zenith job ran two vLLM 0.22.0 servers at the same time on separate A100-80GB GPUs. Each tier served at most one active request; prefix caching was off. A referral sent the original question to the specialist as a new cold visit. Both servers passed the budget probes before the trace started. This is an online run, distinct from the [isolated response panel and simulation](zenith-stage0.md).

Three policies received the same 12 arrivals (seed 1, 0.1832519874 requests/s). The rate came from the calibration manifest at 1.25 times full-depth specialist capacity. Replay used the same questions and arrival times, with cold visits from the earlier A100 collection. It did not use the durations or generated lengths from this online run. The ordered trace digest was `6568de0fa19309cec89a2cee8df39fb238d221c5b4de8fc68e0d1f921f2016b2`.

| Policy | Gate / specialist visits | Mean delay: live / replay (s) | Mean absolute paired error (s) | P95: live / replay (s) | Live correct out of 12 | Live goodput (/s) |
|---|---:|---:|---:|---:|---:|---:|
| Space-time | 11 / 8 | 6.53 / 8.33 | 1.91 | 14.19 / 17.30 | 8 | 0.0867 |
| Static cascade | 12 / 8 | 9.11 / 11.88 | 2.85 | 19.76 / 26.39 | 8 | 0.0692 |
| Mean rate | 12 / 0 | 0.49 / 0.47 | 0.02 | 0.67 / 0.64 | 4 | 0.0667 |

The live order of mean delays agreed with replay. On this trace, the space-time policy finished more quickly than the static cascade at the same count correct. It was slower than the mean-rate policy, which sent every question to the gate. A mode and budget chosen at arrival agreed with replay on all 36 decisions. For each of space-time and static cascade, one conditional referral outcome differed. The error of 1.91 s for the space-time policy is about 29% of its mean live delay; matching the initial decisions did not make paired delays interchangeable. The mean absolute error was smaller for the gate-only paths.

These are three policy runs on one short open-loop trace, not 36 independent tests of a population tail. The observed P99s were 14.57, 20.09 and 0.67 seconds respectively. Their ordering on 12 arrivals does not verify a population P99 gain, the posited memory mechanism, or a result on L20. The same-hardware-type comparison checks end-to-end routing and reports timing error; it does not establish fidelity under continuous batching.
