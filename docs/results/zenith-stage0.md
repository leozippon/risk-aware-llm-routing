# A100 response panel and queue replay

The closed-form policy avoids much of the static cascade's backlog at high arrival rates. The comparison does not establish a gain from pricing the quadratic memory term. In the matched-state comparison, deleting that term changed none of the reported decisions.

## What was measured

One low-priority Zenith A100-80GB job served 288 distinct GSM8K questions with vLLM 0.22.0. Each question has four measured isolated cold visits: one non-reasoning Qwen3-1.7B response and three Qwen3-8B responses. One worker timed each visit over HTTP. The held-out queue results below are simulations driven by these observations, not online measurements of queue delay.

The train, calibration and official-test panels contained 96 questions each, with no repeated normalized question. Within each arrival seed every policy saw the same arrivals and joint potential responses. Intervals use paired differences across five seeds, each with 1,000 arrivals and full drain. They describe uncertainty conditional on this panel, not variation across new benchmarks or retrained score models. The [aggregate](aggregate-stage0.json) contains the four loads and all eight policies.

## High-load comparison

At 1.25 times isolated full-depth specialist capacity (0.1833 arrivals/s), the comparison was:

| Policy | Quality (points) | Mean convex delay cost | P95 (s) | P99 (s) | Correct within 10 s per second |
|---|---:|---:|---:|---:|---:|
| Space-time | 56.32 | 3.78 | 42.35 | 53.34 | 0.0636 |
| Static cascade | 57.06 | 136.08 | 214.92 | 239.80 | 0.0480 |
| Mean rate | 26.62 | 0.0035 | 0.82 | 1.17 | 0.0486 |

Against the cascade, the paired 95% interval for the change in P99 was [−221.81, −151.09] seconds and that for mean net value was [+39.79, +223.32] points. At 2 times capacity the cascade accumulated a long queue over the finite stream; its P99 approached 1,952 seconds. That figure depends on the run length and is not a stationary tail estimate. At the two lower loads, the cascade's mean net value exceeded that of the space-time policy but both paired differences included zero.

The mean-rate policy made the same choices as the gate-only policy on these streams. It had shorter tails at all four loads but delivered fewer correct answers per request. At the highest load it also had slightly higher goodput (0.0777 versus 0.0749). No policy dominated on quality, delay and throughput together.

## Why this does not verify the proposed mechanism

The selected depth for a fixed calibration question remained 256 tokens at all 18 state points, both with and without generated-token KV growth. Holding the route to direct specialist service did not change this finding. On the joint congestion path the policy chose referral in three of four score bins throughout. Raising only specialist congestion expanded this to four bins at the upper end. The fraction of arrivals that actually made a second visit was 53.4%, 56.1%, 62.4% and 58.2% across increasing loads. The calibrated policy did not show monotone referral collapse.

There are two limits on interpretation. First, one active stream per tier uses little of an 8,192 MiB KV budget: the largest full-cap specialist reservation on calibration was 1.67% of that budget. Arrival rates can build large queues without filling the memory pool. The positive variance surcharge in the memory integral is not evidence that it caused the observed tail improvement. The specialist fit also needed the one-token-equivalent setup assumption; the data did not separately identify a positive affine intercept. A cold model visit is real, but this fit cannot establish that specialist setup is longer than gate setup.

Second, the short budget measured the ability to *return a usable answer in the specified format*. At 64 tokens all 288 specialist responses exhausted both allowances and lacked a valid terminal numeric answer. On calibration the gate and the 256- and 768-token specialist visits returned valid finals on 22, 31 and 32 of 96 questions; 21, 30 and 31 were correct. Neither a zero score nor a flat quality increment identifies mathematical ability independently of final-answer formatting. We retained these failures in every policy's denominator and did not rescore the test panel. A follow-up that separates memory pressure from queue length, or answer formatting from reasoning depth, needs an independently specified comparison.
