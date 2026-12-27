# Which answers can finish in time?

A service facing a burst has two decisions. How much of the batch can it promise to finish, and which requests merit extra reasoning? A short answer can be late because another request took the last available slot, occupied the last free pages, or slowed every shared decode step. Even with plenty of memory, giving the first request its best feasible answer can leave no time for the next one.

Our primary outcome is correct answers returned by each request's deadline divided by all offered requests. A wrong, unparseable, late or declined answer scores zero. We count late completions and declines as deadline misses. A response that arrives in time can still fail the required answer format. After observing this failure in the live run, we added a separate count of valid answers on time. It includes parseable wrong answers. Served P95 describes the latency of the responses actually sent.

## From one insertion to a whole burst

[Proposition 13](../theory-proofs.md#proposition-13-deadline-admission-on-one-replica) computes the largest total output that a new request can reserve at a decode boundary. It protects every incumbent through its own deadline and checks KV pages through the last token before release. All lengths reaching their caps together is the worst case in the synchronous model. Its feasibility conditions apply to individual replicas. A [packing counterexample](../theory-proofs.md#replica-packing-cuts-and-counterexample) shows why adding spare pages across replicas can overstate the sustainable reward by an amount proportional to fleet size.

This leads to a compact optimization problem for simultaneous arrivals at an empty replica. Each choice \(a\) has owner \(i(a)\), prompt length \(p_a\), prefill time \(P_a\), total output bound \(x_a\) and estimated probability \(v_a\) of a correct answer. Choose binary \(y_a\), at most one per request and at most \(b\) in all, maximizing \(\sum_a v_a y_a\). No selection means decline. With \(M\) pages of 16 tokens and step time \(\alpha+\beta N\), impose for each distinct output bound \(k\)
\[
\sum_{a:x_a\ge k}y_a\left\lceil\frac{p_a+k}{16}\right\rceil\le M.
\]
For each selected action \(a\), require at \(k=x_a\)
\[
\sum_j P_j y_j+\alpha k+\beta\sum_j\min(k,x_j)y_j\le D_{i(a)} .
\]
The sums run over choices. Each other stream contributes only the number of steps the two share. Page use increases between successive releases, so these rows suffice for every token. This proves equivalence to all-at-cap feasibility for the burst. The [joint solver](../../src/triage/wave.py) implements the time implications with an upper bound from the largest possible contributions of at most \(b\) distinct owners. It breaks equal score ties by fewer reserved tokens. Optimality concerns the development score and these constraints. Real correctness is unknown at dispatch.

The integer formulation is exact under the model. A numerical solver can accept a slightly infeasible schedule. The current implementation rechecks the selected caps against the insertion test before returning them. A regression test exposes a case just one nanosecond past the deadline.

The fast alternative, **reserve-first**, assigns the shortest feasible positive-yield answer to each request in arrival order. It ranks admitted requests by the best standalone increase in estimated correctness per extra output token, with arrival order breaking ties. It temporarily removes each reservation, refunds its prefill time and reinserts the highest-yield feasible upgrade. Both passes finish before service starts. A rejected upgrade leaves the prior reservation intact. By Proposition 13 every accepted change keeps the schedule feasible under the model. The ranking is a heuristic.

The first-pass choice matters even for two arrivals. With prompt lengths eight, step time \((1+N)/32\) seconds and deadlines 2.3 and 1.8 seconds, the first request can take 32 tokens alone for estimated value 0.7. Adding a 16-token second request would push the first past 2.3 seconds. Two 16-token answers can both finish in about 1.501 seconds, for combined value \(0.6+0.3=0.9\). The [exhaustive tests](../../tests/test_wave.py) include this example.

### When independent choices are optimal

Let \(a_i^0\) maximize development yield among actions that can serve request \(i\) alone, breaking ties toward fewer output tokens. Decline is available at zero value and zero work. Every action in any feasible batch is feasible alone because removing streams only frees slots and pages and shortens processing. Hence \(\sum_i v_{a_i^0}\) bounds every batch score from above.

If the vector of individual choices passes one joint feasibility test, it attains that bound. It also minimizes total reserved tokens among all maximizers since each request must attain its own maximum. Guarded admission makes the same choices with the same tie order. Indeed, each incoming winner fits the already chosen subset. An infeasible vector need not imply a strict loss if some requests have tied alternatives. With unique individual maxima, failure does imply a strict loss for a finite menu. This gives an exact early exit for [joint planning](../../src/triage/wave.py). Reserve-first may take a different path because its short initial reservations can use a different prompt template.

For fixed choices that fit the slot and page limits, write \(P\) for their total prefill time and multiply every decode step duration by a common factor \(s>0\). The exact boundary for this vector is
\[
s^*=\min_{i\ \mathrm{served}}\frac{D_i-P}{\alpha x_i+\beta\sum_{j\ \mathrm{served}}\min(x_i,x_j)}.
\]
An empty plan has infinite tolerance. For a nonempty plan, substituting into each deadline row proves feasibility precisely when \(s\le s^*\). At \(s=1\) a value above one measures the slowdown the plan can absorb. A single unusually tight deadline can set the limit even when most answers have ample slack. On a finite fixed menu the optimal batch score is a nonincreasing step function of \(s\), since each vector leaves the feasible set at its own boundary. The chosen vector can change as the speed changes. Its tolerance is not a bound for a different plan.

## Experimental design

We use the specialist alone to isolate depth and admission. The [separate upgrade study](answer-upgrades.md) asks whether to replace an already available gate answer. The [graded panels](answer-elicitation.md) contain 420 development and 420 disjoint evaluation questions across math, multiple choice and code. This is a new analysis of a previously examined evaluation panel. It has no untouched confirmation split.

The development menu crosses reasoning caps 0 and 512 with answer windows doubling from 16 to 64 tokens for math and multiple choice, and to 1,024 for code. A thinking request also reserves one closing token. At each domain and cap we estimate yield by the fraction of development answers that were both correct and short enough for the window. We omit zero-yield options. The inputs are the domain, actual template lengths, deadline and serving parameters. This assumes the task type is available at dispatch.

The [live runner](../../scripts/run-deadlines.py) and [replay](../../scripts/replay-deadlines.py) shuffle without replacement using seed 42. Each burst has 16 offers with 2, 6 and 12 second deadlines cycling across the stream. Each policy sees the same questions and deadlines. The nominal replica has 16 slots and 1,156 pages. We compare the following decisions.

| Policy | Decision |
|---|---|
| Cap zero | Answer immediately with the full domain answer window. |
| Cap 512 | Allow up to 512 reasoning tokens and the full answer window. |
| Idle | Choose the highest-yield option fitting the request alone. |
| Guarded | Choose the highest-yield option fitting alongside all earlier reservations. |
| Reserve-first | Reserve short answers and then spend spare capacity on upgrades. |
| Joint | Optimize all reservations together using the integer program. |

## Live results

The low-priority Zenith run at `b4647d0` served Qwen3-8B with vLLM 0.22.0 on one A100-80GB. Six waves supplied 96 distinct questions, 32 per deadline. Rotating the policy order put each policy first once. All 576 executions completed without declines or service errors. The common arrival clock includes prompt rendering, planning, submission and HTTP completion. Grading runs outside this clock. The decision column includes tokenization and planning for an entire wave. The independent-choice shortcut was added after this run.

| Policy | Correct on time | Valid on time | Late | Invalid on time | Output tokens | Served P95, s | Mean decision, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cap zero | 35 | 84 | 11 | 1 | 6,796 | 7.49 | 18.49 |
| Cap 512 | 13 | 25 | 69 | 2 | 58,547 | 23.49 | 18.26 |
| Idle | 35 | 80 | 0 | 16 | 16,407 | 10.15 | 18.45 |
| Guarded | 35 | 80 | 0 | 16 | 16,407 | 10.22 | 18.94 |
| Reserve-first | 35 | 80 | 0 | 16 | 16,407 | 10.29 | 19.62 |
| Joint | 35 | 80 | 0 | 16 | 16,407 | 10.28 | 27.93 |

All four adaptive policies chose identical reasoning caps and answer windows on every question. Their lengths, parse outcomes and correctness also matched request by request. All 11 late cap-zero responses were code answers, two of them correct. Under adaptive service all 11 arrived on time with an unclosed code fence. Four more questions lost a valid timely answer and none gained one. Ignoring deadlines, cap 512 led with 46 correct answers, ahead of cap zero at 37 and each adaptive policy at 35.

Compared with cap zero, each adaptive policy gained timely correctness on three questions and lost it on three. Across six paired waves, the mean change was 0 percentage points with an exploratory 95% Student interval of [−9.28, +9.28]. Changes in timely validity and misses were −4.17 [−9.52, +1.19] and −11.46 [−24.19, +1.27] percentage points. These intervals use five degrees of freedom. One allocation and six waves give little precision for differences between policies.

The service contract determines how to value these changes. Award one unit per timely correct response, charge \(\lambda\) for a missed deadline, \(g\) for an invalid response on time and \(c\) per output token. The two penalties apply to disjoint outcomes. On these 96 offers, each adaptive policy gained
\[
11\lambda-15g-9{,}611c
\]
relative to cap zero. Equal positive penalties favor immediate answers for every nonnegative token price. A contract that rewards completion alone can favor incomplete code.

### Why the planners agreed

Probes generating 256 tokens per stream took 4.6811 seconds for one stream and 5.1470 seconds for 16. These effective rates of 54.69 and 49.74 tokens per second made the individual winners feasible together at their full caps in all six waves. The smallest deadline slack in each wave ranged from 0.419 to 1.492 seconds. The critical multiplier \(s^*\) ranged from 1.151 to 1.188. This explains why coordinating choices could not raise the modeled score.

At the same measured rates the individual winners fit in all 26 evaluation waves, occupying 226–404 of 1,156 pages with \(s^*\) between 1.136 and 1.188. At the historical rates below they fit in only one of 26 waves, with \(s^*\) between 0.935 and 1.001. The live comparison therefore leaves the value of joint planning under contention open. A discriminating trial would use new questions, vary deadlines across the individual plan's feasibility boundary and record how often the policies actually disagree.

Using the live calibration to replay the same 96 offers predicted 37 timely correct answers, 85 valid on time and 10 misses for cap zero. The corresponding predictions were 10, 25 and 69 for cap 512 and 35, 80 and zero for each adaptive policy. The replay uses historical generations and rates from the tested allocation. It does not measure forecasting accuracy on a new allocation.

## Replay results

The replay uses 26 full waves, leaving four questions unused. All prefills run before decode at 60 microseconds per prompt token. An independent event calendar advances between observed completion lengths and checks pages before simultaneous releases. Clipping assumes the recorded generation prefix survives the shorter answer window and counts a truncated answer as wrong. Actual decoding can change with batching. The calendar excludes network, tokenization and planning time.

We fit the step law at [47.2 and 39.8 tokens per second](../problem-formulation.md#coupled-dual-resource-serving-physics) for one and 16 streams. The table gives correct answers on time and misses, each out of 416. The speed shocks occur after planning. Planning times are local per-wave means from one run and exclude offline menu fitting. The timing run preceded the independent-choice shortcut.

| Policy | Fitted time | 20% shorter steps | 40% longer steps | Mean plan, ms |
|---|---:|---:|---:|---:|
| Cap zero | 132 / 57 | 136 / 50 | 128 / 65 | <0.01 |
| Cap 512 | 10 / 406 | 55 / 299 | 4 / 412 | <0.01 |
| Idle | 131 / 52 | 142 / 0 | 94 / 172 | 0.26 |
| Guarded | 126 / 50 | 126 / 50 | 93 / 176 | 0.89 |
| Reserve-first | 132 / 0 | 132 / 0 | 118 / 91 | 1.37 |
| Joint | 136 / 13 | 136 / 13 | 116 / 119 | 44.01 |

All nominal misses for the three reservation policies were declines. Reserve-first preserved coverage but truncated 66 recorded answers, including 29 that were originally correct. It assigned thinking to 42 requests, compared with 80 under guarded admission and 53 under joint planning. Reserve-first captured 122.31 of the joint optimizer's 125.76 expected correct answers on the development score. This ratio describes one sample and offers no approximation guarantee.

At fitted speed the counts of valid answers on time were 356 for cap zero, 10 for cap 512, 313 for idle, 308 for guarded, 347 for reserve-first and 345 for joint. The replay treats every shortened generation as invalid. This assumption can understate validity if a shorter generation still contains a complete answer.

At one quarter of the page budget, the observed-length calendar overflowed in 14 of 26 waves for cap zero and idle and in all waves for cap 512. The replay cannot score those policies without deciding how to queue or evict. Guarded, reserve-first and joint had zero overflows, with 125, 130 and 134 timely correct answers and 55, 35 and 34 misses respectively. The smaller pool is a mathematical stress test. A serving engine may require a larger pool to boot.

The data also show when the choice changes. If a miss costs \(c\) correct answers in addition to the lost credit, nominal joint planning beats reserve-first for \(c<4/13\) and loses for \(c>4/13\). With unexpected 40% longer steps, cap zero beats both on both counts. Replanning with the slower coefficients gives reserve-first and joint 120 timely correct answers and no misses. Cap zero earns 128 with 65 misses. The observed crossover is then \(8/65\). These are sensitivity calculations on the same waves, with no inference about population thresholds.

### Who can benefit from clipping?

Hold admissions, prompt templates, reasoning and prefill time fixed. Suppose the original lengths \(z_i\) and clipped lengths \(y_i\le z_i\) both fit in memory. Keep the original quality for an uncut answer and give zero credit to a cut answer. For an uncut request \(i\), the time saved is exactly
\[
\beta\sum_j\left[\min(z_i,z_j)-\min(z_i,y_j)\right].
\]
Subtracting the two completion times cancels prefill and \(\alpha z_i\). Each term is nonnegative. A cut request cannot rescue itself. The net change in timely correctness is the number of uncut correct responses moved across their deadlines minus the number of cut responses previously correct and on time. When \(\beta=0\), clipping cannot help at fixed admissions. It may still allow a different set of requests or reasoning choices.

The [decomposition](../../src/triage/clipping.py) compares each policy with itself using full answer windows. At the historical rates on 26 waves, idle rescued 10 and lost one, guarded rescued zero and lost three, reserve-first rescued zero and lost four, and joint rescued zero and lost three. In the six-wave replay at the live rates, each adaptive policy rescued zero and lost one. These comparisons isolate answer clipping under the replay assumptions. The live comparison against cap zero also changes reasoning and prompt templates.

### Sensitivity to request order

To test how much depends on the particular pairing of requests and deadlines, we repeated the 26-wave replay for each seed from 43 through 52. The reshuffles use the same pool of 420 questions, so they measure sensitivity to assignment and provide no independent replications of model quality. Each cell gives the mean count per 416 offers, with the observed range in parentheses.

| Policy | Timely correct at fitted speed | Misses at fitted speed | Timely correct with 40% longer steps |
|---|---:|---:|---:|
| Cap zero | 137.5 (131–141) | 47.4 (42–56) | 132.3 (124–138) |
| Cap 512 | 5.5 (3–8) | 410.5 (408–413) | 2.9 (0–5) |
| Idle | 137.8 (126–148) | 32.2 (16–47) | 104.9 (95–116) |
| Guarded | 123.4 (111–131) | 56.8 (48–68) | 93.1 (82–101) |
| Reserve-first | 134.8 (128–142) | 0 (0–0) | 120.9 (114–125) |
| Joint | 137.7 (131–143) | 10.9 (7–17) | 120.0 (112–126) |

Relative to cap zero, reserve-first changed timely correctness by −11 to +3 answers, winning twice, tying once and losing seven times. Joint changed it by −5 to +3, winning seven times, tying once and losing twice. Both reduced misses on all ten assignments. Valid responses on time averaged 365.6 for cap zero, 354.2 for reserve-first and 352.0 for joint. The reduced miss count came with fewer valid answers on average.

### Deployment boundary

The modeled clock starts at prefill. The live clock starts at the simultaneous arrival, before prompt rendering, planning and submission. The planner receives the full nominal deadline. A production dispatcher would need to subtract time already spent, reserve a bound for the remaining overhead and verify the actual engine's rate and allocation semantics before promising completion. For scale, adding a constant 44.01 ms to the primary joint replay increases observed misses from 13 to 15 and leaves 136 timely correct answers. This sensitivity calculation cannot capture per-wave variation.

## Relation to prior work

[SOLA](https://proceedings.mlsys.org/paper_files/paper/2025/file/bc82dbfbfa43232be85b8d9838f49c3e-Paper-Conference.pdf) uses state and peak memory estimates for latency scheduling. [DATS](https://personal.utdallas.edu/~dal012580/papers/rtss2026.pdf) protects mandatory token prefixes with memory and deadline guards. [LASER](https://arxiv.org/abs/2606.31580) adapts reasoning to load. [Late but Valuable](https://arxiv.org/abs/2611.11910) measures how a deadline changes the value of reasoning. The proposed contribution here is the exact output cutoff combining every incumbent's overlap time with paged memory through release, and its use for joint reasoning and final-answer reservations. This is a claim about the specified synchronous model. We have not established priority across all scheduling literature.

## Reproduction

Set `DEV_RUN` and `HELDOUT_RUN` to the graded run directories and `PANEL` to the question panel. For the live commands, `STAGED_DEV_RUN` must refer to the development run available to the job. The launcher defaults to the complete panel under the study root and checks for both held-out files before submission. Use its `--panel-dir` option before `start` to override that location. The comparison script expects a fetched, completed run.

```bash
python3 scripts/replay-deadlines.py --dev-run "$DEV_RUN" --heldout-run "$HELDOUT_RUN" --panel "$PANEL" --waves 26
python3 scripts/replay-deadlines.py --dev-run "$DEV_RUN" --heldout-run "$HELDOUT_RUN" --panel "$PANEL" --waves 6 --step 0.01816424437565729 --slope 0.00012132230331189931
scripts/zenith-job.sh --gpus 1 start -- scripts/run-deadlines.py --dev-run "$STAGED_DEV_RUN" --waves 6 --seed 42 --policies cap0 cap512 idle guarded reserve-first joint
python3 scripts/compare-deadlines.py "$ARTIFACTS"
```

The second command replays the live calibration. Change its wave count to 26 for the full panel comparison. Inspect `full_pool_idle_diagnostics` for feasibility and `clipping_effects` for the within-policy changes. For the reshuffles, run the first command once with each integer `--seed` from 43 through 52. For the slower forecast, use the replay flags `--step 0.02929335945263038 --slope 0.00036765749652215897` and read the duration factor 1 rows. The other duration factors apply additional shocks.
