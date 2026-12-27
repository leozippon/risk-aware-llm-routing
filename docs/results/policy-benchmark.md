# Live two-A100 and out-of-sample routing policy benchmarks

These historical benchmarks compare the two-tier welfare controllers in `scripts/run-routing.py` on A100 hardware and in discrete-event simulation (DES). The development panel supplied action estimates and partition cutoffs. Each split has 420 questions and 5,040 graded visits. The evaluation traces sample held-out questions with replacement. Policies within each regime share arrivals and questions. The simulator replays recorded held-out outcomes, while live serving generates fresh answers.

The objective credits a served request with correctness minus the fallback value 0.20 and a delay charge of 0.005 per second. Declining earns zero net welfare. The 30 s threshold is a reporting metric. The separate [one-replica deadline test](../theory-proofs.md#proposition-13-deadline-admission-on-one-replica) requires explicit residual caps and deadlines. These runs used a fast gate, referral thresholds 0.3, 0.5 and 0.7, risk parameter 1.645 and Lyapunov scale 4.0.

## Live two-A100 out-of-sample hardware results (`dev -> heldout`)

Two jobs served Qwen3-1.7B on GPU 0 (gate, 2,023 MiB KV pool, 8 slots) and Qwen3-8B on GPU 1 (specialist) under vLLM 0.22.0 with prefix caching disabled, synchronous V1 scheduling (`EventObserverScheduler`), 100 ms `/metrics` feedback into `RateTracker`, and offline WASI CPython code grading. All 14 live cells (`2,240` offered arrivals across 160 paired CRN `heldout` requests per cell) finished with zero HTTP failures, zero censored requests, and complete server drain.

The specialist used 24 slots with 75% of the physical KV pool for the stationary and burst runs and 32 slots with the full pool for the other stationary run. Both have 81.3 MiB of physical memory per slot and about 76.5 MiB effective. The 16-slot half-pool configuration shares this ratio in simulation. The burst lasted 160, 50 and 160 seconds at the three rates shown below.

The quality column averages binary correctness for served requests and the fallback credit for declines. Delay includes declines at zero seconds. On-time accuracy counts correct answers within 30 s per offered request, with declines counted as failures. Goodput divides that count by the elapsed time through each policy's last completion, so differences in drain time affect the ratio. The confidence intervals describe individual policy means using batch means. They give no paired interval for a policy difference or between-run uncertainty.

| Live regime (160 arrivals/cell) | Policy | Live welfare (95% CI) | DES welfare | Live quality | Mean / P95 / CVaR95 delay (s) | Live KV preempts (denials) | Decline | On-time acc | Goodput (/s) | Decision mean / P99 (µs) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| Stationary `B=24, pool=0.75, rho=0.375` (trace UB `0.5846`) | `two-price` | `+0.2913 ± 0.0627` | `+0.2825` | 55.5% | `12.74 / 42.06 / 43.30` | `0 (0)` | 18.1% | 38.8% | `0.135` | `61.1 / 139.4` |
| Stationary `B=24, pool=0.75, rho=0.375` | `primal-dual` | `+0.2333 ± 0.0677` | `+0.1849` | 47.1% | `7.59 / 42.40 / 68.77` | `0 (0)` | 29.4% | 36.2% | `0.135` | `299.4 / 557.4` |
| Stationary `B=24, pool=0.75, rho=0.375` | `slot-only` | `+0.0439 ± 0.1345` | `-0.0690` | 63.7% | `78.72 / 132.28 / 163.03` | `398 (18,222)` | 0.0% | 7.5% | `0.020` | `59.4 / 126.6` |
| Stationary `B=24, pool=0.75, rho=0.375` | `jsq` | `+0.0206 ± 0.0829` | `+0.0546` | 27.5% | `10.87 / 74.87 / 166.74` | `9 (5,230)` | 0.0% | 23.1% | `0.070` | `3.4 / 5.5` |
| Stationary `B=24, pool=0.75, rho=0.375` | `static-cascade` | `-0.3673 ± 0.2145` | `-0.4132` | 56.2% | `145.96 / 484.88 / 528.34` | `279 (38,103)` | 0.0% | 20.6% | `0.033` | `1.2 / 2.4` |
| 6.25x burst `0.27->1.6875->0.27` (trace UB `0.6059`) | `two-price` | `+0.2515 ± 0.0763` | `+0.2467` | 52.9% | `15.45 / 47.47 / 53.87` | `52 (1,540)` | 17.5% | 35.6% | `0.144` | `61.5 / 163.0` |
| 6.25x burst `0.27->1.6875->0.27` | `primal-dual` | `+0.2230 ± 0.0736` | `+0.1847` | 46.9% | `9.14 / 42.56 / 55.93` | `0 (0)` | 21.9% | 37.5% | `0.149` | `286.6 / 565.5` |
| 6.25x burst `0.27->1.6875->0.27` | `slot-only` | `+0.1039 ± 0.1328` | `+0.0823` | 66.2% | `71.73 / 133.49 / 147.66` | `282 (9,563)` | 0.0% | 15.0% | `0.053` | `66.7 / 168.7` |
| 6.25x burst `0.27->1.6875->0.27` | `jsq` | `+0.0091 ± 0.0706` | `+0.0433` | 25.6% | `9.43 / 72.30 / 147.10` | `11 (6,628)` | 0.0% | 20.6% | `0.079` | `3.3 / 6.2` |
| 6.25x burst `0.27->1.6875->0.27` | `static-cascade` | `-0.4845 ± 0.3057` | `-0.4806` | 57.5% | `171.90 / 624.54 / 658.22` | `321 (38,923)` | 0.0% | 19.4% | `0.029` | `1.7 / 3.2` |
| High-concurrency `B=32, pool=1.0, rho=0.50` (trace UB `0.5846`) | `two-price` | `+0.3076 ± 0.0789` | `+0.2883` | 57.9% | `14.23 / 42.15 / 43.08` | `0 (0)` | 14.4% | 39.4% | `0.176` | `51.5 / 111.8` |
| High-concurrency `B=32, pool=1.0, rho=0.50` | `primal-dual` | `+0.1956 ± 0.0675` | `+0.1962` | 43.9% | `8.62 / 41.60 / 71.35` | `0 (0)` | 25.6% | 35.0% | `0.151` | `270.0 / 565.9` |
| High-concurrency `B=32, pool=1.0, rho=0.50` | `slot-only` | `+0.1391 ± 0.0906` | `+0.0031` | 68.8% | `69.69 / 122.29 / 140.72` | `372 (12,476)` | 0.0% | 6.9% | `0.024` | `53.0 / 109.1` |
| High-concurrency `B=32, pool=1.0, rho=0.50` | `static-cascade` | `-0.1761 ± 0.1607` | `-0.2763` | 56.9% | `108.97 / 364.23 / 402.51` | `249 (25,688)` | 0.0% | 20.0% | `0.043` | `1.4 / 2.5` |

In the two stationary runs, `slot-only` reached full KV occupancy with mean specialist concurrency of 9.07 of 24 and 11.95 of 32. Both dual-price policies recorded zero preemptions and denials. Relative to `slot-only`, the unrounded goodput ratios were 6.67 and 7.42 for `two-price` and 6.70 and 6.34 for `primal-dual`. These comparisons include differences in admission and cap choice. In the burst, `primal-dual` recorded zero preemptions and `two-price` recorded 52. The latter used the schedule-average rate of 0.462 requests/s.

Served-only P95 for `two-price` was 42.35, 48.65 and 42.55 s in table order. For `primal-dual` it was 43.69, 43.83 and 46.80 s. The live comparison substitutes total delay for time to first token (TTFT), so live TTFT and per-token latency cannot be inferred. Router timing covers the policy call with recorded prompt lengths already available.

The DES preserved the top two welfare ranks. In the 24-slot stationary run, JSQ beat `slot-only` in DES and lost on hardware. Absolute welfare errors ranged from 0.0006 for `primal-dual` at 32 slots to 0.1360 for `slot-only` there. The burst simulation predicted 69 preemptions for `two-price` against 52 live. The trace benchmarks use hindsight over recorded outcomes and differ from the plug-in fluid benchmark below.

## Out-of-sample many-server scaling (`n = 1` to `64` replicas)

The simulator used 16 specialist slots, a half pool, 0.25 requests/s per replica, the geometry partition and seed 42. Each tier has its own replicas. The router uses pooled tier summaries and the simulator assigns each visit to one replica, favoring immediate admission and then lower queue and memory use. The [packing counterexample](../theory-proofs.md#replica-packing-cuts-and-counterexample) explains why pooled capacity can overstate feasible service.

The reference is the held-out plug-in T1 relaxation per arrival. Proposition 11 concerns a policy with logarithmic margins and drain cycles. Proposition 12 bounds assigned fluid value and virtual work under its stated assumptions. The measured policies use estimated footprints and the risk surcharge. The table reports realized welfare and delay.

| Replicas \(n\) | Total arrivals | T1 Fluid UB | `two-price` welfare (gap to UB) | `primal-dual` prior-free welfare (gap to UB) | `primal-dual` mean delay | `two-price` mean delay | `slot-only` welfare (KV preempts) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1,000 | `0.3389` | `+0.2723` (`0.0666`) | `+0.1747` (`0.1642`) | 6.26 s | 11.99 s | `-2.6348` (`2,650`) |
| 2 | 1,000 | `0.3389` | `+0.2808` (`0.0581`) | `+0.1851` (`0.1538`) | 7.14 s | 17.56 s | `-3.5098` (`3,029`) |
| 4 | 1,000 | `0.3389` | `+0.2778` (`0.0611`) | `+0.2053` (`0.1336`) | 8.78 s | 22.23 s | `-2.4295` (`3,015`) |
| 8 | 1,000 | `0.3389` | `+0.2870` (`0.0519`) | `+0.2320` (`0.1069`) | 10.72 s | 25.39 s | `-1.0211` (`2,909`) |
| 16 | 1,600 | `0.3389` | `+0.2812` (`0.0577`) | `+0.2393` (`0.0996`) | 13.44 s | 28.52 s | — |
| 32 | 3,200 | `0.3389` | `+0.3084` (`0.0305`) | `+0.2691` (`0.0698`) | 15.61 s | 28.82 s | — |
| 64 | 6,400 | `0.3389` | `+0.3140` (`0.0249`) | `+0.2843` (`0.0546`) | 18.01 s | 29.82 s | — |

The final welfare values were 92.7% and 83.9% of the reference for `two-price` and `primal-dual`. The former dipped at 4 and 16 replicas, while both policies' mean delays rose. The experiment changes both replica count and trace length and uses one seed per setting. It cannot establish an asymptotic rate. Dashes indicate that `slot-only` was omitted at those scales.

## Mechanism isolation across memory-bound, slot-bound and burst+drift regimes

We compare all 11 policies out of sample on `heldout-final` (`n = 1`, `N >= 1,000` arrivals per regime, 20-block Student-\(t\) 95% confidence intervals) across three contrasting physical regimes:

1. Stationary memory-bound regime (`specialist_slots = 16, pool_fraction = 0.5`, \(\tilde\mu_s / b_s = 76.5\) MiB/slot, \(\rho \in \{0.15, 0.25, 0.40\}\) req/s).
2. Balanced slot-bound negative control (`specialist_slots = 8, pool_fraction = 1.0`, \(\tilde\mu_s / b_s = 306.0\) MiB/slot, \(\rho \in \{0.25, 0.50\}\) req/s, where slots bind before KV memory so \(\kappa_s^* = 0\)).
3. Non-stationary 6.25x burst plus 40% specialist GPU slowdown (`specialist_slots = 16, pool_fraction = 0.5`, schedule `0.18:1400s -> 1.125:450s -> 0.18:1400s`, `N = 1,013` arrivals, `speed_scales = (1.0, 0.6)` simulating the worst-case 40% inter-run A100 speed drift measured in [allocator-physics.md](allocator-physics.md)).

| Policy | Memory-bound `rho=0.25` welfare (preempts) | Memory-bound `rho=0.40` welfare (preempts) | Slot-bound control `rho=0.25` welfare (preempts) | Slot-bound control `rho=0.50` welfare (preempts) | 6.25x burst + 40% GPU drift welfare (preempts, P95) |
|---|---:|---:|---:|---:|---:|
| `two-price` | `+0.2723 ± 0.0251` (`12`) | `+0.2627 ± 0.0276` (`0`) | `+0.2785 ± 0.0261` (`0`) | `+0.2617 ± 0.0280` (`0`) | `-0.1934 ± 0.2119` (`551`, `326.6s`)* |
| `primal-dual` (zero-prior) | `+0.1747 ± 0.0265` (`0`) | `+0.1709 ± 0.0281` (`0`) | `+0.1992 ± 0.0273` (`0`) | `+0.1863 ± 0.0279` (`0`) | `+0.1910 ± 0.0347` (`0`, `40.9s`) |
| `primal-dual-warm` | `+0.1714 ± 0.0296` (`0`) | `+0.1682 ± 0.0291` (`0`) | `+0.1988 ± 0.0275` (`0`) | `+0.1939 ± 0.0269` (`0`) | `+0.1914 ± 0.0345` (`0`, `40.9s`) |
| `slot-only` (\(\kappa=0\) LP) | `-2.6348 ± 0.7093` (`2,650`) | `-0.4116 ± 0.1693` (`1,660`) | `+0.2785 ± 0.0261` (`0`) | `+0.2617 ± 0.0280` (`0`) | `-2.8027 ± 1.1463` (`1,296`, `1463.8s`) |
| `slot-only-pd` (\(\kappa=0\) PD) | `-1.0357 ± 0.2517` (`1,814`) | `-1.1954 ± 0.2556` (`1,525`) | `+0.2557 ± 0.0257` (`2`) | `+0.2274 ± 0.0279` (`0`) | `+0.1994 ± 0.0325` (`111`, `75.2s`) |
| `static-randomized` | `-0.7643 ± 0.2187` (`2,619`) | `-0.5050 ± 0.1977` (`1,680`) | `-0.4496 ± 0.1556` (`0`) | `+0.0572 ± 0.0645` (`0`) | `-2.7829 ± 1.1091` (`1,304`, `1440.0s`) |
| `static-cascade` | `-6.0684 ± 1.6135` (`2,197`) | `-7.7114 ± 2.0653` (`2,229`) | `+0.1731 ± 0.0289` (`0`) | `-0.8466 ± 0.2646` (`0`) | `-12.9490 ± 4.0664` (`2,210`, `10276.2s`) |
| `always-specialist` | `-32.7038 ± 9.0996` (`4,196`) | `-36.2792 ± 10.0919` (`4,195`) | `-38.8467 ± 10.7541` (`2,010`) | `-43.6432 ± 12.0784` (`2,011`) | `-62.9278 ± 17.6933` (`4,264`, `23988.5s`) |
| `always-gate` | `+0.0334 ± 0.0239` (`0`) | `+0.0333 ± 0.0239` (`0`) | `+0.0334 ± 0.0239` (`0`) | `+0.0332 ± 0.0239` (`0`) | `+0.0401 ± 0.0255` (`0`, `7.2s`) |
| `jsq` | `+0.0495 ± 0.0317` (`23`) | `+0.0446 ± 0.0267` (`46`) | `+0.0357 ± 0.0240` (`0`) | `+0.0369 ± 0.0274` (`1`) | `+0.0374 ± 0.0294` (`53`, `44.7s`) |
| `least-kv` | `+0.0396 ± 0.0271` (`4`) | `+0.0330 ± 0.0250` (`1`) | `+0.0385 ± 0.0277` (`0`) | `+0.0326 ± 0.0246` (`0`) | `+0.0446 ± 0.0268` (`0`, `17.4s`) |

\* The table uses a fixed reference rate of 0.45 requests/s for `two-price`. At the schedule mean of 0.3108 requests/s, the same burst and slowdown yielded `-0.5482 ± 0.3732` with 707 preemptions.

The 0.15 memory-bound run also favored `two-price` in welfare (0.2763 versus 0.1967 for `primal-dual` and −4.6651 for `slot-only`).

At eight slots and a full pool, the two LP policies agreed to four decimals, with zero preemptions. At 16 slots and a half pool, removing memory pricing reduced welfare for both LP and virtual-work controllers at the two displayed stationary loads. The randomized baseline also omits the margins and deficit tracking, so its comparison bundles several changes. The fixed cascade uses the pooled idle-value choice. The always-specialist baseline uses cap 4,096.

In the simulated burst with slowdown, `slot-only-pd` had higher point welfare than either dual-price feedback variant, with 111 preemptions and 75.2 s P95 versus zero preemptions and 40.9 s P95. The lowest P95 was 7.2 s for `always-gate`. These are single-trace comparisons.

## Prompt partition ablation

Sweeping `--partitions blind geometry domain domain_length` on `heldout-final` (`specialist_slots = 16, pool_fraction = 0.5`, `N = 1,000` arrivals, `seed = 42`) compares the realized welfare of four prompt partitions:

| Partition | Classes | Stationary \(\rho\) | T1 Fluid UB | `two-price` welfare (95% CI) | `primal-dual` welfare (95% CI) | `two-price` KV preempts |
|---|---:|---:|---:|---:|---:|---:|
| `blind` | 1 | `0.25` | `0.3052` | `+0.2284 ± 0.0324` | `+0.1976 ± 0.0318` | `13` |
| `geometry` (zero-ML) | 6 | `0.25` | `0.3389` | `+0.2723 ± 0.0251` | `+0.1747 ± 0.0265` | `12` |
| `domain` (oracle) | 3 | `0.25` | `0.3400` | `+0.2757 ± 0.0337` | `+0.1844 ± 0.0232` | `2` |
| `domain_length` (oracle) | 6 | `0.25` | `0.3389` | `+0.2723 ± 0.0251` | `+0.1747 ± 0.0265` | `12` |
| `blind` | 1 | `0.40` | `0.2939` | `+0.2026 ± 0.0357` | `+0.2027 ± 0.0336` | `28` |
| `geometry` (zero-ML) | 6 | `0.40` | `0.3292` | `+0.2627 ± 0.0276` | `+0.1709 ± 0.0281` | `0` |
| `domain` (oracle) | 3 | `0.40` | `0.3302` | `+0.2609 ± 0.0314` | `+0.1771 ± 0.0287` | `1` |
| `domain_length` (oracle) | 6 | `0.40` | `0.3292` | `+0.2627 ± 0.0276` | `+0.1709 ± 0.0281` | `0` |

The geometry and domain-length rows agree to the displayed precision. Geometry improves `two-price` over blind at both loads and lowers `primal-dual` welfare at both. The domain benchmark slightly exceeds domain-length. Proposition 9 requires a common action set and exact aggregation. The empirical fits and class-specific feasibility filters can change the menus, so the table does not isolate a refinement effect. In these runs the calibration loop kept the last gate template per question, while classification used the first. The cap-8,192 prompts were three tokens shorter than the cap-zero prompts. This moved nine development questions across the domain-length medians.

## Reproduction commands

For the first four scaling rows include `slot-only`. For larger scales set `--replicas 16,32,64` and omit it. Use the stationary command with `--partition geometry --policies` followed by the eleven names in the burst command for the mechanism table. Set `--loads 0.15 0.25 0.40` for the half pool and `--specialist-slots 8 --pool-fraction 1.0 --loads 0.25 0.50` for the full pool. The current burst CLI uses the schedule mean. The historical 0.45 reference used a separate fixed-rate solve. For the second live configuration use `--specialist-slots 32 --pool-fraction 1.0 --loads 0.50`, omit the burst and omit JSQ.

```bash
# 1. Out-of-sample many-server scaling (n = 1..64, dev -> heldout)
python3 scripts/run-routing.py --mode sim \
    --train-panel-run ~/.local/state/routing/stage2/dev-final --train-split dev \
    --panel-run ~/.local/state/routing/stage2/heldout-final --split heldout \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --partition geometry --gate-slots 8 --specialist-slots 16 --pool-fraction 0.5 \
    --delay-cost 0.005 --fallback-value 0.20 --slo-seconds 30.0 \
    --z-margin 1.645 --v-scale 4.0 --seed 42 \
    --replicas 1,2,4,8 --loads 0.25 --requests 100 --min-requests 1000 \
    --policies primal-dual primal-dual-warm two-price static-randomized slot-only

# 2. Out-of-sample zero-ML partition ablation & 6.25x burst + 40% GPU drift
python3 scripts/run-routing.py --mode sim \
    --train-panel-run ~/.local/state/routing/stage2/dev-final --train-split dev \
    --panel-run ~/.local/state/routing/stage2/heldout-final --split heldout \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --partitions blind geometry domain domain_length \
    --gate-slots 8 --specialist-slots 16 --pool-fraction 0.5 \
    --delay-cost 0.005 --fallback-value 0.20 --slo-seconds 30.0 \
    --z-margin 1.645 --v-scale 4.0 --seed 42 \
    --loads 0.25 0.40 --requests 1000 --min-requests 1000

python3 scripts/run-routing.py --mode sim \
    --train-panel-run ~/.local/state/routing/stage2/dev-final --train-split dev \
    --panel-run ~/.local/state/routing/stage2/heldout-final --split heldout \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --partition geometry --gate-slots 8 --specialist-slots 16 --pool-fraction 0.5 \
    --delay-cost 0.005 --fallback-value 0.20 --slo-seconds 30.0 \
    --z-margin 1.645 --v-scale 4.0 --seed 42 \
    --loads --burst-schedule 0.18:1400,1.125:450,0.18:1400 --speed-scales 1.0 0.6 \
    --policies primal-dual primal-dual-warm two-price slot-only slot-only-pd static-randomized static-cascade always-specialist always-gate jsq least-kv

# 3. Live two-A100 Zenith hardware validation (low priority)
scripts/zenith-job.sh --gpus 2 start -- scripts/run-routing.py --mode live \
    --train-panel-run /personal_fast_storage/routing/dev-final --train-split dev \
    --panel-run /personal_fast_storage/routing/heldout-final --split heldout \
    --physics /personal_fast_storage/routing-stage1/runs/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity /personal_fast_storage/routing-stage1/runs/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --partition geometry --gate-slots 8 --specialist-slots 24 --pool-fraction 0.75 \
    --delay-cost 0.005 --fallback-value 0.20 --z-margin 1.645 --v-scale 4.0 --seed 42 \
    --loads 0.375 --burst-schedule 0.27:160,1.6875:50,0.27:160 --requests 160 \
    --policies primal-dual two-price slot-only static-cascade jsq
```
