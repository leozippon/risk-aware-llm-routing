# Deadline-aware LLM routing and reasoning budgets

This Compute project studies how an inference service should allocate scarce decode time, sequence slots and growing KV memory. The immediate objective is to maximize the share of **all arrivals answered correctly by their deadlines**. The earlier [fluid model](docs/problem-formulation.md) addresses long-run welfare, a different decision.

## Findings

On [96 live requests](docs/results/deadline-routing.md#live-results), immediate answers and all four adaptive policies each delivered 35 correct answers by deadline. The adaptive policies eliminated 11 late responses, but all 11 came back with unclosed code fences. Immediate service delivered 84 valid answers on time, compared with 80 for each adaptive policy, and used 59% fewer output tokens. The individual choices fit together in all six waves, so the live run leaves the value of coordination under contention open.

- [Deadline admission and burst planning](docs/results/deadline-routing.md) give an exact per-replica feasibility test under synchronous decoding. It checks the time each stream shares with its neighbors and the pages in use just before each release. For simultaneous arrivals, reserve-first protects short answers before allocating extra reasoning. A joint integer program benchmarks the value of coordinating the whole burst.
- [Answer upgrades](docs/results/answer-upgrades.md) characterize when a specialist should replace an available gate answer if routing data and serving telemetry provide separate marginal distributions. An offline scan gives a sharp worst-case gain and a deployment lookup rule. The direct specialist had higher worst-case accuracy in all three historical throughput scenarios.
- [The audit](docs/revision-map.md) identifies the limits of the previous claims. An aggregate capacity relaxation can overstate feasible reward by an amount proportional to fleet size. Virtual workload bounds do not guarantee physical deadlines. The [historical live results](docs/results/policy-benchmark.md) include ranking reversals between simulation and hardware.

Across ten 416-request replay reshuffles at the historical speed, reserve-first eliminated deadline misses but averaged 2.7 fewer timely correct answers than immediate specialist service. Joint planning averaged 36.5 fewer misses and 0.2 more timely correct answers. Both policies delivered fewer valid answers on time. When decode steps took 40% longer than forecast, immediate answers delivered the most timely correct answers on average.

## Run the checks

Use Python 3.11 or later.

```bash
python3 -m pip install -e '.[data,test]'
python3 -m pytest -q
```

The tests include exhaustive token execution, small integer programs and finite optimal transport comparisons. See the [architecture and evidence guide](docs/summary.md) for the replay, live serving and validation workflows. Panel labels, model weights, the WASI judge and raw traces are stored outside Git.

The [review snapshot](https://github.com/leozippon/risk-aware-llm-routing/tree/review-version-2026-02-09) preserves the original MSOM-2026-0277 submission. The corresponding [validation protocol](docs/validation-protocol.md) distinguishes prior plans, reported results and open checks.
