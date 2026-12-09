# Calibration pilot: longer service is not a concave accuracy staircase

The first eight calibration questions in each domain produced 80 cold responses in one low-priority Zenith job. The gate ran without reasoning; the specialist saw each question at all four depths. The gate and specialist passed the synthetic boundary checks. Scoring used only final outputs, numerical references and the isolated programming judge. The scored artifact hashes to `db06d7eb629bce156efc592253ce465fc26202a590a0a72418109b92b6303014`.

| Visit | Math correct / 8 | Code correct / 8 | Mean total tokens | Reasoning cap hits / 16 | Final cap hits / 16 |
|---|---:|---:|---:|---:|---:|
| Gate | 1 | 3 | 476.8 | n/a | 9 |
| Specialist none | 1 | 3 | 409.2 | n/a | 8 |
| Specialist low | 1 | 3 | 1,056.3 | 16 | 10 |
| Specialist medium | 1 | 2 | 2,491.7 | 14 | 11 |
| Specialist high | 1 | 5 | 4,008.8 | 11 | 8 |

The adjacent specialist changes (wrong→right / right→wrong) were 1/1, 1/2, and 3/0 questions. High beat medium on three programming questions, but this does not establish a positive decreasing marginal accuracy slope across all four budgets. The gate marked 10 of the 16 arrivals unresolved. At high depth, total output length ranged from 658 to 5,121 tokens, with median 4,609 and P95 4,921. There was dispersion, but the reasoning median equaled its hard cap of 4,096. The capped pilot does not identify a heavy-tailed natural demand law.

On math, exactly one response was parseable and correct per arm; the other seven in each arm exhausted the 512-token answer window without a parseable numeric final. This is a delivery failure in the stated objective, not proof of inability. With no assumption on those missing finals, correct delivery was 1/8 and potential mathematical correctness is not identified between 1/8 and 8/8. Code had at least two correct programs per arm. A wider answer window alone did not isolate math quality from answer formatting.

We retained the original panel, scoring and control comparison for the full calibration run. We did not smooth the measured curves or tune on the held-out split. A [separate calibration-only format check](../study-protocol-stage1.md#calibration-only-answer-format-check-added-after-the-pilot) was registered after this observation; it cannot replace a primary response or its timing.
