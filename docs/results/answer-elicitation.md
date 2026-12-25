# Answer elicitation, tokenizer boundaries and parseability audit

Measured accuracy curves across reasoning budgets depend critically on how the final answer is elicited after a reasoning cap closes. Two controlled hardware diagnostics on Zenith A100-80GB separated genuine reasoning gains from formatting and tokenizer artifacts before freezing the three-domain development benchmark (`dev-final`).

## Calibration readout diagnostic on unconstrained math answers

In the earlier unconstrained-answer pilot (`xcqUJO5NpP`) on eight competition math questions, Qwen3-8B hit the 512-token final window without emitting a parseable numeric result on seven of eight questions at every reasoning cap (0, 512, 2,048 and 4,096 tokens), yielding flat accuracy of 1/8 across all depths. A separate diagnostic job (`Hq5UfepDrs`, report SHA-256 `d64a8797cd656b766d015cb4b042543aacb2ca4b13502bc8b5867c893c9154f8`) kept each saved prompt and reasoning prefix through the closing delimiter fixed and replaced only the final answer phase with one cold grammar-constrained numeric completion (256-token limit, zero new reasoning tokens, no access to references, 53,500 total cold-prefill tokens across 32 pairs).

| Specialist cap | Original parseable / 8 | Readout parseable / 8 | Original correct / 8 | Readout correct / 8 | Wrong→right / right→wrong | Readout final-cap hits / 8 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 8 | 1 | 0 | 0 / 1 | 0 |
| 512 | 1 | 8 | 1 | 1 | 0 / 0 | 4 |
| 2,048 | 1 | 8 | 1 | 4 | 3 / 0 | 2 |
| 4,096 | 1 | 8 | 1 | 5 | 4 / 0 | 0 |

Parseability rose from 4/32 to 32/32, and observed accuracy changed from flat 1/8 to 0, 1, 4 and 5 out of 8 across caps. Because unconstrained final text conflated mathematical reasoning with verbose formatting, the redesigned three-domain panel enforces a fixed closing tag (`<answer>...</answer>` for math and multiple choice, and one fenced `python` block for code) via a per-request logits processor after vLLM 0.22.0's native `thinking_token_budget` closes reasoning.

## Qwen3 BPE merge defect and fix on the three-domain development panel

The first collection on the 420-question three-domain development panel (150 MATH/AIME, 150 MMLU-Pro, 120 LiveCodeBench AtCoder across six caps 0, 512, 1,024, 2,048, 4,096 and 8,192 for both tiers; 5,040 visits total) established a large specialist reasoning gain of +43.3 percentage points (95% paired CI [38.1, 48.5]) from cap 0 to cap 4,096, yet failed the 5% parse-failure gate at 16.6% overall (gate 20.5%, specialist 12.7%, math 3.4%, multiple choice 34.8%, code 10.3%).

An audit of token IDs traced the 34.8% multiple-choice failure rate to a Byte-Pair Encoding (BPE) boundary clash. The Qwen3 tokenizer merges `>` with every option letter `A`–`J` (`>A`, `>B`, ..., `>J`) and with `-`, `\`, and `$`. Forcing the literal prefix `<answer>` ended the forced sequence on a lone `>`, preventing the model from emitting its normal merged `>A` token and causing fallback to unmerged letters (`Y`, `Q`, `W`), `?</`, or two-letter outputs. Forcing `<answer` without the trailing `>` lets the model emit the merged token natively while the strict parser requires the leading `>`. Re-collecting the 24 math and multiple-choice cells (`iBFU8Btnf4`, `xXsw3RsdET`) and merging them with the 12 unaffected code cells produced the clean `dev-final` dataset.

## Parse-failure audit of `dev-final` (5,040 visits)

Across all 5,040 visits in `dev-final`, pooled parse failure dropped from 16.6% to 5.20% (262 of 5,040 visits), with zero remaining tokenizer defects.

| Domain | Visits | Parse failures | Failure rate | Primary failure mode |
|---|---:|---:|---:|---|
| Multiple choice (MMLU-Pro) | 1,800 | 24 | 1.33% | Gate echoing template literal `>X</answer>` (17 at cap 1,024); specialist 0.0% across all six caps |
| Math (MATH L4–5 + AIME) | 1,800 | 89 | 4.94% | Gate echoing `>N</answer>` or multi-step expressions at caps 0–1,024; specialist 0.0%–2.7% at caps ≥ 1,024 |
| Code (LiveCodeBench) | 1,440 | 149 | 10.35% | 100% `unclosed` at full 1,024-token answer window; 143/149 (96.0%) spilled truncated reasoning into `#` comments |

Code parse failure peaks specifically at tight positive reasoning caps and drops sharply at cap 0 and long caps:

| Reasoning cap | 0 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Gate code parse failure (n = 120) | 3.3% (4) | 19.2% (23) | 18.3% (22) | 12.5% (15) | 8.3% (10) | 6.7% (8) |
| Specialist code parse failure (n = 120) | 1.7% (2) | 14.2% (17) | 12.5% (15) | 13.3% (16) | 7.5% (9) | 6.7% (8) |

Two conclusions guide the benchmark and fluid controller design. First, the 10.35% code failure rate is genuine model truncation spillover rather than parser strictness: 140 of 149 unclosed code answers wrote valid Python preamble and then continued unfinished reasoning as `#` comments until exhausting the 1,024-token answer window, and only 6 of 149 occurred at cap 0. Second, under the fast-gate configuration (`gate_max_cap = 0`, where the 1.7B gate operates as a fast non-reasoning triage tier and the 8B specialist spans caps 0 to 8,192), the tight-cap gate spillover cells (512–2,048) leave the active menu and pooled active-menu parse failure on `dev-final` drops to 3.40% (100 of 2,940 visits), passing the 5% gate.

## Out-of-sample held-out panel verification (5,040 visits)

After freezing the elicitation protocol, zero-ML prompt partitions, and phase-map software on `dev-final`, two low-priority Zenith A100-80GB jobs collected all 36 cells on the disjoint 420-question `heldout` split (`t-20261225171642-tbrps` for the 18 Qwen3-1.7B gate cells in 59.8 min; `t-20261225163518-hbctr` for the 18 Qwen3-8B specialist cells in 68.6 min), and host CPUs graded all 5,040 visits offline in the verified CPython 3.13 WASI sandbox (`heldout-final`, zero GPU card-hours spent on grading).

Under the registered fast-gate operating menu (`gate_max_cap = 0` plus all six specialist caps, 2,940 visits), `heldout-final` passed both quality gates out of sample:

- Fast-gate active-menu parse failure measured 4.83% (142 of 2,940 visits, below the 5.0% limit), decomposing into 0.19% on multiple choice (2 of 1,050 visits, with 0.0% across all six specialist caps), 4.19% on math, and 11.43% on code.
- Paired specialist accuracy gain from cap 0 to cap 4,096 measured +40.24 percentage points (95% paired CI [+35.10, +45.38]), closely matching `dev-final` (+41.90 pp across all three domains; +62.00 pp [+53.99, +70.01] on math, +37.33 pp [+28.73, +45.94] on multiple choice, and +16.67 pp [+8.20, +25.14] on code).

Across all 5,040 unrestricted visits (including unused thinking-gate cells at caps 512–8,192), `heldout-final` reproduced the exact tight-cap code comment spillover pattern observed on `dev-final`:

| Reasoning cap | 0 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|---:|---:|
| Gate code parse failure (n = 120) | 6.7% (8) | 31.7% (38) | 30.0% (36) | 20.8% (25) | 13.3% (16) | 10.8% (13) |
| Specialist code parse failure (n = 120) | 3.3% (4) | 25.8% (31) | 18.3% (22) | 11.7% (14) | 8.3% (10) | 5.8% (7) |
| Specialist accuracy, math (n = 150) | 16.7% | 30.7% | 52.7% | 70.0% | 78.7% | 88.7% |
| Specialist accuracy, MC (n = 150) | 43.3% | 53.3% | 64.7% | 74.7% | 80.7% | 79.3% |
| Specialist accuracy, code (n = 120) | 56.7% | 58.3% | 65.8% | 69.2% | 73.3% | 79.2% |
| Specialist pooled accuracy (n = 420) | 37.6% | 46.7% | 60.7% | 71.4% | 77.9% | 82.6% |
| Specialist mean output \(E[Z]\) (tokens) | 71.1 | 627.4 | 1,085.1 | 1,854.0 | 2,948.2 | 4,116.0 |

On the frontline Qwen3-1.7B gate at cap 0, pooled `heldout` accuracy is 23.6% (math 6.0%, multiple choice 28.7%, code 39.2%) at mean output length \(E[Z] = 80.8\) tokens, whereas enabling unbudgeted thinking on the gate inflates gate output to 4,333.7 tokens at cap 8,192 and drives unrestricted pooled parse failure to 7.10%. Keeping `gate_max_cap = 0` preserves sub-second frontline screening and <5% active parse failure on both splits.
