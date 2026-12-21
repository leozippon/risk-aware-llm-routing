# Stage 2: quality, length and parse rate by reasoning cap

Stage 2 measures, for both tiers at each reasoning cap, how often the answer is correct, how many tokens a visit decodes and how often the answer can be parsed. These are the inputs that the [problem formulation](problem-formulation.md) needs: the quality curve \(\Delta(\ell)\) for the T3 elasticity band, the moments \(E[Z]\), \(E[Z^2]\) and \(E[Z^3]\) of \(Z = A + \min(L, \ell)\) for the T3 band and the T5 margin, and the gate's unresolved share \(\pi\). The formulation's Workload paragraph sets the rule that a new panel must pass before it is used. Stage 1 data are development only.

## Panel

The panel has three domains with deterministic grading. Questions come from pinned Hugging Face revisions, and every source file is checked against its byte count and SHA-256 before any row is read.

| Domain | Source | Eligible questions | Per split |
|---|---|---:|---:|
| Math | MATH test set, levels 4 and 5, whose last boxed solution value is an exact rational, plus AIME 2024 and 2025 (integer answers) | 1,970 | 150 |
| Multiple choice | MMLU-Pro test set, physics, chemistry and engineering, 4 to 10 distinct options | 3,399 | 150 |
| Code | LiveCodeBench release v6 (`test.jsonl` to `test6.jsonl`), AtCoder stdin problems of easy and medium difficulty, under the Stage 1 eligibility and hidden-case rules | 249 | 120 |

Code is limited by supply. It is 120 per split because 249 eligible problems cannot fill two splits of 150. Each code problem has 8 to 16 hidden cases. Questions are deduplicated by normalized text and capped at 3,700 UTF-8 bytes.

Within each domain the eligible questions are ordered by a round robin over strata (MATH subject and level, AIME year, MMLU-Pro category and source family, code difficulty), with strata and the questions inside them ordered by salted SHA-256. The held-out split takes the first questions in that order that Stage 1 never used. A question counts as used by Stage 1 if its ID or normalized text matches any row of the two Stage 1 scored files. Dev takes the next questions in the same order, so Stage 1 questions can appear only in dev (57 do). Both splits have 420 questions and no ID or normalized text in common.

The panel builder writes `manifest.json`, `dev/` and `heldout/`, each split holding `questions.jsonl` and `labels.json`. The manifest records the source pins and licenses, the selection rules and salt, the exclusion counts, the SHA-256 of both Stage 1 files and the byte count and SHA-256 of every panel file. Collection reads only `dev/` unless it is started with `--heldout`, and every read is checked against the manifest. Directories are mode 0700 and files 0600. The panel lives at `~/.local/state/routing/stage2/panel` on the Compute machine and at `/personal_fast_storage/routing-stage1/stage2-panel` for jobs. It never enters the repository.

## Answer format and caps

Each domain has a fixed system message that asks for one final answer in a fixed form: `<answer>` and `</answer>` around one exact number for math or one option letter for multiple choice, and one fenced `python` block that reads stdin and writes stdout for code. The parser is strict. Text must end at the first closing marker apart from whitespace, and a math or multiple-choice answer must begin with the `>` that ends the opening tag. Math accepts one rational, optionally inside one `\boxed{}`, multiple choice accepts one letter, and code accepts any nonempty program. Anything else is a parse failure and is graded wrong.

Cap 0 uses the chat template's closed non-thinking block. A positive cap uses vLLM 0.22.0's native `thinking_token_budget`, which ends reasoning at the cap. A per-request logits processor then forces the answer opening after the reasoning end, blocks the end-of-message token until a closing marker appears, and forces it right after the first close. The forced opening is the code fence, or `<answer` without its final `>`. The Qwen3 tokenizer merges `>` with the character after it (`>A` for every option letter, `>-`, `>\`, `>$`), so the model writes the `>` itself as part of the answer's first token. The answer window, counted from the reasoning end and including the forced opening and the final token, is 64 tokens for math and multiple choice and 1,024 for code. If it fills, the visit ends without a close and counts as a parse failure. A truncated visit gets exactly one forced answer, and nothing is retried. Decoding is greedy with seed 0, as in Stage 1, with prefix caching off.

Each request records the tier, cap, domain, prompt, reasoning, answer and total decoded tokens, whether reasoning reached the cap, whether the answer window filled, the parse status and the grade. The gate also records the mean probability of the lowest tenth of its written answer tokens and the unresolved signal (no parsed answer, or that mean below 0.5), as in Stage 1. Before collection each server must pass synthetic probes: a forced probe at caps 0 and 2 that checks the native cap, the forced opening and the window token by token, and natural cap 0 probes for math and code that must close a parseable answer.

## Collection

A cell is one tier, cap and domain, for 36 cells over caps 0, 512, 1,024, 2,048, 4,096 and 8,192. One job serves each tier in turn on one A100-80GB with up to 64 concurrent requests, longest caps first, and writes each cell's file atomically as soon as its last request returns. Math and multiple choice are graded by exact comparison. Code is graded in the Stage 1 WASI judge (CPython 3.13 on Wasmtime, 5 s per case and a fixed instruction budget), and a judge failure stops the job rather than counting as a wrong answer. Each answer runs in its own judge process, which first spends about 8 CPU-seconds compiling the runtime, and its watchdog and 5 s case limit are wall-clock time, so grading runs at most one judge per CPU of the job's cgroup quota, not one per CPU the container lists. The gate's code is graded on half of them while the specialist decodes. `--resume` copies the complete cells of an earlier run whose plan for that cell is the same, so a preempted job loses only the cells in flight. A cell's plan is the panel inputs, every shared setting, the tier's model and the domain's prompt, answer format and window. A cell collected under a different plan is listed and never copied. Raw cells are saved before grading, so a job stopped by a judge failure is resumed the same way and repeats only the grading, or is graded offline with `--grade-only`. `--resume` can be repeated to merge runs, and a cell held by two of them is refused. `--tier` and `--domain` limit a job to some tiers or domains, to split the work across jobs or to collect again only the domains whose format changed. When every cell is graded the job writes `analysis.json`.

## Gate rule and analysis

The panel passes if, on the dev split, fewer than 5% of all visits of both tiers fail to parse and the specialist's paired accuracy gain from cap 0 to cap 4,096 has a 95% normal interval whose lower end is above zero. The interval uses the paired difference per question. Parse failure rates are also reported by cap and by domain, and the gain by domain, but the decision uses the pooled values. A panel that fails is reported and replaced, and that outcome is not a pass.

For each tier, over all domains and for each domain, the analysis reports accuracy with intervals at every cap, the paired gain from cap 0 at every cap, and a fit of \(\Delta(\ell) = a + b \log_2(1 + \ell/512)\) by least squares on the 0/1 outcomes with standard errors clustered by question and intervals at each cap. For each tier, cap and domain it reports \(E[Z]\), \(E[Z^2]\) and \(E[Z^3]\) of the decoded tokens, the mean prompt and answer lengths, the share of visits cut at the cap and the parse failure rate. For the gate it also reports the unresolved share. Added after the dev collection, the analysis also pairs the two tiers' visits by question and reports, for each domain and each pair of gate and specialist caps, what a cascade needs: the share \(P(I)\) of questions whose gate answer is unresolved, the cascade accuracy \(E[(1-I)Q_g+IQ_s]\), the referral gain \(E[I(Q_s-Q_g)]\), and the length moments of the specialist visit given \(I=1\) and of the gate visit given each value of \(I\). It stops with an error unless every question has a visit on both tiers at every cap. Held-out collection happens only after the dev results are frozen and is run with `--heldout`.

## Running it

Build the panel once on the Compute machine. The build needs `pyarrow`, and the fetch step accepts a mirror because every file is checked against its pin.

```bash
python3 scripts/stage2-panel.py fetch --endpoint https://hf-mirror.com
python3 scripts/stage2-panel.py build \
  --stage1 ~/.local/state/routing/zenith/stage1-20261209T181505Z-t5qzfT7jco/artifacts/dev.scored.jsonl \
  --stage1 ~/.local/state/routing/zenith/stage1-20261209T200512Z-HG8A1mLOnc/artifacts/test.scored.jsonl
```

Stage only the manifest and the dev split. The held-out split stays on the Compute machine until the dev results are frozen.

```bash
printf 'install -d -m 700 /personal_fast_storage/routing-stage1/stage2-panel\n' | compute zenith dev bash -s
compute zenith dev copy -rpt --chmod=D700,F600 -- ~/.local/state/routing/stage2/panel/manifest.json \
  ~/.local/state/routing/stage2/panel/dev dev:/personal_fast_storage/routing-stage1/stage2-panel/
```

Launch from a checkout whose HEAD matches `origin/main`. The judge defaults to `/personal_fast_storage/routing-stage1/judge-verified-v1`.

```bash
scripts/zenith-job.sh start -- scripts/stage2-collect.sh \
  --panel /personal_fast_storage/routing-stage1/stage2-panel \
  --gate-weights /personal_fast_storage/routing-stage0-20261209/models/gate \
  --specialist-weights /personal_fast_storage/routing-stage0-20261209/models/specialist
```

After a preemption, start a new job with the same arguments plus `--resume /personal_fast_storage/routing-stage1/runs/RUN_ID/artifacts`, then use `scripts/zenith-job.sh fetch RUN_ID` to copy the artifacts.

When the fetched runs hold every raw cell between them, they can be graded and analyzed on the Compute machine without a GPU. `--grade-only` takes no weights. It rebuilds the plan from the panel and the model manifest that the first run recorded, takes from each run only the cells collected under that plan, and stops before grading if any cell is missing. The output directory must exist with mode 0700. Grading starts one judge per usable CPU, so on a shared host limit it with `taskset`.

```bash
ROUTING_RUN_DIR=~/.local/state/routing/stage2/OUTPUT PYTHONPATH=src taskset -c 0-31 python3 -m triage.stage2.collect \
  --panel ~/.local/state/routing/stage2/panel --judge-dir ~/.local/state/routing/stage1/judge --grade-only \
  --resume ~/.local/state/routing/zenith/RUN_ID/artifacts --resume ~/.local/state/routing/zenith/OTHER_RUN_ID/artifacts
```

The first dev collection forced `<answer>` with its final `>`, so its math and multiple-choice cells are collected again. Its 12 code cells keep their plan and stay valid. One job per tier collects the 12 math and multiple-choice cells.

```bash
scripts/zenith-job.sh start -- scripts/stage2-collect.sh \
  --panel /personal_fast_storage/routing-stage1/stage2-panel \
  --gate-weights /personal_fast_storage/routing-stage0-20261209/models/gate \
  --specialist-weights /personal_fast_storage/routing-stage0-20261209/models/specialist \
  --tier specialist --domain math --domain mc
scripts/zenith-job.sh start -- scripts/stage2-collect.sh \
  --panel /personal_fast_storage/routing-stage1/stage2-panel \
  --gate-weights /personal_fast_storage/routing-stage0-20261209/models/gate \
  --specialist-weights /personal_fast_storage/routing-stage0-20261209/models/specialist \
  --tier gate --domain math --domain mc
```

After both jobs are fetched, the merge takes the graded code cells from the first collection's offline grade and the new cells from the two runs, and lists the old math and multiple-choice cells as left out.

```bash
ROUTING_RUN_DIR=~/.local/state/routing/stage2/OUTPUT PYTHONPATH=src taskset -c 0-31 python3 -m triage.stage2.collect \
  --panel ~/.local/state/routing/stage2/panel --judge-dir ~/.local/state/routing/stage1/judge --grade-only \
  --resume ~/.local/state/routing/stage2/dev-graded --resume ~/.local/state/routing/zenith/SPECIALIST_RUN_ID/artifacts \
  --resume ~/.local/state/routing/zenith/GATE_RUN_ID/artifacts
```

## Runtime

A dev run has 2,520 visits per tier. If every visit used its full cap and answer window, a tier would decode about 7.2 million tokens, and about 5.5 million is expected because many visits stop early. At 64 concurrent requests the specialist is estimated at about 1,200 tokens per second and the gate at about 1,700, which comes to about 1.3 to 1.7 hours for the specialist and 0.9 to 1.2 hours for the gate. Server starts and probes add about 15 minutes, and grading the specialist's code after collection adds about 15 minutes on the job's 12 to 14 CPUs. The estimate is therefore 2.5 to 3.5 hours, within the 6-hour job limit. These decode rates are scaled from memory traffic, not measured, since Stage 1 measured eager decode only up to eight streams (about 51 and 55 tokens per second per stream). At those eight-stream rates one tier would need 4 to 5 hours, so if the first job runs short, `--resume` continues it and `--tier` splits the tiers into separate jobs.

## Limits

AIME 2024 and 2025, MATH and MMLU-Pro were public before the Qwen3 release and may appear in its training data. This affects the level of accuracy, not the validity of the paired gain by cap. LiveCodeBench supplies only 249 eligible easy and medium AtCoder problems, so code intervals are wider than those of the other domains. A forced answer after a cap measures the answer the model gives at that point, not what it would have reached with more reasoning.
