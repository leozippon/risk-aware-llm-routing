# Two-tier language model serving

This is the maintained repository for the two-tier routing experiments. The earlier paper-review implementation remains available at [review-version-2026-02-09](https://github.com/leozippon/risk-aware-llm-routing/tree/review-version-2026-02-09).

Stage 0 compares answering at a fast gate, referring uncertain gate answers to a cold specialist, and sending questions straight to the specialist. The specialist has three reasoning budgets. The operational question is whether charging for the *area* under a growing KV cache changes which visits are worth making as queues build.

The [A100 panel and queue replay](docs/results/zenith-stage0.md) cover 1,152 measured cold responses. At 1.25 times full-depth specialist capacity the policy cut simulated P99 from 240 s to 53 s relative to static cascading. It did not beat the mean-rate policy on tail delay, and the matched-state comparison found no depth switch attributable to generated KV growth.

In a separate [two-A100 online check](docs/results/a100-live.md), the policies received identical 12-request arrival traces. Space-time and static cascade each returned eight correct answers; their mean live delays were 6.53 s and 9.11 s. The space-time replay's mean absolute paired timing error was 1.91 s.

## Stage 1: shared memory under concurrent service

The [registered comparison](docs/study-protocol-stage1.md) uses competition math and stdin/stdout programming, four reasoning budgets and up to eight active sequences per tier. Unlike Stage 0, the simulator changes decode rates as the batch changes. Removing the quadratic charge changes the routing decision only; it does not remove physical memory contention.

The [held-out phase diagram](docs/results/stage1-phase.svg) distinguishes queue pressure from memory exhaustion. Under the highest offered rate, the full rule reduced P99 relative to the mean-rate rule but delivered fewer correct answers within 10 seconds. Removing the quadratic memory charge alone did not produce a distinguishable net gain. See the [six-rate results and paired intervals](docs/results/stage1-replay.md).

All Stage 1 jobs use a committed snapshot of `origin/main` on Zenith. First run `bash scripts/zenith-job.sh start -- scripts/stage1-physics.sh --staged-pairs --max-prompt-tokens 4096` to measure KV pages and decode rates. `python scripts/stage1-panel.py sources` prints the pinned source files and selection rule without opening questions. Prepare the private panel and WASI judge before the first `scripts/stage1-phase.sh` job. Run `pilot`, inspect the calibration checks, then run `dev` with the pilot checkpoint. `dev` freezes rates and control parameters. Only then run `test` against that freeze. The separate `scripts/stage1-live.sh` entry requests two A100s and reuses one held-out arrival trace across six policies at the selected load. The [project log](docs/logbook/PROJECT_LOG_2026-12-09.md) distinguishes implemented paths from completed measurements.

## Reproduce Stage 0

For CPU tests use Python 3.11 or later: `python -m pip install -e '.[data,test]'`, then `python -m pytest -q`. The tests use small fixtures; their scores are not experimental evidence.

On Zenith, place the pinned gate and specialist snapshots and official GSM8K parquet files on the private volume specified by `scripts/zenith-job.sh --help`. `bash scripts/zenith-job.sh --dry-run start` checks local inputs without contacting the cluster. `bash scripts/zenith-job.sh start` requests one low-priority A100 and waits for that job. It runs one model at a time, tests the decoding boundaries, collects isolated cold responses, and writes private artifacts. `responses.jsonl` contains paired outcomes; `calibration-report.json` contains calibration curves. To repeat only the policy comparison on the compute host, run `python scripts/evaluate.py "$PRIVATE_RUN/responses.jsonl" --out-dir "$PRIVATE_RUN/replay"`.

For a same-hardware-type online comparison on a low-priority two-A100 allocation, use `ROUTING_ZENITH_JOB_TIMEOUT=600 bash scripts/zenith-job.sh start -- scripts/live-zenith.sh "$PRIOR_REMOTE_ARTIFACTS"`. It compares three policies on the same 12 arrivals, using the prior calibration manifest to set the rate.

Stage 0 hardware validation ends with the Zenith two-A100 run. The planned L20 replication was cancelled before either local server started. No cross-hardware timing result is claimed.

See the [architecture](docs/summary.md), the [study protocol](docs/study-protocol.md) for the workload, splits, objective and comparators, and [structural calculations](docs/structure.md) for the conclusions that do not require measurements. The [project log](docs/logbook/PROJECT_LOG_2026-12-09.md) distinguishes completed checks from planned experiments. Weights, per-question answers and run logs are not part of this repository.
