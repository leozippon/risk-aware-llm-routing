# Calibration-only numeric answer check

On the same eight calibration math questions, the original specialist returned one parseable answer at each of four depths. The [supplementary check](../study-protocol-stage1.md#calibration-only-answer-format-check-added-after-the-pilot) took each original prompt and its saved reasoning tokens through closure, then made one additional cold call to the same specialist. Only the answer-generation step changed: a fixed cue and a numerical output grammar, zero new reasoning tokens, and at most 256 final tokens. The generator received no reference answer. All 32 original depth/question pairs were included.

| Specialist reasoning cap | Original parseable / 8 | Readout parseable / 8 | Original correct / 8 | Readout correct / 8 | Wrong→right / right→wrong | Readout final-cap hits / 8 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 8 | 1 | 0 | 0 / 1 | 0 |
| 512 | 1 | 8 | 1 | 1 | 0 / 0 | 4 |
| 2,048 | 1 | 8 | 1 | 4 | 3 / 0 | 2 |
| 4,096 | 1 | 8 | 1 | 5 | 4 / 0 | 0 |

Holding each saved prefix fixed, parseability rose from 4/32 to 32/32. Correctness did not improve uniformly: one previously correct zero-depth answer changed to wrong. At the high cap four answers changed to correct and none changed to wrong. The point estimates with numerical readout rise across depths; the gains per additional cap token are equal over the first two steps and smaller on the last step. In the original unconstrained answer phase the counts were flat. **The measured benefit of reasoning on these questions depends on how the answer is elicited.** A longer answer window alone did not establish this distinction.

This is a diagnostic on eight questions prompted by an observed calibration failure. It changes the answer intervention, not just the parser: a changed response does not prove that an unreturned answer was already correct. The extra calls required 53,500 cold-prefill tokens in total. Neither those calls nor their scores enter the primary control fit, replay, live results, or goodput. The diagnostic does not establish a population concave accuracy curve. Aggregate report SHA-256: `d64a8797cd656b766d015cb4b042543aacb2ca4b13502bc8b5867c893c9154f8`.
