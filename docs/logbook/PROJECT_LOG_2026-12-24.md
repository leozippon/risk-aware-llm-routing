# 2026-12-24

## Full-stack revision audit

Completed a four-track audit of MSOM-2026-0277 covering reviewer requirements (`docs/revision.md`), mathematical proofs (`docs/structure.md` and `docs/problem-formulation.md`), codebase architecture (`src/triage/`, `scripts/`, `tests/`), literature accuracy, and Zenith infrastructure/data health.

The audit identified why earlier Stage 0 and Stage 1 empirical iterations produced null quadratic-memory effects (Stage 0 ran single-stream per tier at 1.67% KV; Stage 1's `0.01 D^2` penalty over-taxed specialist reasoning at idle, causing zero referrals and <=42% specialist KV, while an audit uncovered a 10x wait-forecast overestimate and a 300x eviction-recompute error in the old simulator). Meanwhile, the Stage 1 allocator probe, live 3-load checks, and 16-cell single-A100 capacity test yielded strong hardware foundations: 16/16 cells supported `n* = min(B, M/f)`, concurrency stayed invariant within 0.8% across GPUs despite 10%–16% speed differences, mean-length planning would have failed 4/5 memory-bound 8/16-slot cells by 14%–23%, vLLM left 2%–11% unused KV headroom (`u` averaging 0.941), and live evictions rebuilt via prefill at ~60 µs/tok.

## Mathematical proof fixes and Proposition 12

Renamed `docs/structure.md` to `docs/theory-proofs.md` and upgraded both `docs/problem-formulation.md` and `docs/theory-proofs.md` to fix seven mathematical and modeling issues found during the line-by-line proof audit:

1. Added `decline` explicitly to the augmented menu \(\mathcal A_{i,0}\) with index zero and restricted online tie-splitting strictly to the basic primal support \(\mathcal S_i(x^z)\), fixing a bug where \(\theta_i = 0\) at \(\rho > \hat\rho\) prevented declining served classes and overloaded the cluster.
2. Clamped reduced capacities at zero (`max(0, ...)`) with \(\beta_n \leftarrow \min(1, \beta_n)\) for small \(n\) in Propositions 6 and 11, and specified external request arrival timestamps for oldest-first preemptive priority across referred cascade visits.
3. Added the full replica-wise sample-path proof of Theorem 1 under batch-dependent nonincreasing \(r_j(N)\), nondecreasing \(g_j(N) = N r_j(N)\), and serial prefill stalls (without requiring concavity of \(g_j\)).
4. Generalized \((S, F, F_2)\) to joint `(p, Z)` expectations retaining prompt-output covariance \(E[m_{0,j}(p) Z]\), 16-token KV page ceiling rounding, token-proportional prefill/rebuild `t_pre(p) = t_0 + p / r_pre`, and Little's-law prefill stall interference.
5. Proved explicitly that shifting rewards by decline baseline \(v_0 \ne 0\) adds a policy-invariant constant \(-n\rho(\sum_i\Lambda_i)v_0\) under A4.
6. Added exact interiority/open-interval qualifiers to T3(c) and Proposition 10(a)–(c), unified common full-batch rate \(r_b = r_s(b_s)\) interior-kink root-finding for the balance cap \(\bar\ell\), and added Upper-Concave-Envelope (UCE) diagnostics in \((S, \Delta)\) space.
7. Completed the Campbell characteristic-function proof of T5(c) showing \(n^{1/(\alpha-1)}\) stable memory fluctuations for uncapped \(2 < \alpha < 3\) Pareto tails and cap restoration \(F_2 = \Theta(\ell^{3-\alpha})\).

Added **Proposition 12 (Closed-Loop Dual-Resource Lyapunov Primal-Dual Policy)** with a full quadratic Lyapunov proof: maintaining virtual slot-work and KV-work queues \(Q_{j,S}, Q_{j,F}\) with step scale \(v_{\text{scale}} = v_0 / \sqrt{n}\) achieves simultaneously an \(O(\sqrt{n})\) cluster optimality gap against \(n V^*(\rho)\) and \(O(1/\sqrt{n})\)-second virtual drain-time backlogs (i.e., \(O(\sqrt{n})\) total virtual work) without prior knowledge of \(\rho\) or \(\Lambda\), paired with Bernstein third-moment KKT risk pricing and online EWMA `RateTracker` adaptation to 40% inter-run GPU speed drift and non-stationary bursts. Also added four nested zero-ML observable prompt partitions (`blind`, `geometry`, `domain`, `domain_length`) and discrete gate confidence thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) under Proposition 9.

## Literature verification and `dev-final` parseability audit

Verified every 2024–2026 citation and reviewer-requested reference against published proceedings and arXiv records. Corrected two factual errors in `docs/problem-formulation.md`'s prior-work table: `SARA (arXiv:2609.26763)` (Liu, Yu, Gao, & Zhang 2026) is an analytical disaggregated queueing framework rather than a system lacking analysis, and `Jaillet et al. (arXiv:2502.07115)` studies competitive online batching (MC-SF) rather than quadratic shadow pricing. Flagged broken entries in the original `MSOM_LLMRouting/reference.bib` (`ramesh2024group` mis-cited for reasoning RLFT, `achiam2023gpt` mis-cited for GPT-5 Instant, inconsistent `altman2024tweet`, blog citation `openai2024cost`, and wrong venue in `chen2016xgboost`) for removal during manuscript rewrite.

Audited all 5,040 graded visits in local `~/.local/state/routing/stage2/dev-final/`. Pooled parse failure dropped from 16.6% to 5.20% after the Qwen3 BPE `<answer` fix (MC 1.33% with 0.0% on specialist; math 4.94%; code 10.35%). All 149 code parse failures were `unclosed` at the full 1,024-token answer window, and 143/149 (96.0%) occurred after tight positive reasoning caps (512–2,048) caused models to spill unfinished reasoning into `#` comments. Under the default fast-gate configuration (`gate_max_cap = 0`, where gate code failure is only 3.3%), active-menu parse failure drops below 5% and gate@8192 cascades no longer empty the Phase III plateau.

## Documentation and repository cleanup

Removed superseded Stage 0 / Stage 1 / Stage 2 protocols and obsolete stage-prefixed result dumps (`mvp-design.md`, `study-protocol*.md`, `zenith-stage0.md`, `a100-live.md`, `stage1-pilot/calibration/replay/panel.*`). Reorganized all verified A100 hardware evidence into three clean semantic reports under `docs/results/` (`allocator-physics.md`, `capacity-validation.md`, `answer-elicitation.md`). Consolidated validation plans into `docs/validation-protocol.md` aligned with the refactored nine-module `src/triage/` architecture and seven semantic CLI scripts in `scripts/`, and refreshed `README.md` and `docs/summary.md`.
