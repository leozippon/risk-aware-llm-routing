# Fluid phase diagram, hardware-pinned balance caps and zero-ML partition value

Evaluating `scripts/compute-phase-map.py` on the 5,040-visit development benchmark (`dev-final`) and the disjoint 5,040-visit out-of-sample benchmark (`heldout-final`) with A100-calibrated serving physics (`physics.json` and `aggregate.json`) tests Theorems 2, 3, and 4 and Propositions 9 and 10 of the [problem formulation](../problem-formulation.md) and [theory proofs](../theory-proofs.md). Across both splits, restricting the frontline 1.7B gate to fast non-thinking triage (`gate_max_cap = 0`) expands gate saturation capacity \(\rho_g\) by more than 73x, hardware memory-per-slot ratios \(\tilde\mu_s / b_s\) pin interior specialist balance caps \(\bar\ell\) with curvature ratios \(k(\bar\ell)/f(\bar\ell) \in [1.09, 3.04]\), optimal gate-to-specialist cascade shares rise from zero at light load and decay once the gate saturates, and the zero-ML lexical-shape plus prompt-length partition (`geometry`) captures 100% of oracle `domain_length` fluid welfare while outperforming oracle `domain` alone.

## Four-phase boundaries and fast-gate capacity expansion

Under Theorem 2 and Proposition 10, a single homogeneous request pool (`blind` partition, 1 class `all`) exhibits four ordered regimes when \(\rho_2 \le \rho_g\): uncongested full-depth specialist service on \([0, \rho_1]\), specialist cap compression on \((\rho_1, \rho_2)\), a specialist-saturated plateau \([\rho_2, \rho_g]\) where surplus arrivals spill to the fast gate while specialist depth remains pinned, and post-gate compression and admission shedding above \(\rho_g\) up to system saturation \(\hat\rho\). Under multi-class partitions (`domain` and `geometry`), heterogeneous classes enter and exit specialist compression sequentially across 17 to 44 exact affine load-path segments traced by `triage.fluid.trace_load_path`.

| Split | Partition | Gate regime | Specialist slots \(b_s\) | Pool frac | \(\tilde\mu_s / b_s\) (MiB/slot) | \(\rho_1\) (req/s) | \(\rho_2\) (req/s) | \(\rho_g\) (req/s) | \(\hat\rho\) (req/s) | Segments / plateau |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dev` | `blind` | fast (`cap 0`) | 32 | 1.00 | 76.5 | 0.0523 | 10.5910 | 16.5222 | 16.5222 | plateau `[10.59, 16.52]` |
| `dev` | `blind` | unrestricted | 32 | 1.00 | 76.5 | 0.0523 | 60.2995 | 0.0626 | 16.5222 | plateau empty (\(\rho_g\) collapses) |
| `dev` | `domain` | fast (`cap 0`) | 8 | 1.00 | 306.0 | 0.0523 | 1,482.7 | 5.9313 | 109.64 | 16 multi-class segments |
| `dev` | `domain` | fast (`cap 0`) | 8 | 0.50 | 153.0 | 0.0608 | 1,482.7 | 5.9313 | 109.64 | 17 multi-class segments |
| `dev` | `domain` | unrestricted | 8 | 1.00 | 306.0 | 0.0523 | 1,900.2 | 0.0768 | 109.64 | \(\rho_g\) drops 77.2x (`5.93 -> 0.08`) |
| `heldout` | `domain` | fast (`cap 0`) | 8 | 1.00 | 306.0 | 0.0639 | 1,629.7 | 4.5959 | 112.71 | 17 multi-class segments |
| `heldout` | `domain` | fast (`cap 0`) | 8 | 0.50 | 153.0 | 0.0632 | 1,629.7 | 4.5959 | 112.71 | 18 multi-class segments |
| `heldout` | `domain` | unrestricted | 8 | 1.00 | 306.0 | 0.0639 | 871.7 | 0.0624 | 112.71 | \(\rho_g\) drops 73.7x (`4.60 -> 0.06`) |
| `heldout` | `geometry` | fast (`cap 0`) | 16 | 0.50 | 76.5 | 0.0632 | 4,302.8 | 4.8184 | 277.85 | 39 multi-class segments |
| `heldout` | `geometry` | fast (`cap 0`) | 32 | 1.00 | 76.5 | 0.0638 | 4,748.0 | 4.8184 | 296.91 | 44 multi-class segments |

Note that in multi-class instances, `boundaries()` reports \(\rho_2 = \max_i (\text{served}_i(x^{\text{red}}) / \Lambda_i)\), which divides total specialist plateau throughput concentrated on the highest-gain class by that class's arrival share \(\Lambda_i\), whereas individual classes saturate and cascade across intermediate breakpoints between \(\rho_1 \approx 0.06\) req/s and \(\rho_g \approx 4.60\text{--}5.93\) req/s. Allowing unrestricted thinking on the 1.7B gate (`gate_max_cap = None`) causes the LP to assign 4,096- to 8,192-token reasoning traces onto the small gate, exhausting gate KV memory at \(\rho_g = 0.0768\) req/s on `dev` and \(\rho_g = 0.0624\) req/s on `heldout`. Enforcing fast-gate triage (`gate_max_cap = 0`) expands \(\rho_g\) by 77.2x on `dev` and 73.7x on `heldout` and restores the single-class Phase III plateau `[10.5910, 16.5222]` req/s under `blind` at 32 slots.

## Theorem 3 balance-cap pinning, curvature ratios and UCE hull geometry

Theorem 3 predicts that growing KV memory (\(\gamma_s = 0.140625\) MiB/token) induces a unique balance cap \(\bar\ell\) where mean KV footprint per slot \(f(\bar\ell) = F_b(\bar\ell)/S_b(\bar\ell)\) equals effective memory per slot \(q = \tilde\mu_s / b_s\), with marginal-to-average memory ratio \(k(\bar\ell)/f(\bar\ell) > 1\) (making memory-bound cap compression slower than slot-bound compression) and an open elasticity band \([\varepsilon_S, \varepsilon_F^{\text{eff}}]\) over which both specialist slots and KV memory bind simultaneously. Evaluating `triage.fluid.balance_analysis` at the common full-batch decode rate \(r_b = r_s(b_s)\) confirms every structural property on both splits:

| Split | Setting \((b_s, \text{pool})\) | \(q = \tilde\mu_s/b_s\) (MiB/slot) | Domain | Balance cap \(\bar\ell\) | \(k(\bar\ell)/f(\bar\ell)\) | Pinning band \([\varepsilon_S, \varepsilon_F^{\text{eff}}]\) | UCE hull caps | Locally non-concave at \(\bar\ell\) |
|---|---|---:|---|---:|---:|---|---|---|
| `dev` | `(8, 1.0)` | 306.0 | math | 4,355.5 | 2.817 | `[0.634, 1.681]` | `0, 1024, 2048, 4096, 8192` | False |
| `dev` | `(8, 1.0)` | 306.0 | MC | 4,397.1 | 2.908 | `[0.523, 1.430]` | `0, 1024, 2048, 4096, 8192` | False |
| `dev` | `(8, 1.0)` | 306.0 | code | 3,236.0 | 1.793 | `[0.555, 0.955]` | `0, 512, 4096, 8192` | True (bridges `512..4096`) |
| `dev` | `(8, 0.5)` | 153.0 | math | 1,711.7 | 1.569 | `[0.821, 1.245]` | `0, 1024, 2048, 4096` | False |
| `dev` | `(16, 1.0)` | 153.0 | math | 1,712.4 | 1.573 | `[0.817, 1.206]` | `0, 1024, 2048, 4096, 8192` | False |
| `dev` | `(32, 1.0)` | 76.5 | math | 643.4 | 1.770 | `[0.987, 1.528]` | `0, 1024, 2048, 4096, 8192` | True (bridges `0..1024`) |
| `heldout` | `(8, 1.0)` | 306.0 | math | 4,511.4 | 2.800 | `[0.610, 1.607]` | `0, 1024, 2048, 4096, 8192` | False |
| `heldout` | `(8, 1.0)` | 306.0 | MC | 4,681.9 | 3.035 | `[0.375, 1.067]` | `0, 1024, 2048, 4096, 8192` | False |
| `heldout` | `(8, 1.0)` | 306.0 | code | 2,914.9 | 1.827 | `[0.622, 1.089]` | `0, 1024, 2048, 8192` | True (bridges `2048..8192`) |
| `heldout` | `(8, 0.5)` | 153.0 | math | 1,820.6 | 1.566 | `[0.752, 1.138]` | `0, 1024, 2048, 4096` | False |
| `heldout` | `(16, 1.0)` | 153.0 | math | 1,821.0 | 1.570 | `[0.748, 1.103]` | `0, 1024, 2048, 4096, 8192` | False |
| `heldout` | `(32, 1.0)` | 76.5 | math | 659.3 | 1.752 | `[0.965, 1.481]` | `0, 1024, 2048, 4096, 8192` | True (bridges `0..1024`) |

Three empirical regularities stand out:

1. Exact dimensionless \(M/B\) invariance. Halving the KV pool at 8 slots (`(8, 0.5)`, 153.0 MiB/slot) and doubling slots at full pool (`(16, 1.0)`, 153.0 MiB/slot) yield identical balance caps within one token on both `dev` (`1,711.7` vs `1,712.4` on math; `1,573.8` vs `1,574.7` on MC; `758.1` vs `758.6` on code) and `heldout` (`1,820.6` vs `1,821.0` on math; `1,690.4` vs `1,691.1` on MC; `487.2` vs `487.1` on code), while narrowing \(\varepsilon_F^{\text{eff}}\) slightly at 16 slots because batch throughput elasticity \(e_{\text{batch}}(16) < e_{\text{batch}}(8)\).
2. Curvature ratio above unity. Every interior balance cap satisfies \(k(\bar\ell)/f(\bar\ell) \in [1.088, 3.035] > 1\), confirming that quadratic space-time memory accumulation opens a wide non-degenerate dual-binding elasticity band (width up to 1.05 elasticity units at 306 MiB/slot).
3. Upper-Concave-Envelope (UCE) S-curve bridges. In \((S, \Delta)\) space, cap 512 on math and MC sits slightly below the `(0, 1024)` chord (an initial reasoning warm-up threshold before chain-of-thought pays off), while intermediate code caps (`1024, 2048` on `dev`; `512, 4096` on `heldout`) sit below the UCE hull due to tight-cap code comment spillover ([answer-elicitation.md](answer-elicitation.md)). Whenever \(\bar\ell\) falls inside a non-concave bridge (such as `32 slots, full pool` at \(q = 76.5\) MiB/slot, where \(\bar\ell \approx 659\) lies between 0 and 1,024), the LP optimally randomizes across the UCE bridge endpoints `(0, 1024)` rather than selecting the dominated interior cap 512.

## Theorem 4 non-monotone rise-then-fall cascade trajectory

Tracing arrival-weighted gate-to-specialist cascade share \(\sum_i x_{i,\text{casc}}(\rho) / \rho\) from idle load to saturation confirms Theorem 4's non-monotone cascade wave across all partitions and splits:

- At light load (\(\rho \le \rho_1 \approx 0.05\text{--}0.06\) req/s), specialist shadow prices vanish (\(\eta_s = \kappa_s = 0\)) and cascade share is identically 0.0%: every arrival goes directly to the specialist at full depth because frontline gate screening incurs cold-prefill latency and occasional false-positive confidence acceptance without saving scarce specialist capacity.
- As specialist KV memory and slots saturate (\(\rho \in (0.1, \rho_g]\)), positive specialist prices \((\eta_s, \kappa_s)\) make frontline gate self-triage profitable: cascade share rises to **46.9%** on `heldout` `blind` (`B = 8, pool = 0.5`), **33.1%** on `dev` `geometry`, **23.3%** on `dev` `domain` (with 78.5% of code arrivals cascading at \(\rho = 7.84\) req/s), and **19.9%** on `heldout` `domain`.
- Once frontline gate slots saturate (\(\rho > \rho_g\), \(\eta_g > 0\)), cascading consumes scarce gate slots plus referred specialist capacity, so cascade share falls back toward zero (`46.9% -> 0.0%` on `heldout` `blind`, `33.1% -> 5.0%` on `dev` `geometry`, and `18.1% -> 0.0%` on `heldout` `geometry`) as traffic shifts to direct fast-gate service on high-accuracy short option-list prompts and declines low-yield long stems.

## Proposition 9 zero-ML prompt-geometry partition value

Proposition 9 characterizes a prompt router as an observable class partition \(\mathcal P\) whose operational worth is the dual fluid value gain \(V^*(\mathcal P_f) - V^*(\mathcal P_c) \ge 0\). Evaluating all four nested zero-ML partitions calibrated strictly on `dev` prompt medians (`blind` \(\mathcal P_0\), 6-class regex+length `geometry` \(\mathcal P_1\), 3-class oracle `domain` \(\mathcal P_2\), and 6-class oracle `domain_length` \(\mathcal P_{2\times L}\)) across the 9-point logarithmic load sweep (`8 slots, full pool, gate_max_cap = 0`) yields:

| Partition refinement \(\mathcal P_f - \mathcal P_c\) | `dev` prediction mean / max gain | `dev` bound mean / max gain | `heldout` prediction mean / max gain | `heldout` bound mean / max gain | Min gain (both splits) |
|---|---:|---:|---:|---:|---:|
| `geometry - blind` (zero-ML vs blind) | `+2.35885` / `+11.41981` | `+5.67929` / `+27.58902` | `+3.32139` / `+15.34427` | `+7.67390` / `+35.43389` | `0.00000` |
| `domain - blind` (oracle domain vs blind) | `+1.95144` / `+9.44158` | `+5.16513` / `+25.10201` | `+2.65946` / `+11.66260` | `+6.53835` / `+29.15483` | `0.00000` |
| `domain_length - blind` (oracle domain+len) | `+2.35885` / `+11.41981` | `+5.67929` / `+27.58902` | `+3.32139` / `+15.34427` | `+7.67390` / `+35.43389` | `0.00000` |
| `domain_length - domain` (value of length) | `+0.40742` / `+1.97823` | `+0.51416` / `+2.48701` | `+0.66193` / `+3.68167` | `+1.13556` / `+6.27907` | `0.00000` |
| `domain_length - geometry` (oracle gap) | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` / `0.00000` | `0.00000` |

Deterministic \(O(1)\) lexical formatting (`option_list` for `\nA. ... \nD. ...`, `io_spec` for standard-input specifications, and `symbolic_stem` otherwise) aligns 1-to-1 with the three task structures without inspecting oracle labels or running neural encoders, while splitting at development median `prompt_tokens` prices initial prompt KV footprint \(m_0(p)\) and prompt-correlated output length \(E[pZ]\). Consequently, zero-ML `geometry` outperforms oracle `domain` alone by +20.9% on `dev` (`+2.35885` vs `+1.95144`) and +24.9% on `heldout` (`+3.32139` vs `+2.65946`), matches `domain_length` to five decimal places across every tested load and mode, and delivers a +29.7% realized out-of-sample welfare gain over `blind` in discrete-event simulation at \(\rho = 0.40\) ([policy-benchmark.md](policy-benchmark.md)).

## Reproduction commands

```bash
python3 scripts/compute-phase-map.py \
    --panel-run ~/.local/state/routing/stage2/dev-final \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --split dev --compare-gate-regimes --compare-modes \
    --out ~/.local/state/routing/experiments/phase-map-dev.json \
    --markdown-out ~/.local/state/routing/experiments/phase-map-dev.md

python3 scripts/compute-phase-map.py \
    --panel-run ~/.local/state/routing/stage2/heldout-final \
    --panel-dir ~/.local/state/routing/stage2/panel \
    --physics ~/.local/state/routing/zenith/stage1-20261209T165137Z-jr0MRRkFog/artifacts/physics.json \
    --capacity ~/.local/state/routing/zenith/stage1-20261221T165543Z-NdzBZrgwkr/artifacts/aggregate.json \
    --split heldout --compare-gate-regimes --compare-modes \
    --out ~/.local/state/routing/experiments/phase-map-heldout.json \
    --markdown-out ~/.local/state/routing/experiments/phase-map-heldout.md
```
