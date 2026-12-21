# Two-Tier Triage and Discretionary Service Depth in Memory-Constrained Language Model Serving

## Overview and Research Question

Online language model platforms serve heterogeneous requests using models that differ in speed, memory footprint, and reasoning capability. Classical service operations theory builds on three physical premises: an active job occupies one fixed server slot regardless of elapsed service time (Hopp, Iravani, and Yuen 2007; Anand, Pac, and Veeraraghavan 2011), referring an unresolved job from a frontline gatekeeper to a specialist transfers remaining work without repeating setup from scratch (Shumsky and Pinker 2003; Lee, Pinker, and Shumsky 2012), and priority rules weight jobs by linear mean service rates.

Autoregressive language model inference departs from all three premises through one physical mechanism: key-value (KV) cache memory accumulates linearly as tokens are generated and remains pinned in GPU high-bandwidth memory until completion. A job that generates $\ell$ output tokens therefore consumes a space-time memory volume that grows quadratically in $\ell$. Moreover, because heterogeneous models have incompatible hidden representations, referring an uncertain job from a fast gatekeeper model to a reasoning specialist model forfeits the gatekeeper memory state and incurs a full cold-prefill setup on the specialist.

This study asks how a service operator should coordinate two operational levers under stochastic arrivals and convex tail-delay costs:

1. **Triage and referral architecture**: when to resolve a request directly at a fast gatekeeper tier, when to attempt gatekeeper triage with conditional referral to a specialist tier, and when to route directly to the specialist tier.
2. **Discretionary service depth**: how much token generation budget $\ell$ to allocate at the specialist tier as memory congestion fluctuates.

---

## Stage 0 Minimal Viable Mathematical Model

### Primitives

Requests arrive according to a Poisson process with rate $\lambda$. Each request carries an observable complexity index $x \in [0, 1]$ drawn from distribution $F(x)$ and an initial prompt footprint $m_0$.

The service facility consists of two tiers $j \in \{1, 2\}$:

- **Tier 1 (Gatekeeper)**: token generation rate $r_1$, memory capacity $M_1$, cold-prefill setup time $s_1$, per-token memory growth coefficient $\gamma_1$, and expected service quality $V_1(x)$.
- **Tier 2 (Specialist)**: token generation rate $r_2 < r_1$, memory capacity $M_2$, cold-prefill setup time $s_2 > s_1$, per-token memory growth coefficient $\gamma_2 > \gamma_1$, and discretionary token depth cap $\ell \in [\underline{\ell}, \bar{\ell}]$.

For a complexity-$x$ request assigned depth cap $\ell$ on Tier 2, natural generation demand is a non-negative random variable $L(x)$, realized generation length is $Z(x, \ell) = \min(L(x), \ell)$, and expected service quality $V_2(x, \ell)$ is increasing and strictly concave in $\ell$. Capability advantage satisfies $\frac{\partial}{\partial x}[V_2(x, \bar{\ell}) - V_1(x)] > 0$.

### Space-Time Capacity Footprint

While generating token $u \in [0, Z]$, an active job on Tier $j$ holds $m_{0,j} + \gamma_j u$ units of memory. Integrating occupied memory over prefill and decode time yields the space-time capacity footprint:

$$\mathcal{K}_j(Z) = m_{0,j}\left(s_j + \frac{Z}{r_j}\right) + \frac{\gamma_j Z^2}{2 r_j}.$$

Taking expectations for stochastic length $Z = \min(L(x), \ell)$ gives:

$$\mathbb{E}[\mathcal{K}_j(Z)] = m_{0,j}\left(s_j + \frac{\mathbb{E}[Z]}{r_j}\right) + \frac{\gamma_j}{2 r_j}\Big((\mathbb{E}[Z])^2 + \mathrm{Var}(Z)\Big).$$

Generation length variance enters expected memory consumption directly from physical integration without ad-hoc risk penalties.

### Operational Modes and Delay Cost

For each request, the operator selects a depth cap $\ell$ (when Tier 2 is used) and one of three modes:

- **Mode G (Gatekeeper Direct)**: Tier 1 processes and delivers the response; sojourn delay is $D = D_1$.
- **Mode R (Try-Then-Refer)**: Tier 1 runs first and checks response confidence; with probability $1 - q(x)$ it delivers immediately ($D = D_1$), and with unresolved probability $q(x)$ (increasing in $x$) it refers the request to Tier 2, which pays full cold setup $s_2$ and executes up to depth $\ell$ ($D = D_1 + D_2$).
- **Mode S (Specialist Direct)**: Tier 2 processes the request directly up to depth $\ell$, bypassing Tier 1 ($D = D_2$).

End-to-end sojourn delay $D$ incurs a strictly increasing, strictly convex cost $C(D)$ (such as quadratic delay cost $C(D) = \frac{1}{2} c D^2$ or convex SLA exceedance cost $c [D - \bar{d}]_+^p$ with $p \ge 1$). The operator maximizes long-run average net service value $\mathbb{E}[V - C(D)]$ subject to tier memory capacities $(M_1, M_2)$.

---

## Core Structural Propositions and Theorems

The statements below are the design's proposed results. The variance term and finite-menu calculation follow from the stated primitives. Faster depth contraction and disappearance of the referral band as the arrival rate rises do not follow in general. The experiments test these claims without imposing them on the fitted response curves. The [one-way switch of the binding resource](structure.md#one-way-switch-of-the-binding-resource) contradicts the faster contraction in Theorem 1 for the case it covers, and the [cascade share in four load phases](structure.md#t4-cascade-share-in-four-load-phases) and a fluid calculation on development data contradict the monotone referral collapse in Theorem 2. Neither should be cited as a result.

1. **Proposition 1 (Uncongested Three-Region Triage)**: As $\lambda \to 0$, optimal routing partitions $[0, 1]$ via two thresholds $0 \le \underline{x}^* \le \bar{x}^* \le 1$ into Mode G on $[0, \underline{x}^*)$, Mode R on $[\underline{x}^*, \bar{x}^*]$, and Mode S on $(\bar{x}^*, 1]$, with unconstrained depth $\ell^*(x) = \bar{\ell}$. The referral band $[\underline{x}^*, \bar{x}^*]$ is non-empty whenever expected Tier-2 setup and execution savings on resolved cases exceed Tier-1 diagnostic cost.
2. **Theorem 1 (Quadratic Memory Compression of Service Depth and Failure of Mean-Only Rules)**: Given Tier-2 congestion shadow price $\psi_2(W_2) > 0$, optimal service depth $\ell^*(x; W_2)$ satisfies
   $$\frac{\partial V_2(x, \ell)}{\partial \ell} = \psi_2(W_2)\,\mathbb{P}(L(x) > \ell)\,\frac{m_{0,2} + \gamma_2 \ell}{r_2}.$$
   Because $\gamma_2 > 0$ makes marginal space-time cost increase linearly in $\ell$, optimal service depth contracts strictly faster under rising congestion than in classical constant-footprint discretionary queues ($\gamma_2 = 0$). Furthermore, mean-only routing rules ($c\mu$) under-price heavy-tailed requests by omitting $\frac{\gamma_2}{2 r_2}\mathrm{Var}(Z)$.
3. **Theorem 2 (Collapse of the Referral Band under Congestion)**: Rising Tier-1 load $W_1$ lowers $\bar{x}$, whereas rising Tier-2 load $W_2$ raises $\underline{x}$. Under strictly convex delay costs $C''(D) > 0$ and cold-setup loss $s_2 > 0$, rising aggregate arrival rate $\lambda$ causes serial delay penalty $C(D_1 + D_2) > C(D_1) + C(D_2)$ and dual memory consumption to shrink the referral band monotonically until it vanishes ($\underline{x} = \bar{x}$) above a critical load $\lambda^*$. Above $\lambda^*$, single-shot ex-ante routing strictly dominates try-then-refer cascading.
4. **Theorem 3 (Closed-Form Space-Time Marginal Value Control)**: Using instantaneous marginal delay shadow prices $\psi_j(t)$ calibrated from observed tier delay and memory occupancy, evaluating $\ell^*(x; t)$ from Theorem 1 and selecting $\arg\max_{m \in \{G, R, S\}} \{\text{Expected Quality} - \text{Expected Convex Delay} - \text{Space-Time Shadow Cost}\}$ requires $O(1)$ arithmetic operations per request without offline policy training.

---

## Worked Numerical Example

Consider Tier 1 (`s_1 = 0.05 s`, `r_1 = 200 tok/s`, `m_{0,1} = 1`, `\gamma_1 = 0.001`) and Tier 2 (`s_2 = 0.20 s`, `r_2 = 80 tok/s`, `m_{0,2} = 2`, `\gamma_2 = 0.004`) with two candidate depth caps on Tier 2 (`400` vs `1600` tokens), accuracy scaled to 100 points, and delay cost $C(D) = 0.01 D^2$.

- Space-time memory footprints: Tier 1 (`200 tok`) uses $\mathcal{K}_1 = 1.15$; Tier 2 (`400 tok`, `5.20 s`) uses $\mathcal{K}_2(400) = 14.40$; Tier 2 (`1600 tok`, `20.20 s`) uses $\mathcal{K}_2(1600) = 104.40$.
- Arriving query ($x = 0.65$): Mode G yields `55.0` points; Mode S yields `80.0` (`400 tok`) or `88.0` (`1600 tok`); Mode R resolves locally 30% of the time and refers 70% of the time (`87.5` points at `1600 tok`, `79.5` points at `400 tok`).
- **Idle regime** ($W_1 = W_2 = 0\text{ s}$, $\psi_1 = 0.01, \psi_2 = 0.02$): Tier 2 selects full depth `1600 tok` (`81.83` vs `79.44`), and Mode R (`82.86`) beats Mode S (`81.83`) and Mode G (`54.98`).
- **Congested regime** ($W_1 = 7\text{ s}, W_2 = 20\text{ s}$, $\psi_1 = 0.80, \psi_2 = 0.50$): Tier-2 full depth collapses under quadratic memory cost (`19.64`) and compresses to `400 tok` (`66.45`); meanwhile Mode R suffers serial delay `33.25 s` plus dual memory charges (`65.60`), losing to direct specialist routing Mode S (`66.45`).

---

## Staged Expansion Roadmap

- **Stage 0 (MVP Core)**: Two open-source models (fast gatekeeper + reasoning specialist), linear/statistical complexity signal $x$, analytical proofs of Proposition 1 and Theorems 1–3, discrete-event queueing verification, and live two-GPU vLLM validation.
- **Stage 1 (Signal Precision Comparative Statics)**: Quantify how complexity estimation noise $\hat{x} = x + \epsilon$ shifts $(\underline{x}, \bar{x})$ and separates information value from congestion control value.
- **Stage 2 (Fixed-Budget GPU Partitioning)**: Compare homogeneous specialist deployment against two-tier partitioning under static-weight plus dynamic-KV memory conservation ($M = W_{\text{static}} + M_{\text{KV}}$).
- **Stage 3 (Multi-Tier Pool and Disaggregated Serving)**: Extend to $M > 2$ tiers and compare co-located continuous batching against prefill-decode disaggregation.
