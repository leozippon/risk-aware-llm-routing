# Problem formulation and mathematical theory

This document states the operations research formulation for the revision of MSOM-2026-0277. An LLM service provider operates an automatic endpoint that assigns each arriving request a model tier, a reasoning token cap, and optionally a conditional referral from a fast gatekeeper model to a larger reasoning specialist. Each serving engine batches active requests continuously under two physical capacity limits: a concurrency limit on sequence slots and a pool of Key-Value (KV) cache memory that every sequence fills linearly as it decodes. We formulate joint routing, reasoning-depth control, and cascading directly on these dual limits, prove the structural phase diagram and asymptotic bounds (full proofs in [theory-proofs.md](theory-proofs.md)), specify a zero-ML closed-loop primal-dual controller alongside a two-price index rule, and connect the theory to hardware experiments in [validation-protocol.md](validation-protocol.md).

The fluid program describes saturation, reasoning caps and referrals as demand rises (T2–T4 and Proposition 10). T1 bounds realized welfare under per-replica limits. The Poisson margin and recovery results use an infinite-server benchmark or a fully pooled tier (T5 and Propositions 6 and 11). Proposition 12 bounds the value of assigned work in a virtual queue model. For a request that must finish by a deadline, [Proposition 13](#proposition-13-deadline-admission-on-one-replica) computes the largest safe output cap on a particular replica under a synchronous decode model. The distinction matters because a cluster can have enough free memory in total while every individual replica lacks room for the next visit.

## Model

Requests of observable class \(i \in \mathcal I\) arrive as independent Poisson streams, each with its own rate \(n \rho \Lambda_i\), where \(\Lambda\) is a fixed class mix, \(\rho > 0\) is the aggregate load, and \(n \ge 1\) is the number of homogeneous replicas per tier. Tier \(j \in \{g, s\}\) (gate or specialist) has \(B_j = n b_j\) sequence slots and physical KV memory \(M_j = n \mu_j\) MiB. To account for irreducible unused headroom under real engine admission and eviction (measured at 2% to 11% in [capacity-validation.md](results/capacity-validation.md)), the effective memory pool is \(\tilde M_j = n \tilde \mu_j = n u_j \mu_j\) with \(u_j \in (0, 1]\) (\(u_j = 1\) for the rigorous upper bound of T1 and calibrated \(u_s = 0.941\) for operational prediction).

Each class \(i\) has a finite augmented action menu \(\mathcal A_{i,0} = \mathcal A_i \cup \{\text{decline}\}\). An action \(a \in \mathcal A_i\) is one of two service types. Direct service \((j, \ell)\) runs one visit on tier \(j\) with reasoning cap \(\ell\). A cascade \((\ell_g, \ell_s, \tau)\) runs a gate visit with cap \(\ell_g\), observes a confidence signal \(C_g\) and parse status at completion, and triggers an observable referral indicator \(I_\tau = \mathbf{1}\{\text{invalid parse} \lor C_g < \tau\}\); when \(I_\tau = 1\) (probability \(\pi_i(a) = P(I_\tau = 1)\)), the request executes a cold specialist visit with cap \(\ell_s\) using the original prompt without transferring gate KV state. Decline uses zero tier resources and earns a baseline value \(v_0\) (zero for plain shedding, \(v_0 > 0\) for an external degraded fallback, or \(v_0 < 0\) for an explicit shedding penalty). Under Assumption A4 below, total decided requests per unit time converge to \(n \rho \sum_i \Lambda_i\), so subtracting \(v_0\) from every action shifts long-run value by the policy-invariant constant \(-n \rho (\sum_i \Lambda_i) v_0\); all values below are measured net of \(v_0\), giving decline net value zero.

### Coupled dual-resource serving physics

A visit on tier \(j\) arrives with prompt length \(p\) tokens (possibly random within class \(i\)) and decodes \(Z = A + \min(L, \ell)\) tokens, where \(L\) is uncapped reasoning length and \(A\) is final answer length. With page size \(\beta_{\text{page}, j}\) (16 tokens in vLLM 0.22.0), fixed per-sequence overhead \(m_{\text{fixed}, j}\), and linear KV growth slope \(\gamma_j\) MiB/token, the initial prompt memory and prefill setup duration are

\[
m_{0,j}(p) = m_{\text{fixed},j} + \gamma_j \beta_{\text{page},j} \left\lceil \frac{p}{\beta_{\text{page},j}} \right\rceil, \qquad t_{\text{pre},j}(p) = t_{0,j} + \frac{p}{r_{\text{pre},j}},
\]

where \(t_{0,j}\) is fixed scheduling/HTTP overhead and \(r_{\text{pre},j}\) is the prefill and eviction-rebuild token rate (about \(1.67 \times 10^4\) tokens/s, corresponding to the 60 µs/token rebuild time observed in [allocator-physics.md](results/allocator-physics.md)). While decoding token \(u \in [0, Z]\), the visit holds \(m_{0,j}(p) + \gamma_j u\) MiB. Let the rate-free joint moments over \((p, Z)\) for a visit on tier \(j\) be

\[
\tau_{\text{pre}} = E[t_{\text{pre},j}(p)], \qquad \mu_{\text{pre},1} = E[m_{0,j}(p)\,t_{\text{pre},j}(p)], \qquad \mu_{\text{pre},2} = E[m_{0,j}(p)^2\,t_{\text{pre},j}(p)],
\]
\[
\alpha_0 = E[Z], \qquad \alpha_1 = E\!\left[m_{0,j}(p) Z + \frac{\gamma_j}{2} Z^2\right], \qquad \alpha_2 = E\!\left[\frac{(m_{0,j}(p) + \gamma_j Z)^3 - m_{0,j}(p)^3}{3\gamma_j}\right].
\]

Retaining the joint expectation \(E[m_{0,j}(p) Z]\) preserves prompt-output covariance within coarse request classes. Under constant decode rate \(r\) without cross-stream prefill interference, a single visit's expected slot-time, memory-time, and squared-memory-time are

\[
S = \tau_{\text{pre}} + \frac{\alpha_0}{r}, \qquad F = \mu_{\text{pre},1} + \frac{\alpha_1}{r}, \qquad F_2 = \mu_{\text{pre},2} + \frac{\alpha_2}{r}.
\]

On real co-located engines, two further physical effects enter. First, per-stream decode speed falls with active concurrency \(N\) according to a fitted step law \(r_j(N) = (\tau_{0,j} + \tau_{1,j} N)^{-1}\), so total token output \(g_j(N) = N r_j(N)\) is nondecreasing and concave with elasticity \(e_j(N) = \tau_{0,j} / (\tau_{0,j} + \tau_{1,j} N) \in (0, 1]\). Second, in a serial prefill-decode engine without chunked-prefill isolation, each prefill stalls \(N_{\text{stall}} - 1\) co-resident decode streams; by Little's law at operating concurrency \(N_{\text{stall}}\), the stall-adjusted footprints at rate \(r\) are

\[
S(r, N_{\text{stall}}) = N_{\text{stall}}\,\tau_{\text{pre}} + \frac{\alpha_0}{r}, \qquad F(r, N_{\text{stall}}) = \mu_{\text{pre},1} + (N_{\text{stall}} - 1)\tau_{\text{pre}}\bar m_{\text{dec}} + \frac{\alpha_1}{r}, \qquad F_2(r, N_{\text{stall}}) = \mu_{\text{pre},2} + (N_{\text{stall}} - 1)\tau_{\text{pre}}\bar m_{\text{dec},2} + \frac{\alpha_2}{r},
\]

where \(\bar m_{\text{dec}} = \alpha_1/\alpha_0\) and \(\bar m_{\text{dec},2} = \alpha_2/\alpha_0\) (zero when \(\alpha_0 = 0\)). For the rigorous T1 upper bound (`bound` mode), \(N_{\text{stall}} = 1\), \(u_j = 1\), slot rows use \(r_j(b_j)\), and memory rows and delay floors use the single-stream rate \(r_j(1)\). For operational prediction (`prediction` mode), slot rows use \(r_b = r_j(b_j)\) with \(N_{\text{stall}} = b_j\), while each action's memory row and delay use its single-action saturation concurrency \(N_a = \max(1, \min(b_j, \tilde\mu_j S(r_b, b_j) / F(r_b, b_j)))\) at rate \(r_j(N_a)\).

Write \(S_{ij}(a)\), \(F_{ij}(a)\), and \(F_{2,ij}(a)\) for the expected tier-\(j\) totals of class \(i\) under action \(a\). For a cascade \((\ell_g, \ell_s, \tau)\), gate footprints equal the unconditional gate visit moments at cap \(\ell_g\), while specialist footprints equal \(\pi_i(a)\) times the conditional moments of the specialist visit given \(I_\tau = 1\). The ratio \(f = F/S\) is the mean KV memory held by a running visit. Measured inputs on A100-80GB with Qwen3-1.7B and Qwen3-8B are \(\gamma_g = 0.109375\) and \(\gamma_s = 0.140625\) MiB/token, usable pools of 2,023 and 2,601 MiB, prefill/rebuild time about 60 µs/token, and specialist step-law rates of 47.2, 43.4, 39.8 and 34.1 tokens/s at 1, 8, 16 and 32 running visits ([allocator-physics.md](results/allocator-physics.md), [capacity-validation.md](results/capacity-validation.md)).

### Objective, assumptions and fluid program

Action \(a\) yields expected quality \(R_i(a) \ge 0\) (measured from \(v_0\)). Waiting and service delay carry a linear holding cost \(c \ge 0\) per request-second, reported across a sweep of \(c\). The net value of action \(a\) is \(\Delta_i(a) = R_i(a) - c \sum_j S_{ij}(a)\), charging only the unavoidable service duration, with \(\Delta_i(\text{decline}) = 0\). Tail latency percentiles (P95, P99, CVaR95), TTFT, TPOT, preemption rates, and SLO goodput are reported as realized operational outcomes rather than heuristic reward weights.

Four assumptions govern the stochastic system:

- (A1) Given class \(i\), a request's primitives \((p, L, A, I, Q)\) across tiers and caps are independent of arrival times and other requests and remain unobserved until the visit that reveals them.
- (A2) Slot and KV-memory limits hold at every instant on every replica \(m \in \{1, \dots, n\}\): \(N_{jm}(t) \le b_j\) and \(K_{jm}(t) \le \mu_j\). Each replica's per-stream decode rate \(r_j(N)\) is nonincreasing in running count \(N\) with total output \(g_j(N) = N r_j(N)\) nondecreasing on \(\{1, \dots, b_j\}\). (The constant-rate specialization sets \(r_j(N) \equiv r_j\).)
- (A3) A policy selects a request's action \(a \in \mathcal A_{i,0}\) before its first visit starts using only history up to that time and completes every admitted request. It may queue requests and preempt running visits; a preempted visit releases its slot and KV memory and later rebuilds its retained tokens via prefill before decoding the remaining tokens.
- (A4) Prompt length \(p\), output length \(Z\) and realized quality \(Q\) are bounded (relaxed in T5(c) to analyze uncapped heavy tails), and the expected number of requests in the system satisfies \(E[X(T)] = o(T)\).

The fluid linear program at load \(\rho\) with effective capacities \((b_j, \tilde\mu_j)\) is

\[
V^*(\rho) = \max_{x \ge 0} \sum_{i \in \mathcal I} \sum_{a \in \mathcal A_i} x_{ia} \Delta_i(a) \quad \text{subject to} \quad \sum_{a \in \mathcal A_i} x_{ia} \le \rho \Lambda_i, \quad \sum_{i,a} x_{ia} S_{ij}(a) \le b_j, \quad \sum_{i,a} x_{ia} F_{ij}(a) \le \tilde\mu_j .
\]

The declined rate of class \(i\) is the demand slack \(x_{i,\text{decline}} = \rho\Lambda_i - \sum_{a \in \mathcal A_i} x_{ia} \ge 0\). Write \(\theta_i \ge 0\) for the optimal dual price of class \(i\)'s demand row (the request price), and \(\eta_j \ge 0\), \(\kappa_j \ge 0\) for tier \(j\)'s slot and memory shadow prices. At prices \((\eta, \kappa)\), the reduced index of action \(a \in \mathcal A_{i,0}\) is \(\iota_i(a) = \Delta_i(a) - \sum_j [\eta_j S_{ij}(a) + \kappa_j F_{ij}(a)]\), with \(\iota_i(\text{decline}) \equiv 0\).

### Scope boundaries: dimensionless scaling and disaggregated serving

Two architectural boundaries clarify production interpretation. First, hardware tests on A100-80GB use deliberately sized KV pools (1.3 to 2.6 GiB at 8 to 32 slots) rather than the full 80 GiB HBM, because the governing physics depends on the dimensionless ratio \(\tilde\mu_j / b_j\) (KV memory per concurrent slot) and the single-visit pool share, not raw GiB. Production 80 GiB clusters running 128 to 512 concurrent slots share the same \(\tilde\mu_j / b_j\) regime; [capacity-validation.md](results/capacity-validation.md) directly verified that doubling both \(B\) and \(M\) at fixed \(M/B\) reproduces both the binding resource and normalized occupancy \(n/B\). Second, this model analyzes co-located continuous-batching engines (such as standard vLLM deployments) without prefix caching or more than two tiers. Under prefill-decode disaggregation (Splitwise, DistServe, Mooncake, SARA), prefill clusters are compute-bound while decode clusters remain governed by the exact same dual slot and growing-KV memory constraints, with an added KV-transfer term \(m_{0,j}(p) / B_{\text{net}}\) entering \(t_{\text{pre},j}(p)\); extending the two-tier program to disaggregated decode pools therefore leaves the decode-side moment hierarchy and balance-cap structure intact while changing only the setup term.

## Structural results

### T1. Sample-path fluid upper bound (supporting, [proved](theory-proofs.md#t1-fluid-upper-bound))

Assume A1 to A4 from an empty initial state. For every finite \(n \ge 1\) and every admissible policy, the long-run average net value \(W = \limsup_{T \to \infty} T^{-1} E[\text{quality completed by } T - c \int_0^T X(t)\,dt]\) (measured net of \(v_0\)) satisfies \(W \le n V^*_{\text{bound}}(\rho)\), where \(V^*_{\text{bound}}(\rho)\) evaluates the fluid program at full physical memory \(\mu_j\), slot-row rate \(r_j(b_j)\) with \(N_{\text{stall}} = 1\), and memory-row and delay-floor rate \(r_j(1)\).

The proof integrates running counts and KV areas replica by replica over \([0, T]\). It requires neither stationarity, Little's law, nor concavity of \(g_j(N)\): nondecreasing \(g_j(N) = N r_j(N)\) bounds the slot-time area from above at \(r_j(b_j)\), while nonincreasing \(r_j(N) \le r_j(1)\) bounds each visit's decode duration and KV integral from below at \(r_j(1)\). Any serial prefill stall only increases slot residency and preserves the bound.

The [replica packing cuts](theory-proofs.md#replica-packing-cuts-and-counterexample) strengthen T1. For each \(k=2,\ldots,b_j\), at most \(k-1\) visits on one replica can simultaneously hold more than \(\mu_j/k\) memory each. Adding a row for the minimum time spent above each threshold yields \(W\le nV^*_{\mathrm{cut}}\le nV^*_{\mathrm{bound}}\). The reported four-row LP omits these optional cuts. With two slots and every visit occupying over half the pool, the aggregate relaxation can overstate feasible welfare by an amount proportional to \(n\).

### T2. Saturation invariance and two-price index structure (main, [proved](theory-proofs.md#t2-saturation-invariance))

Let \(x^\infty\) be a basic optimal solution of the fluid program without its demand rows, and set \(\hat\rho = \max_i \sum_{a \in \mathcal A_i} x^\infty_{ia} / \Lambda_i\).

(a) For every \(\rho \ge \hat\rho\), \(x^\infty\) is optimal and \(V^*(\rho) = V^*(\hat\rho)\). Served rates, caps, and cascades are invariant to load, and each served class share decays as \(x^\infty_{ia}/(\rho\Lambda_i) \propto 1/\rho\). For \(\rho > \hat\rho\), every optimal dual solution has \(\theta_i = 0\) and every active action satisfies \(\iota_i(a) = 0\).

(b) \(V^*(\rho)\) is concave, nondecreasing, and piecewise linear in \(\rho\).

(c) At any load \(\rho\) and any optimal dual prices \((\eta, \kappa)\), an optimal assignment gives class \(i\) only actions in \(\arg\max_{a \in \mathcal A_{i,0}} \iota_i(a)\) (where \(\iota_i(\text{decline}) = 0\)).

Corollary (basic split bound). In any basic optimal solution with \(\beta \le 4\) binding resource rows, the number of classes with two or more positive rates in the augmented menu \(\mathcal A_{i,0}\) (including decline) is at most \(\beta\) (at most two per tier). At saturation \(\rho \ge \hat\rho\), at most \(\beta\) (class, action) pairs are served in total.

Gate service as the default (Lemma 3). While the gate's two resource rows remain slack, subtracting each class's best gate-only net value \(\Delta_{ig}\) from every action shifts the default from decline to gate service, leaving a two-row reduced program on the specialist alone. This reduction is exact until gate usage hits either gate row.

### T3. Kink pinning and four load phases of the reasoning cap (main, [proved](theory-proofs.md#t3-kink-pinning-and-four-load-phases-of-the-cap) for one class)

Take one class with one gate action (\(\Delta_g > 0\), capacity \(y_g = \min(b_g/S_g, \tilde\mu_g/F_g)\)) and direct specialist service over caps \(\ell \in [\ell_{\min}, \ell_{\max}]\), without cascades. Let \(b = b_s\), \(\tilde\mu = \tilde\mu_s\), and \(y(\ell) = \min(b/S(\ell), \tilde\mu/F(\ell))\). Against an outside alternative worth \(v\), a saturated specialist at cap \(\ell\) earns \(\Phi_v(\ell) = (\Delta_s(\ell) - v) y(\ell)\). Write \(\varepsilon_h = \ell h'/h\) for elasticity in \(\ell\), \(\varepsilon_\Delta\) for that of \(\Delta_s - v\), and \(k(\ell) = E[m_{0,s}(p)] + \gamma_s(\ell + E[A])\) for marginal memory at the cap when \(p, A, L\) are independent. The balance cap \(\bar\ell\) solves \(f(\bar\ell) = \tilde\mu/b\). Assume (H1) \(L\) has no atoms on the interval and \(P(L > \ell_{\max}) > 0\), (H2) \(k(\ell) > f(\ell)\) on the interval, and (H3) \(\Delta_s\) is differentiable.

(a) \(S' = P(L > \ell)/r\) and \(F' = P(L > \ell) k(\ell)/r\), so \(\varepsilon_F = \varepsilon_S k/f\) and \(f(\ell)\) strictly increases wherever \(P(L > \ell) > 0\).

(b) For an interior balance cap \(\bar\ell \in (\ell_{\min}, \ell_{\max})\) with \(\bar\ell > 0\) and \(\Delta_s(\bar\ell) > v\), \(\Phi_v\) has a strict local maximum at \(\bar\ell\) if \(\varepsilon_S < \varepsilon_\Delta < \varepsilon_F\) there, and no local maximum if \(\varepsilon_\Delta \notin [\varepsilon_S, \varepsilon_F]\). The band has positive width if and only if \(P(L > \bar\ell) > 0\) and \(k(\bar\ell) > \tilde\mu/b\), which requires \(\gamma_s > 0\). When \(\gamma_s = 0\), \(f \equiv E[m_{0,s}]\) and the band is empty.

(c) Assume (H4) \(\Delta_s\) is strictly concave as a function of \(S\). Then a single cap \(\ell(v) = \operatorname{median}(\ell_F, \bar\ell, \ell_S)\) maximizes the specialist's saturated problem against \(v\), where \(\ell_S\) maximizes \((\Delta_s - v)/S\) and \(\ell_F \le \ell_S\) maximizes \((\Delta_s - v)/F\). For an interior \(\bar\ell \in (\ell_{\min}, \ell_{\max})\) with \(\bar\ell > 0\) and \(\Delta_s(\bar\ell) > v\), \(\ell(v) = \bar\ell\) if and only if \(\varepsilon_S \le \varepsilon_\Delta \le \varepsilon_F\) at \(\bar\ell\). The optimizer \(\ell(v)\) is continuous and nondecreasing in \(v\).

(d) Under (H1)–(H4) with unconstrained maximizer \(\Delta_s(\ell_u) > \Delta_g\), let \(\ell^* = \ell(\Delta_g)\) and \(\ell^{**} = \ell(0)\), so \(\ell^{**} \le \ell^* \le \ell_u\). Set \(\rho_1 = y(\ell_u)/\Lambda\), \(\rho_2 = y(\ell^*)/\Lambda\), \(\rho_g = \rho_2 + y_g/\Lambda\), and \(\hat\rho = (y(\ell^{**}) + y_g)/\Lambda\). At every load the full program has an optimal solution passing through four phases:

- Phase I (\(\rho \le \rho_1\)): every request uses the specialist at \(\ell_u\) with all resource rows slack.
- Phase II (\(\rho_1 \le \rho \le \rho_2\)): every request uses the specialist at the unique cap solving \(y(\ell) = \rho\Lambda\), falling from \(\ell_u\) to \(\ell^*\), while the gate is idle. Because \(f\) increases in \(\ell\), the binding specialist row can switch only one way, from memory to slots. In this phase, load elasticity is \(-1/\varepsilon_S\) when slots bind and \(-(f/k)/\varepsilon_S\) when memory binds, so memory-bound depth compression is strictly slower than slot-bound compression.
- Phase III (\(\rho_2 \le \rho \le \rho_g\)): the specialist serves \(y(\ell^*)\) requests/s at \(\ell^*\) and the gate absorbs the remaining demand. The specialist's cap and rate are invariant to load (its share decays as \(\rho_2/\rho\)), and inside the elasticity band \(\ell^* = \bar\ell\) is pinned by hardware ratio \(\tilde\mu/b\), insensitive to local changes in load, quality curve, or delay cost \(c\) (which cancels from \(\varepsilon_\Delta > \varepsilon_S\)).
- Phase IV (\(\rho_g \le \rho \le \hat\rho\) and beyond): once the gate saturates at \(y_g\), the specialist absorbs the overflow \(\rho\Lambda - y_g\) by compressing its cap a second time from \(\ell^*\) down to \(\ell^{**}\). For \(\rho \ge \hat\rho\), the specialist holds at \(y(\ell^{**})\) and excess demand is declined, recovering T2.

(e) If \(\Delta_s \ge S\,d\Delta_s/dS\) at \(\ell_{\min}\), then \(\ell^{**} = \ell_{\min}\); when \(\ell_{\min} < \bar\ell\), the converse holds.

Batch-dependent balance cap and discrete menus. With batch-dependent decode rate \(r_s(N)\) and stall concurrency \(N_{\text{stall}}\), both rows bind simultaneously at \(\bar\ell\) with \(N = b_s\), so both \(S_b(\ell)\) and \(F_b(\ell)\) must be evaluated at the single common full-batch rate \(r_b = r_s(b_s)\). On a finite cap menu \(\{\ell_m\}\), \(f_b(\ell_m) = F_b(\ell_m) / S_b(\ell_m)\) uniquely brackets \(\tilde\mu_s / b_s\) on adjacent knots \((\ell_a, \ell_b)\) in \(x = \log_2(1 + \ell/512)\), giving the exact interior-kink interpolation for \(\bar\ell\), geometric elasticities \(\varepsilon_S, \varepsilon_F\), and the rate-adjusted upper band \(\varepsilon_F^{\text{eff}} = \varepsilon_S + e_s(b_s)(\varepsilon_F - \varepsilon_S)\) in `prediction` mode (and \(\varepsilon_F\) in `bound` mode). When empirical quality curves are S-shaped rather than concave in \(S\), the upper concave envelope (UCE) of \(\{(S(\ell_m), \Delta_s(\ell_m))\}\) identifies where optimal solutions mix non-adjacent caps; keeping all discrete caps in the LP remains exact even when \(\kappa_s > 0\) makes non-UCE points active through convex \(F(S)\).

### T4. Cascade share in four load phases (main, [proved](theory-proofs.md#t4-cascade-share-in-four-load-phases) for one class)

Take one class with fixed caps and three service actions: gate-only (\(\Delta_g, S_g\)), direct specialist (\(\Delta_{\text{dir}}, S_{\text{dir}}\)), and cascade (\(\Delta_{\text{cas}}, S_g, \pi S_{\text{cas}}\)), where all visits on a tier satisfy \(F/S \le \tilde\mu/b\) (only slots bind; if all satisfy \(F/S \ge \tilde\mu/b\), replace \(S, b\) by \(F, \tilde\mu\)). Write \(\Delta_{\text{ref}} = \Delta_{\text{cas}} - \Delta_g\) and \(y_g = b_g / S_g\). Assume (i) \(\Delta_{\text{dir}} > \Delta_{\text{cas}} > \Delta_g > 0\) and (ii) \(\Delta_{\text{ref}}/(\pi S_{\text{cas}}) > (\Delta_{\text{dir}} - \Delta_g)/S_{\text{dir}}\). Set \(\rho_1 = b/(\Lambda S_{\text{dir}})\), \(\rho_2 = b/(\Lambda \pi S_{\text{cas}})\), and \(\rho_g = y_g/\Lambda\) if \(y_g \ge \rho_2 \Lambda\) else \(\rho_1 + y_g(1 - \pi S_{\text{cas}}/S_{\text{dir}})/\Lambda\). Then across load:

- Phase I (\(\rho \le \rho_1\)): every request uses direct specialist service; cascade share is 0.
- Phase II (\(\rho_1 \le \rho \le \min(\rho_2, \rho_g)\)): cascade share rises strictly as \((S_{\text{dir}} - b/(\rho\Lambda))/(S_{\text{dir}} - \pi S_{\text{cas}})\) toward 1.
- Phase III (\(\rho_2 \le \rho \le \rho_g\), nonempty if \(y_g > \rho_2 \Lambda\)): cascades hold at \(\rho_2 \Lambda\), gate-only serves the rest, and cascade share decays as \(\rho_2/\rho\).
- Phase IV (\(\rho \ge \rho_g\)): the gate stays full. If (iii) \(\Delta_{\text{ref}}/(\pi S_{\text{cas}}) \ge \Delta_{\text{dir}}/S_{\text{dir}}\), cascade rate stays at \(\min(y_g, \rho_2 \Lambda)\) and share decays as \(1/\rho\). If (iii) fails, direct specialist service displaces cascades linearly to share 0 at \(\hat\rho = y_g/\Lambda + \rho_1\).

If (ii) fails while (i) holds, cascades are dominated and unused at every load. Unlike classical intuition of monotone referral collapse under congestion, optimal cascading is non-monotone: absent at low load, rising as the specialist saturates, and declining after gate saturation.

### Proposition 10. Multi-class load path and regime reversals (main, [proved](theory-proofs.md#proposition-10-multi-class-load-path))

Consider any finite menu with multiple classes, caps on both tiers, and cascades.

(a) Finitely many breakpoints \(0 = \rho^0 < \rho^1 < \dots < \rho^K = \hat\rho\) partition \([0, \infty)\) so that on each closed piece \([\rho^{k-1}, \rho^k]\) (and \([\rho^K, \infty)\)) one dual price vector \((\theta, \eta, \kappa)\) is optimal and an optimal basic primal solution is affine in \(\rho\), with constant active support and binding-row set on every open subinterval \((\rho^{k-1}, \rho^k)\).

(b) As load rises, average request price \(\sum_i \Lambda_i \theta_i\) is nonincreasing and total resource value \(\sum_j (\eta_j b_j + \kappa_j \tilde\mu_j)\) is nondecreasing. Whenever a single resource row carries the only positive price at two loads and \((S_i(\ell), F_i(\ell))\) are nondecreasing in \(\ell\), that price does not fall and each class's largest and smallest index-maximizing direct-service caps on that tier do not rise.

(c) While assigning each class an action maximizing \(\Delta_i(a)\) (and declining classes with \(\max_a \Delta_i(a) \le 0\)) satisfies all resource rows, it is optimal; this holds on \([0, \rho_1]\) for some \(\rho_1 > 0\).

(d) Let \(\tilde x\) be a basic optimal solution of the demand-free reduced specialist program (gate default, Lemma 3), and set \(\rho_2 = \max_i \sum_{a \in \mathcal A_s} \tilde x_{ia}/\Lambda_i\). On the closed interval \([\rho_2, \rho_g]\) (possibly empty) where extending \(\tilde x\) by gate-only service fits the gate's rows, that extension is optimal, specialist rates, caps, and cascades are load-invariant with at most two specialist pairs active, and \(\theta_i = \Delta_{ig}\) is optimal throughout.

(e) For \(\rho \ge \hat\rho\), T2(a) holds.

Outside these windows, exact two-class counterexamples in [theory-proofs.md](theory-proofs.md#what-does-not-extend) prove that one-class monotonicity breaks when the priced row switches: a class's long-cap share can fall and then rise again as load increases (displacing a high-memory class frees KV that the remaining class absorbs by lengthening its cap), and the binding specialist row can cycle from memory to slots and back to memory.

### T5. Moment hierarchy, square-root margins and heavy-tail cap restoration (supporting, [proved](theory-proofs.md#t5-moment-hierarchy-and-square-root-margin))

In the infinite-server Poisson benchmark with visit start rate \(n\lambda\) and independent profiles \((p, Z)\) on a tier:

(a) Running count \(N\) is Poisson with mean \(n\lambda S\); occupied KV memory \(K\) has mean \(E[K] = n\lambda F\) and variance \(\operatorname{Var}(K) = n\lambda F_2\). Slots depend on \(E[Z]\), mean KV depends on \(E[Z^2]\), and KV safety margins depend on \(E[Z^3]\).

(b) If each visit holds at most \(m_{\max}\) MiB and \(n\lambda F \le n\mu - z\sigma\sqrt{n}\) with \(\sigma^2 \ge \lambda F_2\), Bernstein's inequality for Poisson integrals gives \(P(K > n\mu) \le \exp\{-z^2 / (2 + 2 z m_{\max} / (3\sigma\sqrt{n}))\}\), with the analogous bound for slots (\(\sigma^2 = b, m_{\max} = 1\)).

(c) Relaxing bounded \(Z\) in A4, suppose uncapped reasoning length satisfies \(P(L > u) \sim C u^{-\alpha}\) with \(2 < \alpha < 3\). Then \(E[K] < \infty\) while \(\operatorname{Var}(K) = \infty\); the Poisson jump measure of \(K\) has tail index \(\alpha - 1 \in (1, 2)\), so centered memory fluctuations scale as \(n^{1/(\alpha-1)} \gg \sqrt{n}\) and no \(O(\sqrt{n})\) capacity margin controls overflow. Imposing any finite reasoning cap \(\ell < \infty\) restores finite \(F_2 = \Theta(\ell^{3-\alpha})\) and \(\sqrt{n}\) concentration.

## Online control policies and zero-ML information value

The fluid theory yields two lightweight \(O(1)\)-per-arrival controllers requiring zero neural RL training, paired with online hardware speed tracking and zero-ML observable prompt partitions.

### Online speed tracking (`RateTracker`)

Because A100 decode speeds vary by up to 40% across GPU runs ([allocator-physics.md](results/allocator-physics.md)), each online controller scrapes engine `/metrics` token counters over intervals \(\Delta t_k\) at mean running count \(\bar N_j \ge 1\) and updates an exponential moving average speed multiplier

\[
\psi_j(t_k) = (1 - \alpha_r)\,\psi_j(t_{k-1}) + \alpha_r\,\mathrm{clip}\!\left(\frac{\Delta C_j / \Delta t_k}{\bar N_j\,r_j^{\text{ref}}(\bar N_j)},\; 0.4,\; 2.5\right), \qquad \alpha_r = 1 - e^{-\Delta t_k / 15},
\]

setting live decode rate \(\hat r_j(N; t) = \psi_j(t)\,r_j^{\text{ref}}(N)\) and rescaling footprints \((\hat S, \hat F, \hat F_2)\) in \(O(1)\) time.

### Two-Price Index Policy (Propositions 6 and 11, Conjecture 7)

Given capacity margins \(b_j^z = \max(0, b_j - z\sqrt{b_j/n})\) and \(\tilde\mu_j^z = \max(0, \tilde\mu_j - z\sigma_j/\sqrt{n})\) (with \(\sigma_j^2\) bounding \(\sum x_{ia} F_{2,ij}(a)\), e.g., \(m_{\max} \tilde\mu_j\)), solve the four-resource-row fluid LP to obtain a basic optimal plan \(x^z\) (including basic decline rates \(x^z_{i,\text{decline}} = \rho\Lambda_i - \sum_{a \in \mathcal A_i} x^z_{ia}\)) and dual prices \((\eta, \kappa)\). For each class \(i\), let \(\mathcal S_i(x^z) = \{a \in \mathcal A_{i,0} : x^z_{ia} > 0\} \subseteq \arg\max_{a \in \mathcal A_{i,0}} \iota_i(a)\) be the primal support. Each arrival receives the unique action in \(\mathcal S_i(x^z)\) when \(|\mathcal S_i(x^z)| = 1\); for the at most \(\beta \le 4\) split classes with \(|\mathcal S_i(x^z)| \ge 2\) (which explicitly includes `decline` when \(\rho > \hat\rho\)), arrivals are routed to the action in \(\mathcal S_i(x^z)\) whose realized share lags furthest behind \(x^z_{ia}/(\rho\Lambda_i)\) (or randomized with those shares). The target proportions retain the planned decline share when active indices tie with decline. Their feasibility in the LP alone does not ensure a feasible placement on separate replicas.

- Proposition 6 ([proof](theory-proofs.md#proposition-6-margins-and-the-benchmark)). For \(\beta_n = \min(1,(z/\sqrt n)\max_j\max(b_j^{-1/2},\sigma_j/\tilde\mu_j))\), the margined LP earns at least \(n(1-\beta_n)V^*(\rho)\) at cluster scale. Under independent randomized splitting and noninterfering constant-rate service, T5(b) bounds the probability of exceeding each aggregate limit at a fixed time in the infinite-server benchmark. Coupling to an engine up to first overflow requires full pooling.
- Proposition 11 ([proof](theory-proofs.md#proposition-11-static-randomized-policy-with-logarithmic-margins)). Replace A2 by one common slot and memory pool per tier, use \(u_j=1\) and assume constant rates with no prefill interference. With \(z_n=\sqrt{12\log n}\), randomized splitting, \(\lceil\sqrt n\rceil\)-second admission windows, drain pauses and oldest-first recovery, \(nV^*(\rho)-W=O(\sqrt{n\log n})\). This policy and its pooled engine differ from the live configuration.
- [Conjecture 7](theory-proofs.md#conjecture-7-what-remains) concerns an \(O(\sqrt n)\) loss under continuous operation in the pooled model. The [counterexample under A2](theory-proofs.md#replica-packing-cuts-and-counterexample) excludes such a bound in general for separate replicas.

### Closed-Loop Dual-Resource Lyapunov Primal-Dual Policy (`PrimalDualPolicy`, Proposition 12)

The Two-Price Index Policy requires periodic LP re-solving and arrival-rate estimation \(\hat\rho \hat\Lambda_i\). To operate cleanly at finite \(n = 1\) (such as a live two-A100 cluster) and under unknown or non-stationary bursty arrivals \(\rho(t)\), we introduce a closed-loop virtual-work primal-dual controller grounded in Lyapunov drift-plus-penalty control (Stolyar 2005; Neely 2010).

Maintain four virtual resource-work queues: slot-work \(Q_{j,S}(t)\) [slot-seconds] and KV-work \(Q_{j,F}(t)\) [MiB-seconds] on each tier \(j \in \{g, s\}\), draining continuously at cluster capacities \(B_j = n b_j\) and \(\tilde M_j = n \tilde\mu_j\). Fix positive metric weights \(w_{j,S}, w_{j,F} > 0\) (in `PrimalDualPolicy`, \(w_{j,S} = \Delta_{\max}/\bar S_j^2\) and \(w_{j,F} = \Delta_{\max}/\bar F_j^2\) from characteristic visit footprints \((\bar S_j, \bar F_j)\), giving exact units \([\eta_j] = \text{value}/(\text{slot}\cdot\text{s})\) and \([\kappa_j] = \text{value}/(\text{MiB}\cdot\text{s})\), while \(w_{j,S} = 1/b_j^2, w_{j,F} = 1/\tilde\mu_j^2\) gives unweighted drain-time units) and per-replica penalty parameter \(v_n > 0\) (with cluster scale \(V_n = n v_n\)). Optional fluid warm-start prices \((\eta_j^0, \kappa_j^0)\) initialize \(Q_{j,S}(0) = \eta_j^0 V_n / w_{j,S}\) and \(Q_{j,F}(0) = \kappa_j^0 V_n / w_{j,F}\) so live prices can adapt both below and above \((\eta_j^0, \kappa_j^0)\). Between arrivals \(t_{k-1}\) and \(t_k\) (\(\Delta t_k = t_k - t_{k-1}\)):

\[
Q_{j,S}(t_k^-) = \max\!\big(Q_{j,S}^{\text{floor}}(t_k),\; Q_{j,S}(t_{k-1}^+) - n b_j \Delta t_k\big), \qquad Q_{j,F}(t_k^-) = \max\!\big(Q_{j,F}^{\text{floor}}(t_k),\; Q_{j,F}(t_{k-1}^+) - n \tilde\mu_j \Delta t_k\big),
\]

where optional physical floor \(Q_j^{\text{floor}}\) anchors virtual work to observed engine queue backlogs when \(N_j^{\text{wait}} > 0\). With target drain buffer \(w_0 \ge 0\), live shadow prices update in \(O(1)\) time:

\[
\eta_j(t_k) = \frac{w_{j,S}\,\big[Q_{j,S}(t_k^-) - n b_j w_0\big]_+}{n v_n}, \qquad \kappa_j(t_k) = \frac{w_{j,F}\,\big[Q_{j,F}(t_k^-) - n \tilde\mu_j w_0\big]_+}{n v_n}.
\]

Differentiating the T5(b) Bernstein safety-margined memory constraint \(\sum x F_j + (z_{\text{risk}}/\sqrt{n})\sqrt{\sum x F_{2,j}} \le \tilde\mu_j\) yields the exact third-moment KKT risk-adjusted footprint \(\hat F_{ij}^{\text{risk}}(a; t_k) = \hat F_{ij}(a; t_k) + \frac{z_{\text{risk}}}{2\sqrt{n}\,\hat\sigma_j}\,\hat F_{2,ij}(a; t_k)\) and index for \(a \in \mathcal A_{i,0}\) (with \(\iota_i(\text{decline}) \equiv 0\)):

\[
\iota_i(a; t_k) = \hat\Delta_i(a; t_k) - \sum_{j \in \{g, s\}} \Big[\eta_j(t_k)\,\hat S_{ij}(a; t_k) + \kappa_j(t_k)\,\hat F_{ij}^{\text{risk}}(a; t_k)\Big].
\]

Arrival \(k\) receives \(a_k \in \arg\max_{a \in \mathcal A_{i_k,0}} \iota_{i_k}(a; t_k)\), and its assigned footprints \((\hat S_{i_k j}(a_k), \hat F_{i_k j}^{\text{risk}}(a_k))\) are added to \((Q_{j,S}, Q_{j,F})\) (adding zero under `decline`).

Proposition 12 (Lyapunov drift-plus-penalty optimality, [proved](theory-proofs.md#proposition-12-closed-loop-dual-resource-lyapunov-primal-dual-policy)). Under independent stationary Poisson class streams (unknown \(\rho, \Lambda\)), exact fixed values and expected footprints, arbitrary positive metric weights \((w_{j,S}, w_{j,F})\), \(w_0 = 0\), \(Q^{\text{floor}} = 0\), and \(z_{\text{risk}} = 0\), the weighted quadratic Lyapunov function \(L(Q) = \frac{1}{2n}\sum_j \big(w_{j,S} Q_{j,S}^2 + w_{j,F} Q_{j,F}^2\big)\) satisfies the per-arrival drift-plus-penalty inequality \(E[\Delta L - v_n \Delta_{i_k}(a_k) \mid Q] \le -v_n V^*(\rho)/(\rho\Lambda_{\text{tot}}) + C_{\text{lyap}}/n\). Setting \(v_n = v_{\text{scale}} / \sqrt{n}\) (cluster denominator \(V_n = n v_n = v_{\text{scale}}\sqrt{n}\)) achieves simultaneously an \(O(\sqrt{n})\) long-run assigned fluid value gap against \(n V^*(\rho)\) and \(O(1/\sqrt{n})\)-second time-averaged virtual drain-time backlogs \(\tilde W_{j,S} = Q_{j,S}/(n b_j), \tilde W_{j,F} = Q_{j,F}/(n \tilde\mu_j)\) (corresponding to \(O(\sqrt{n})\) total virtual work across \(n\) replicas) without knowing \(\rho\) or \(\Lambda\).

The proof credits each assignment with \(\Delta_i(a)\) immediately. It does not measure when the request finishes or charge for actual queueing and rebuilds. It gives no guarantee for physical welfare \(W\), queue stability or deadline misses. The fitted speed tracker, positive risk surcharge and bursts lie outside this theorem.

### Estimation precision and zero-ML observable prompt partitions (Propositions 8 and 9)

Proposition 8 ([proved](theory-proofs.md#proposition-8-value-of-estimation-precision)). If arrival rates are known, footprint estimates lie within \(1 \pm \delta\) of truth, and net-value estimates lie within \(\omega\), scaling the estimated optimal plan by \(1 - \delta\) is feasible and achieves at least \(\frac{1-\delta}{1+\delta}V^* - 2\omega\rho\sum_i \Lambda_i\). Estimation precision matters only where it flips an index-maximizing action.

Proposition 9 ([proved](theory-proofs.md#proposition-9-value-of-length-information)). Refining a coarse class partition \(\mathcal P_c\) into \(\mathcal P_f\) satisfies \(V^*(\mathcal P_f) \ge V^*(\mathcal P_c)\), with equality if and only if at some optimal coarse dual prices \((\eta, \kappa)\), every action used for a coarse class (including decline when partially declined) maximizes the index for every subclass. A prompt predictor is simply a partition, and its operational worth is \(V^*(\mathcal P_f) - V^*(\mathcal P_c)\), not regression MSE.

To eliminate trained neural routers and answer reviewer requests for prediction-free baselines, we define four nested zero-ML observable partitions calibrated solely on development medians:

1. `blind` (\(\mathcal P_0\), 1 class `all`): completely prediction-free pool.
2. `geometry` (\(\mathcal P_1\), 6 classes): three deterministic \(O(1)\) regex text shapes (`io_spec`, `option_list`, `symbolic_stem`) crossed with `short` vs `long` split at development median `prompt_tokens` within shape, pricing both prompt KV footprint \(p\) and task structure with zero neural weights.
3. `domain` (\(\mathcal P_2\), 3 classes `math`, `mc`, `code`): oracle benchmark domain labels.
4. `domain_length` (\(\mathcal P_{2\times L}\), 6 classes): domain crossed with `short` vs `long` prompt length.

These satisfy exact refinements \(\mathcal P_0 \preceq \mathcal P_1\) and \(\mathcal P_0 \preceq \mathcal P_2 \preceq \mathcal P_{2\times L}\), so \(V^*(\mathcal P_f) - V^*(\mathcal P_c) \ge 0\) holds identically. Including discrete gate confidence thresholds \(\tau \in \{0.3, 0.5, 0.7\}\) on `low_decile_confidence` inside the cascade menu \((\ell_g, \ell_s, \tau)\) allows the dual-price controller to tighten endogenous gate self-triage automatically as congestion rises.

## Proposition 13. Deadline admission on one replica

Consider a separate decision at a synchronous decode boundary. The router observes exact token counts and remaining deadlines. It can insert one visit immediately or decline it. Each incumbent \(i\) has \(a_i\) resident tokens, at most \(d_i\ge1\) further output tokens, and \(D_i\) seconds left. The candidate has \(a_0\) prompt tokens, a serial prefill lasting \(P\ge0\) seconds and \(D_0\) seconds left. The replica has \(b\) slots and \(M\) usable KV pages of \(p_b\) tokens each. Each stream owns its pages, including its partially filled last page.

Prefill pauses all incumbents. Every decode step generates one token for each of \(N\) active streams in \(\tau_0+\tau_1N\) seconds, with \(\tau_0>0,\tau_1\ge0\). The replica reserves the pages needed for that step before releasing those of completing visits. There is no eviction, queueing or competing work. All streams may reach their caps together.

For a fixed prompt and prefill, the feasible positive integer output caps up to any given limit form a prefix \(\{1,\ldots,x^*\}\), empty when \(x^*=0\). A cap is feasible if every allowed output vector fits and all deadlines hold, including the incumbents' deadlines. The [proof and algorithm](theory-proofs.md#proposition-13-deadline-admission-on-one-replica) check the trajectory where every stream reaches its cap. Inserting \(x\) tokens delays incumbent \(i\) by \(P+\tau_1\min(x,d_i)\) on that trajectory. At each possible departure the solver checks simultaneous page demand. It can reuse pages that an earlier completion releases.

[The solver](../src/triage/deadline.py) returns \(x^*\) in \(O(m\log(m+1)+m r\log(r+1))\) arithmetic operations for \(m\) streams including the candidate and \(r=\min(m,p_b)\). The bound is independent of token horizon. For a reasoning cap \(\ell\) and answer window \(A_{\max}\), the serving request reserves \(x=\ell+\mathbf1\{\ell>0\}+A_{\max}\) output tokens. The extra token closes the reasoning block. The cap-zero and thinking templates can have different prompt lengths, so [the burst planner](../src/triage/dispatch.py) computes their cutoffs separately. Its greedy ordering by development-panel accuracy is a policy choice. The theorem guarantees feasibility under the model and says nothing about optimal accuracy, acceptance rate or future arrivals' value.

Rechecking each insertion against the current state preserves existing commitments. With conservative upper bounds on durations the test is sufficient. With fitted rates it is a prediction. HTTP dispatch does not reserve an atomic engine state, and host overhead, prefill overlap, step-time variation and competing arrivals can change actual completion times. Measure on-time correct answers across all arrivals, including declines and truncated answers as failures where no correct answer arrives.

## Positioning against prior literature

Every citation below has been verified against published proceedings or arXiv records. No prior work solves joint two-tier routing, reasoning-cap selection, and conditional cascading under coupled slot and growing-KV batching limits, nor derives the balance-cap pinning band, four-phase cascade dynamics, and closed-loop dual-resource Lyapunov controller.

| Stream and work | Core contribution | Delta relative to this paper |
|---|---|---|
| **LLM inference systems** | | |
| Yu et al. (OSDI 2022, Orca); Kwon et al. (SOSP 2023, vLLM/PagedAttention); Agrawal et al. (OSDI 2024, Sarathi-Serve) | Continuous batching, paged KV memory, chunked prefills | Single-model execution; no multi-tier routing, reasoning caps, or dual-price control |
| Patel et al. (ISCA 2024, Splitwise); Zhong et al. (OSDI 2024, DistServe); Qin et al. (arXiv:2407.00079, Mooncake) | Prefill/decode phase characterization and disaggregation | Single-model phase placement; orthogonal to tier routing, caps, and cascades |
| Agrawal et al. (MLSys 2024, Vidur) | Operator-profiled LLM cluster simulator (<9% error) | Empirical simulation tool; lacks analytical `E[Z^2]`/`E[Z^3]` phase laws and closed-loop control |
| Liu, Yu, Gao, & Zhang (arXiv:2609.26763, SARA) | Analytical queueing (`M/G/k_p`, `M/G/1`, birth-death) for disaggregated SLO provisioning | Fixed-model disaggregated provisioning; lacks multi-tier routing, caps, and cascades |
| **LLM queueing and OR scheduling** | | |
| Jaillet et al. (arXiv:2502.07115); Ao, Luo, Simchi-Levi, & Wang (arXiv:2504.11320); Li, Dai, Deng, & Peng (arXiv:2504.07347); Bari, Hegde, & de Veciana (arXiv:2508.01002) | Single-model KV-constrained batching (MC-SF, fluid WAIT, work-conserving throughput optimality, RAD/SLAI) | Single-model scheduling; lacks heterogeneous tiers, reasoning caps, balance-cap pinning, and cascades |
| Mitzenmacher & Shahout (Stochastic Systems 2025); Shahout et al. (ICLR 2025, TRAIL) | Queues-with-predictions agenda; embedding-based remaining-length SRPT on `M/G/1` | Single-model job ordering; Prop 9 answers their prediction-value agenda in multi-tier dual-limit serving |
| Nie, Si, & Zhou (ICML 2026, arXiv:2605.04595) | Second-moment KV stability conditions for one LLM engine | Exogenous output lengths; lacks cap optimization, balance-cap pinning, and cascades |
| Chen, Ye, & Zhou (arXiv:2607.03948) | Online LP bid-price routing across parallel decode workers with batch + KV constraints | Homogeneous model routing; lacks heterogeneous tiers, reasoning caps, cascades, and phase diagram |
| Miao et al. (arXiv:2611.34584, PARK) | Fluid shadow-price routing and KV prefix retention for multi-turn agents | Multi-turn prefix reuse; lacks reasoning-cap pinning, cascades, and `E[Z^3]` margins |
| Ozbas & Bastopcu (arXiv:2612.25546; arXiv:2601.10274) | Joint routing and reasoning-budget optimization on parallel `M/G/1` servers | Single-stream `M/G/1` with static routing; lacks continuous batching, growing KV (`E[Z^2]`, `E[Z^3]`), balance cap, and cascades |
| Guo, Jasin, & Lin (arXiv:2611.31001, CAAR) | Congestion-priced adaptive LLM cascades on FCFS/PS servers | Classification cascades without continuous batching, KV growth, reasoning caps, or four-phase load shape |
| Lee & Wong (arXiv:2609.00662, DR-Sparse) | Nonstationary sparse contextual routing under knapsack budgets | Static knapsack budgets; lacks queueing/batching dynamics and growing KV memory |
| **Model selection, cascades, bandits and systems control** | | |
| Crankshaw et al. (NSDI 2017, Clipper); Chen, Zaharia, & Zou (arXiv:2305.05176, FrugalGPT); Ong et al. (ICLR 2025, RouteLLM) | Bandit model selection and static cost-quality LLM routing/cascades | Ignore stochastic queueing congestion, continuous batching, and growing KV memory |
| Esfandiari, Hajiaghayi, Lucier, & Mitzenmacher (AAAI 2019); Namyar et al. (NSDI 2024, MetaOpt); Arun et al. (NSDI 2018 Copa, SIGCOMM 2021 CCAC, NSDI Syntra); Mirhosseini et al. (SoCC 2021 Parslo, ASPLOS/MICRO Q-Zilla) | Pandora's-box sequential search, adversarial heuristic auditing, minimax controller synthesis, microservice SLO allotment | Request-isolated inspection or fixed-footprint RPCs; lack dual slot–KV growing-memory physics and provable fluid-scaling bounds |
| **Foundational OR, Lyapunov control and service operations** | | |
| Mandelbaum & Stolyar (OR 2004); Stolyar (Queueing Systems 2005); Neely (2010) | Generalized `cμ`, Greedy Primal-Dual, and Lyapunov drift-plus-penalty control | Proposition 12 applies drift control to virtual slot and KV work. The proof assumes zero risk surcharge. |
| Levi & Radovanović (OR 2010); Balseiro, Ma, & Zhang (OR / arXiv:2308.13822); Reiman & Wang (2008); Jasin & Kumar (2012); Bumpensanti & Wang (2020) | LP-based reusable-resource control and re-solving | Constant per-job occupancy; our delta is linear-in-service KV growth requiring `E[Z^3]` margins and joint cap/cascade actions |
| Pang & Whitt (Queueing Systems 2010); Klüppelberg & Mikosch (Bernoulli 1995) | Infinite-server heavy-traffic limits and explosive Poisson shot noise | Mathematical foundation for T5's moment hierarchy and heavy-tail cap restoration |
| Shumsky & Pinker (MS 2003); Hopp, Iravani, & Yuen (MS 2007); Anand, Paç, & Veeraraghavan (MS 2011); Lee, Pinker, & Shumsky (MS 2012); Wang & Rachev (arXiv:2601.22295); Saketos et al. (arXiv:2610.15128) | Classical gatekeeper referrals, discretionary service depth, and congested human-expert deferral | Classical fixed-slot, warm-handoff, and monotone-collapse models; autoregressive KV growth and cold-prefill referrals overturn all three premises |
