# Proofs of the structural and control results

This note proves every theorem and proposition stated in [problem-formulation.md](problem-formulation.md) in the same notation and records what remains open in Conjecture 7.

## Conventions and three lemmas

Action values are measured net of the baseline decline value \(v_0\), so decline has net value zero and consumes zero resources, and the linear delay cost \(c\) is nonnegative. Under Assumption A4 (\(E[X(T)] = o(T)\)), the total number of requests decided (served or declined) by time \(T\) satisfies \(E[N_{\text{served}}(T) + N_{\text{declined}}(T)]/T \to n\rho\sum_i \Lambda_i\), because arrivals by \(T\) have mean \(n\rho(\sum_i\Lambda_i)T\) and undecided requests in the system at \(T\) number at most \(X(T)\). Shifting every completed request's reward and decline value by \(-v_0\) therefore shifts the long-run average objective \(W\) by the policy-invariant constant \(-n\rho(\sum_i\Lambda_i)v_0\) and leaves optimal policies unchanged.

Prompt length \(p\) may be random within class \(i\), so initial memory \(m_{0,j}(p) = m_{\text{fixed},j} + \gamma_j \beta_{\text{page},j}\lceil p/\beta_{\text{page},j}\rceil\) and prefill time \(t_{\text{pre},j}(p) = t_{0,j} + p/r_{\text{pre},j}\) are random variables jointly distributed with \((L, A, I, Q)\) given class \(i\). All footprint expectations \((S, F, F_2)\) are joint expectations over \((p, Z)\). Write \(\mathcal A_{i,0} = \mathcal A_i \cup \{\text{decline}\}\) for the augmented menu of class \(i\). Primal rates \(x_{ia}\) for \(a \in \mathcal A_i\) satisfy \(\sum_{a \in \mathcal A_i} x_{ia} \le \rho\Lambda_i\), and the implicit declined rate is \(x_{i,\text{decline}} = \rho\Lambda_i - \sum_{a \in \mathcal A_i} x_{ia} \ge 0\). Every service action \(a \in \mathcal A_i\) has strictly positive slot-time on at least one tier because \(t_{\text{pre},j}(p) + Z/r_j(1) > 0\). A constraint row binds when it holds with equality. Under A4, write \(Z_{\max}\), \(p_{\max}\), and \(Q_{\max}\) for the uniform bounds on \(Z\), \(p\), and \(|Q|\), \(\bar s = t_{0,\max} + p_{\max}/r_{\text{pre},\min} + Z_{\max}/r_{\min}\) for the longest visit without preemption, and \(m_{\max} = m_{\text{fixed},\max} + \gamma_{\max}(\beta_{\text{page},\max}\lceil p_{\max}/\beta_{\text{page},\max}\rceil + Z_{\max})\) for the largest KV footprint held by any visit. At dual prices \((\eta, \kappa)\), the index of action \(a \in \mathcal A_{i,0}\) is

\[
\iota_i(a) = \Delta_i(a) - \sum_{j \in \{g, s\}} \big[\eta_j S_{ij}(a) + \kappa_j F_{ij}(a)\big],
\]

with \(\iota_i(\text{decline}) \equiv 0\). Throughout this note, \(\tilde\mu_j = u_j \mu_j\) denotes effective memory capacity (with \(u_j = 1\) in T1).

Lemma 1 (prices). The dual of the fluid program minimizes \(\rho\sum_i \Lambda_i \theta_i + \sum_j (\eta_j b_j + \kappa_j \tilde\mu_j)\) over \(\theta, \eta, \kappa \ge 0\) subject to \(\theta_i \ge \iota_i(a)\) for every \(i \in \mathcal I\) and \(a \in \mathcal A_{i,0}\) (the constraint for decline is \(\theta_i \ge 0\)). For feasible rates and feasible prices the primal objective is at most the dual objective. Equality holds, and both are optimal, when every action \(a \in \mathcal A_{i,0}\) with \(x_{ia} > 0\) satisfies \(\iota_i(a) = \theta_i\) and every resource row with a positive price binds. These statements hold unchanged for an infinite menu when primal rates have finite support and dual feasibility holds for every action. With a finite menu, optimal prices exist and every optimal primal-dual pair satisfies these complementary slackness conditions.

Proof. For feasible \(x\) (with \(x_{i,\text{decline}} = \rho\Lambda_i - \sum_{a \in \mathcal A_i} x_{ia} \ge 0\)) and dual-feasible \((\theta, \eta, \kappa)\):

\[
\sum_{i} \sum_{a \in \mathcal A_{i,0}} x_{ia} \Delta_i(a) \le \sum_{i} \sum_{a \in \mathcal A_{i,0}} x_{ia}\Big(\theta_i + \sum_j \big[\eta_j S_{ij}(a) + \kappa_j F_{ij}(a)\big]\Big) \le \rho\sum_i \Lambda_i \theta_i + \sum_j (\eta_j b_j + \kappa_j \tilde\mu_j).
\]

The first inequality uses \(x_{ia} \ge 0\) and \(\iota_i(a) \le \theta_i\); the second uses \(\sum_{a \in \mathcal A_{i,0}} x_{ia} = \rho\Lambda_i\), the resource rows, and \(\eta, \kappa \ge 0\). Complementary slackness makes both inequalities equalities. For a finite menu the LP is feasible (\(x = 0\)) and bounded by the demand rows, so strong linear programming duality yields optimal prices attaining equality. ∎

Lemma 2 (start independence). Assume A1 and A3. The time at which a class-\(i\) request's first visit starts, and the action \(a \in \mathcal A_{i,0}\) assigned to it, are independent of the request's primitives \((p, L, A, I, Q)\) across tiers and caps. Let \(\mathcal S_{ia}(T)\) be the set of class-\(i\) requests whose first visit starts by time \(T\) under action \(a \in \mathcal A_i\). For every bounded function \(g\) of the primitives, \(E\big[\sum_{\mathcal S_{ia}(T)} g\big] = E|\mathcal S_{ia}(T)|\,E[g]\), with \(E[g]\) taken under the joint class-\(i\) distribution.

Proof. Replace one request's primitives by an independent copy from the same joint distribution while holding all other randomness fixed. Until the request's first visit starts it holds zero resources and its primitives are unobserved (A1), so the two sample paths coincide up to that time and A3 assigns the same start time and action in both. Hence the start time and action are almost surely functions of the other randomness alone, independent of the request's primitives. Summing over arrivals in order and using finite expected arrivals on \([0, T]\) gives the identity. ∎

Lemma 3 (gate default). Let \(\mathcal A_s\) be the set of actions with positive specialist slot-time, and call every other non-decline action gate-only. Let \(\Delta_{ig} = \max(0, \max_{a \notin \mathcal A_s \cup \{\text{decline}\}} \Delta_i(a))\). The reduced program at load \(\rho\) maximizes \(\sum_i \sum_{a \in \mathcal A_s} x_{ia}(\Delta_i(a) - \Delta_{ig})\) subject to \(\sum_{a \in \mathcal A_s} x_{ia} \le \rho\Lambda_i\) and the specialist's two resource rows, with optimal value \(\tilde V(\rho)\). Then \(V^*(\rho) \le \rho\sum_i \Lambda_i \Delta_{ig} + \tilde V(\rho)\). If \(\tilde x\) is optimal in the reduced program and its extension (sending the remaining rate \(\rho\Lambda_i - \sum_{a \in \mathcal A_s} \tilde x_{ia}\) of each class with \(\Delta_{ig} > 0\) to a best gate-only action) satisfies both gate rows, then the extension is optimal in the full program and equality holds.

Proof. For any feasible \(x\) in the full program, gate-only actions earn at most \(\Delta_{ig} \ge 0\), so \(\sum_{a \in \mathcal A_i} x_{ia}\Delta_i(a) \le \sum_{a \in \mathcal A_s} x_{ia}(\Delta_i(a) - \Delta_{ig}) + \rho\Lambda_i \Delta_{ig}\). Restricting \(x\) to \(\mathcal A_s\) is feasible in the reduced program because gate-only actions use zero specialist resources, proving the bound. The feasible extension attains it. ∎

## T1. Fluid upper bound

Statement. Assume A1 to A4 and an empty initial state. On every replica \(m \in \{1, \dots, n\}\) of tier \(j \in \{g, s\}\), let running visits decompose as \(N_{jm}(t) = N_{jm}^{\text{pre}}(t) + N_{jm}^{\text{dec}}(t) \le b_j\), where \(N_{jm}^{\text{pre}}(t)\) are executing prefill/setup and \(N_{jm}^{\text{dec}}(t)\) are decoding at common per-stream rate \(r_j(N_{jm}(t))\). By A2, \(r_j(N)\) is nonincreasing and \(g_j(N) = N r_j(N)\) is nondecreasing on \(\{1, \dots, b_j\}\). Define \(V^*_{\text{bound}}(\rho)\) using full physical pools \(\mu_j\), slot-row footprints \(S_{ij}^{(b)}(a)\) evaluated at \(r_j(b_j)\) with \(N_{\text{stall}} = 1\), and memory-row footprints \(F_{ij}^{(1)}(a)\) and delay floors \(S_{ij}^{(1)}(a)\) evaluated at \(r_j(1)\) with \(N_{\text{stall}} = 1\). Then for every finite \(n \ge 1\) and every admissible policy, \(W \le n V^*_{\text{bound}}(\rho)\).

Proof. Step 1, single-visit floors. Consider a completed visit on tier \(j\) with prompt \(p\) and decoded tokens \(Z\). It occupies one slot during prefill/setup for at least \(t_{\text{pre},j}(p)\) seconds while holding at least \(m_{0,j}(p)\) MiB. During decode, each token is decoded exactly once (preemptions release slot and memory and subsequent rebuilds restore retained tokens via prefill without re-decoding). At any instant \(t\) while the visit decodes on replica \(m\), its instantaneous token rate is \(r_j(N_{jm}(t)) \le r_j(1)\). Therefore:

- Its total decode duration is at least \(Z / r_j(1)\), so its total sojourn time on tier \(j\) is at least \(s_j^{(1)} = t_{\text{pre},j}(p) + Z / r_j(1)\).
- Integrating instantaneous memory \(m_{0,j}(p) + \gamma_j u(t)\) over its running intervals via the substitution \(dt = du / r_j(N_{jm}(t)) \ge du / r_j(1)\) yields a memory-time area of at least
\[
\phi_j^{(1)} = m_{0,j}(p)\,t_{\text{pre},j}(p) + \frac{m_{0,j}(p) Z + \gamma_j Z^2 / 2}{r_j(1)}.
\]
- For the slot row, weight each instant \(t\) on replica \(m\) by the normalized token-rate activity \(A_{jm}(t) = N_{jm}^{\text{pre}}(t) + N_{jm}^{\text{dec}}(t)\frac{r_j(N_{jm}(t))}{r_j(b_j)}\). Because \(r_j(N) \ge r_j(b_j)\) for \(1 \le N \le b_j\) and \(g_j(N) = N r_j(N)\) is nondecreasing,
\[
A_{jm}(t) \le N_{jm}(t)\frac{r_j(N_{jm}(t))}{r_j(b_j)} = \frac{g_j(N_{jm}(t))}{r_j(b_j)} \le \frac{g_j(b_j)}{r_j(b_j)} = b_j.
\]
(If prefill time-shares the GPU step clock and stalls co-resident decode streams during prefill, decode output during prefill drops to zero while \(N_{jm}^{\text{pre}}(t) \le b_j\), so \(A_{jm}(t) \le b_j\) holds even more strictly.) Each completed visit contributes at least \(t_{\text{pre},j}(p)\) to \(\int_0^T N_{jm}^{\text{pre}}(t)\,dt\) and exactly \(Z / r_j(b_j)\) to \(\int_0^T N_{jm}^{\text{dec}}(t)\frac{r_j(N_{jm}(t))}{r_j(b_j)}\,dt\), so its total weighted slot contribution is at least \(s_j^{(b)} = t_{\text{pre},j}(p) + Z / r_j(b_j)\).

Step 2, sample-path area conservation across \(n\) replicas. For each request, sum \(s_j^{(b)}\), \(s_j^{(1)}\), and \(\phi_j^{(1)}\) over its visits on tier \(j\) (including visits completing after \(T\)). Let \(\mathcal S(T) = \bigcup_{i, a \in \mathcal A_i} \mathcal S_{ia}(T)\). Every request in \(\mathcal S(T)\) completed by \(T\) lies inside \([0, T]\); every request in \(\mathcal S(T)\) still incomplete at \(T\) belongs to \(X(T)\) and has at most two visits, each bounded in floors by \(\bar s\) and \(m_{\max}\bar s\) (and \(s_j^{(b)} \le \bar s\)). Summing \(A_{jm}(t) \le b_j\) and \(K_{jm}(t) \le \mu_j\) over \(m = 1, \dots, n\) and integrating over \([0, T]\) gives

\[
\sum_{\mathcal S(T)} s_j^{(b)} \le n b_j T + 2\bar s X(T), \qquad \sum_{\mathcal S(T)} \phi_j^{(1)} \le n \mu_j T + 2 m_{\max}\bar s X(T).
\]

Because a request's visits execute sequentially while it resides in the system, its sojourn time is at least \(\sum_j s_j^{(1)}\), giving \(\sum_{\mathcal S(T)} \sum_j s_j^{(1)} \le \int_0^T X(t)\,dt + 2\bar s X(T)\).

Step 3, value inequality. Every request completed by \(T\) lies in \(\mathcal S(T)\), and every request in \(\mathcal S(T)\) incomplete at \(T\) lies in \(X(T)\). With \(|Q| \le Q_{\max}\),

\[
\text{quality completed by } T - c\int_0^T X(t)\,dt \le \sum_{\mathcal S(T)} \Big(Q - c\sum_j s_j^{(1)}\Big) + (Q_{\max} + 2 c\bar s) X(T).
\]

Step 4, expectations and scaling. Define \(x^T_{ia} = E|\mathcal S_{ia}(T)| / (nT)\). Class-\(i\) arrivals by \(T\) have mean \(n\rho\Lambda_i T\), so \(\sum_{a \in \mathcal A_i} x^T_{ia} \le \rho\Lambda_i\). Applying Lemma 2 to the bounded primitives \(Q - c\sum_j s_j^{(1)}\), \(s_j^{(b)}\), and \(\phi_j^{(1)}\) yields

\[
\sum_{i,a} x^T_{ia} S_{ij}^{(b)}(a) \le b_j + \epsilon_T, \qquad \sum_{i,a} x^T_{ia} F_{ij}^{(1)}(a) \le \mu_j + \epsilon_T, \qquad \frac{E[\text{value by } T]}{T} \le n \sum_{i,a} x^T_{ia} \Delta_i^{(1)}(a) + \epsilon'_T,
\]

with \(\epsilon_T = 2\max(1, m_{\max})\bar s E[X(T)]/(nT) \to 0\) and \(\epsilon'_T = (Q_{\max} + 2c\bar s)E[X(T)]/T \to 0\) by A4. Setting \(\beta_T = \epsilon_T \max_j \max(1/b_j, 1/\mu_j)\), the scaled rates \(x^T / (1 + \beta_T)\) are feasible in the `bound` fluid LP, so \(\sum_{i,a} x^T_{ia}\Delta_i^{(1)}(a) \le (1 + \beta_T) V^*_{\text{bound}}(\rho)\). Letting \(T \to \infty\) proves \(W \le n V^*_{\text{bound}}(\rho)\). ∎

## T2. Saturation invariance

Let \(P_\infty\) be the fluid program without its demand rows. Every service action \(a \in \mathcal A_i\) has positive slot-time on some tier, so \(P_\infty\) is bounded and admits a basic optimal solution \(x^\infty\). Set \(\hat\rho = \max_i \sum_{a \in \mathcal A_i} x^\infty_{ia} / \Lambda_i\).

Proof of (a). For \(\rho \ge \hat\rho\), \(\sum_{a \in \mathcal A_i} x^\infty_{ia} \le \hat\rho \Lambda_i \le \rho \Lambda_i\), so \(x^\infty\) is feasible at load \(\rho\). Every feasible solution at load \(\rho\) is feasible in \(P_\infty\). Therefore \(V^*(\rho) \le \text{value}(x^\infty) \le V^*(\rho)\), establishing \(V^*(\rho) = V^*(\hat\rho)\) and optimality of \(x^\infty\) for all \(\rho \ge \hat\rho\). Every optimal solution at \(\rho \ge \hat\rho\) is optimal in \(P_\infty\), so its rates are bounded independently of \(\rho\) and served shares decay as \(O(1/\rho)\). For \(\rho > \hat\rho\), every class has \(x^\infty_{i,\text{decline}} > 0\); by Lemma 1, every optimal dual solution satisfies \(\theta_i = \iota_i(\text{decline}) = 0\), so every active service action has \(\iota_i(a) = 0\). ∎

Proof of (b). By Lemma 1, \(V^*(\rho)\) equals the minimum of \(\rho\sum_i \Lambda_i \theta_i + \sum_j (\eta_j b_j + \kappa_j \tilde\mu_j)\) over the load-independent dual polyhedron in the nonnegative orthant. The minimum is attained at one of finitely many extreme points, each defining an affine function of \(\rho\) with nonnegative slope \(\sum_i \Lambda_i \theta_i\). The pointwise minimum of finitely many nondecreasing affine functions is concave, nondecreasing, and piecewise linear. ∎

Proof of (c). Immediate from Lemma 1 on the augmented menu \(\mathcal A_{i,0}\): any optimal \(x\) assigns positive rate only to actions \(a \in \mathcal A_{i,0}\) attaining \(\iota_i(a) = \theta_i = \max_{a' \in \mathcal A_{i,0}} \iota_i(a')\). ∎

Proof of the corollary. Write the demand rows as equalities over \(\mathcal A_{i,0}\) (with explicit \(x_{i,\text{decline}} \ge 0\)) and add four resource slacks. The system has \(|\mathcal I| + 4\) rows. In any basic feasible solution with \(\beta\) binding resource rows, \(4 - \beta\) slacks are positive and each class has at least one positive variable (since \(\rho\Lambda_i > 0\)), leaving at most \(\beta\) extra positive variables beyond one per class. Hence at most \(\beta\) classes have \(|\{a \in \mathcal A_{i,0} : x_{ia} > 0\}| \ge 2\). In \(P_\infty\) there are only four rows, so a basic optimal \(x^\infty\) has at most \(\beta\) positive service rates. ∎

## T3. Kink pinning and four load phases of the cap

Setting. One class has arrival rate \(n\rho\Lambda\). The gate offers one action with \(\Delta_g > 0\) and capacity \(y_g = \min(b_g/S_g, \tilde\mu_g/F_g)\). The specialist offers direct service at caps \(\ell \in [\ell_{\min}, \ell_{\max}]\) (\(\ell_{\min} \ge 0\)) with net value \(\Delta_s(\ell)\), slots \(b = b_s\), and effective memory \(\tilde\mu = \tilde\mu_s\), with no cascades and constant specialist rate \(r\). Assume:

- (H1) \(p\), \(A\), and \(L\) are mutually independent, \(L\) has no atoms on \([\ell_{\min}, \ell_{\max}]\), and \(P(L > \ell_{\max}) > 0\).
- (H2) \(k(\ell) = E[m_{0,s}(p)] + \gamma_s(\ell + E[A]) > f(\ell)\) on \([\ell_{\min}, \ell_{\max}]\).
- (H3) \(\Delta_s\) is differentiable on \([\ell_{\min}, \ell_{\max}]\).
- (H4) For parts (c)–(e), \(\Delta_s\) is strictly concave as a function of \(S\).

Define the balance cap \(\bar\ell\) by \(f(\bar\ell) = \tilde\mu/b\) (setting \(\bar\ell = \ell_{\min}\) if \(f > \tilde\mu/b\) everywhere and \(\bar\ell = \ell_{\max}\) if \(f < \tilde\mu/b\) everywhere).

### Derivatives and the kink

Proof of (a). Since \(E[\min(L, \ell)] = \int_0^\ell P(L > u)\,du\) and \(E[\min(L, \ell)^2] = \int_0^\ell 2u P(L > u)\,du\) have continuous integrands under (H1), differentiating gives \(S'(\ell) = P(L > \ell)/r\) and, using mutual independence of \(p, A, L\) in \(E[m_{0,s}(p) Z + \gamma_s Z^2/2]\), \(F'(\ell) = \big(E[m_{0,s}(p)] + \gamma_s(\ell + E[A])\big) P(L > \ell)/r = k(\ell) S'(\ell)\). Hence \(\varepsilon_F = \ell F'/F = \varepsilon_S k/f\) and \(f'(\ell) = (F'S - FS')/S^2 = S'(k - f)/S > 0\) under (H1)–(H2). ∎

Proof of (b). Suppose \(\bar\ell \in (\ell_{\min}, \ell_{\max})\) with \(\bar\ell > 0\) and \(\Delta_s(\bar\ell) > v\). Left of \(\bar\ell\), \(\Phi_v = (\Delta_s - v)b/S\), so the left derivative of \(\log \Phi_v\) at \(\bar\ell\) is \((\varepsilon_\Delta - \varepsilon_S)/\bar\ell\). Right of \(\bar\ell\), \(\Phi_v = (\Delta_s - v)\tilde\mu/F\), giving right derivative \((\varepsilon_\Delta - \varepsilon_F)/\bar\ell\). If \(\varepsilon_S < \varepsilon_\Delta < \varepsilon_F\), the left derivative is strictly positive and the right strictly negative, so \(\bar\ell\) is a strict local maximum; outside \([\varepsilon_S, \varepsilon_F]\), both one-sided derivatives share the same strict sign, precluding a local maximum. At \(\bar\ell\), \(f(\bar\ell) = \tilde\mu/b\), so \(\varepsilon_F - \varepsilon_S = \varepsilon_S(k(\bar\ell) b/\tilde\mu - 1)\), which is positive iff \(P(L > \bar\ell) > 0\) and \(k(\bar\ell) > \tilde\mu/b\). If \(\gamma_s = 0\), then \(f \equiv E[m_{0,s}(p)] = k\) and \(\varepsilon_F = \varepsilon_S\), so the band is empty. ∎

### The saturated specialist

Fix \(v < \Delta_s(\ell_u)\), where \(\ell_u\) is the unique maximizer of \(\Delta_s\) under (H4). Write \(s = S(\ell)\), \(d(s) = \Delta_s(\ell) - v\), and \(\phi(s) = F(\ell)\). By (H4), \(d\) is strictly concave; by (a) and (H2), \(\phi'(s) = k(\ell)\) strictly increases in \(s\), so \(\phi\) is strictly convex and \(\phi/s = f\) is strictly increasing. Let \(P_v = \{\ell : d(S(\ell)) > 0\}\), and let \(\ell_S, \ell_F\) maximize \(d/s\) and \(d/\phi\).

Lemma 4. (i) Both \(d/s\) and \(d/\phi\) are strictly quasi-concave on \(P_v\), have unique maximizers \(\ell_F \le \ell_S\), and any stationary point in \(P_v\) is the global maximizer. (ii) \(\Phi_v\) has unique maximizer \(\ell(v) = \operatorname{median}(\ell_F, \bar\ell, \ell_S)\). (iii) Define \((\eta_v, \kappa_v)\): if \(\ell_S \le \bar\ell\), set \(\eta_v = (\Delta_s - v)/S\) at \(\ell_S\) and \(\kappa_v = 0\); if \(\ell_F \ge \bar\ell\), set \(\eta_v = 0\) and \(\kappa_v = (\Delta_s - v)/F\) at \(\ell_F\); if \(\ell_F < \bar\ell < \ell_S\), set \(\eta_v = w(\Delta_s - v)/S\) and \(\kappa_v = (1 - w)(\Delta_s - v)/F\) at \(\bar\ell\) with \(w = (\varepsilon_F - \varepsilon_\Delta)/(\varepsilon_F - \varepsilon_S)\). Then \(\eta_v S(\ell) + \kappa_v F(\ell) \ge \Delta_s(\ell) - v\) for all \(\ell\) with equality at \(\ell(v)\), running \(\ell(v)\) at rate \(y(\ell(v))\) fills every priced specialist row, and \(\eta_v b + \kappa_v \tilde\mu = \Phi_v(\ell(v))\). (iv) \(\ell(v) \le \ell_u\), \(\ell(v)\) is continuous and nondecreasing in \(v\), and \(\ell(v) \to \ell_u\) as \(v \uparrow \Delta_s(\ell_u)\).

Proof. (i) For \(t > 0\), \(d - ts\) and \(d - t\phi\) are strictly concave, giving strict quasi-concavity of \(d/s\) and \(d/\phi\), unique maximizers in \(P_v\), and sufficiency of stationarity. Since \(d/\phi = (d/s)/f\) and \(f\) strictly increases while \(d/s\) is nonincreasing right of \(\ell_S\), \(\ell_F \le \ell_S\).
(ii) On \(P_v\), \(\Phi_v = \min(b\,d/s, \tilde\mu\,d/\phi)\) is strictly quasi-concave with a unique maximizer; checking the three orderings of \(\bar\ell\) relative to \([\ell_F, \ell_S]\) yields \(\operatorname{median}(\ell_F, \bar\ell, \ell_S)\).
(iii) When \(\ell_S \le \bar\ell\) or \(\ell_F \ge \bar\ell\), dual feasibility is optimality of \(\ell_S\) or \(\ell_F\). When \(\ell_F < \bar\ell < \ell_S\), \(\bar\ell\) is interior and positive; setting \(\kappa_v = (d' - d/\bar S)/(k - f) > 0\) and \(\eta_v = d/\bar S - \kappa_v f > 0\) makes the convex function \(\eta_v s + \kappa_v \phi(s) - d(s)\) vanish with zero derivative at \(\bar S = S(\bar\ell)\), hence nonnegative everywhere. Rewriting via \(\varepsilon_\Delta/\varepsilon_S = \bar S d'/d\) and \(\varepsilon_F/\varepsilon_S = k/f\) yields the \(w\) formula.
(iv) For \(\ell > \ell_u\), \(\Delta_s(\ell) < \Delta_s(\ell_u)\) and \(y(\ell) \le y(\ell_u)\), so \(\ell(v) \le \ell_u\). For \(v < v'\) and \(\ell < \ell(v)\) with \(\Delta_s(\ell) > v'\), \(\Phi_{v'}(\ell) = \Phi_v(\ell)\frac{\Delta_s(\ell)-v'}{\Delta_s(\ell)-v} < \Phi_v(\ell(v))\frac{\Delta_s(\ell(v))-v'}{\Delta_s(\ell(v))-v} = \Phi_{v'}(\ell(v))\), proving \(\ell(v') \ge \ell(v)\). Continuity follows from Berge's maximum theorem and uniqueness; \(P_v \downarrow \{\ell_u\}\) as \(v \uparrow \Delta_s(\ell_u)\). ∎

Proof of (c). By Lemma 4(iii) and Lemma 1, the single cap \(\ell(v)\) at rate \(y(\ell(v))\) solves the saturated specialist LP over all finite cap mixes. When \(\bar\ell \in (\ell_{\min}, \ell_{\max})\), \(\bar\ell > 0\), and \(\Delta_s(\bar\ell) > v\), strict quasi-concavity gives \(\bar\ell \le \ell_S \iff \varepsilon_\Delta \ge \varepsilon_S\) and \(\ell_F \le \bar\ell \iff \varepsilon_\Delta \le \varepsilon_F\), so \(\ell(v) = \bar\ell \iff \varepsilon_S \le \varepsilon_\Delta \le \varepsilon_F\). ∎

Finite menu and UCE. On a finite cap menu under (H4), strict convexity of \(g(s) = \eta s + \kappa \phi(s) - d(s)\) prevents two non-adjacent caps from both having \(g = 0\) while an intervening menu cap satisfies \(g \ge 0\). Thus at most two adjacent caps are mixed. When empirical \(\Delta_s\) is non-concave in \(S\) (e.g., S-shaped), the upper concave envelope of \(\{(S(\ell_m), \Delta_s(\ell_m))\}\) identifies where optimal slot-bound mixes skip interior caps; when \(\kappa > 0\), convexity of \(\phi(s)\) can still make points below the UCE optimal, so the LP retains the full menu.

### Four load phases and shortest cap

Proof of (d). Under (H1)–(H4) and \(\Delta_s(\ell_u) > \Delta_g\), Lemma 4(iv) gives \(\ell^{**} \le \ell^* \le \ell_u\) and \(\rho_1 \le \rho_2 \le \rho_g \le \hat\rho\). Let the gate's unit resource price vector be \((\eta_g^1, \kappa_g^1) = (1/S_g, 0)\) if \(b_g/S_g \le \tilde\mu_g/F_g\) and \((0, 1/F_g)\) otherwise. In each phase, primal feasibility and Lemma 1 complementary slackness hold with the following dual certificates (using Lemma 4(iii) for specialist dual feasibility):

- Phase I (\(\rho \le \rho_1\)): specialist serves \(\rho\Lambda\) at \(\ell_u\); \(\theta = \Delta_s(\ell_u)\), all resource prices zero.
- Phase II (\(\rho_1 \le \rho \le \rho_2\)): specialist serves \(\rho\Lambda\) at \(\ell_\rho\) solving \(y(\ell_\rho) = \rho\Lambda\); pick \(\theta \in [\Delta_g, \Delta_s(\ell_u)]\) with \(\ell(\theta) = \ell_\rho\), specialist prices \((\eta_\theta, \kappa_\theta)\), gate prices zero. Since \(\ell_\rho\) falls monotonically and \(f\) increases strictly, the binding specialist row can switch only from memory (\(\ell_\rho > \bar\ell\)) to slots (\(\ell_\rho < \bar\ell\)). Differentiating \(y(\ell_\rho) = \rho\Lambda\) gives load elasticity \(-1/\varepsilon_S\) when slots bind and \(-1/\varepsilon_F = -(f/k)/\varepsilon_S\) when memory binds, strictly smaller in magnitude because \(f < k\).
- Phase III (\(\rho_2 \le \rho \le \rho_g\)): specialist serves \(y(\ell^*) = \rho_2\Lambda\) at \(\ell^*\), gate serves \((\rho - \rho_2)\Lambda \le y_g\); \(\theta = \Delta_g\), specialist prices \((\eta_{\Delta_g}, \kappa_{\Delta_g})\), gate prices zero.
- Phase IV (\(\rho_g \le \rho \le \hat\rho\)): gate serves \(y_g\), specialist serves \(\rho\Lambda - y_g\) at \(\ell_O\) solving \(y(\ell_O) = \rho\Lambda - y_g\); pick \(\theta \in [0, \Delta_g]\) with \(\ell(\theta) = \ell_O\), specialist prices \((\eta_\theta, \kappa_\theta)\), gate prices \((\Delta_g - \theta)(\eta_g^1, \kappa_g^1)\). For \(\rho \ge \hat\rho\), gate serves \(y_g\), specialist serves \(y(\ell^{**})\) at \(\ell^{**}\), excess demand is declined, with \(\theta = 0\), specialist prices \((\eta_0, \kappa_0)\), and gate prices \(\Delta_g(\eta_g^1, \kappa_g^1)\). ∎

Proof of (e). With \(v = 0\), let \(N(s) = s d'(s) - d(s)\). Concavity of \(d\) implies \(N(s_2) - N(s_1) \le s_1(d'(s_2) - d'(s_1)) \le 0\) for \(s_1 < s_2\), so \(N\) is nonincreasing. If \(N(S(\ell_{\min})) \le 0\), then \(d/s\) and \(d/\phi = (d/s)/f\) are both nonincreasing on \(P_0\), forcing \(\ell^{**} = \ell_{\min}\). Conversely, if \(\ell_{\min} < \bar\ell\) and \(\ell^{**} = \ell_{\min}\), then \(\Phi_0 = b\,d/s\) right of \(\ell_{\min}\) has nonpositive right derivative, giving \(N(S(\ell_{\min})) \le 0\). ∎

## T4. Cascade share in four load phases

When every visit on each tier satisfies \(F/S \le \tilde\mu/b\), the memory rows are redundant and the LP has three service rates \((x_G, x_D, x_C)\) subject to \(x_G + x_D + x_C \le \rho\Lambda\), \(S_g(x_G + x_C) \le b_g\), and \(S_{\text{dir}} x_D + \pi S_{\text{cas}} x_C \le b\). (If \(F/S \ge \tilde\mu/b\) everywhere, substitute \(F, \tilde\mu\) for \(S, b\).) Let \(p = \eta_g S_g\) and \(q = \eta_s\). By (i) and (ii), \(\pi S_{\text{cas}} < S_{\text{dir}}\) and \(\rho_1 < \rho_2\). Primal feasibility and Lemma 1 complementary slackness are verified directly in each row below (with remaining demand declined in Phase IV):

| Phase and load range | \(x_G\) | \(x_D\) | \(x_C\) | \(\theta\) | \(p\) | \(q\) |
|---|---|---|---|---|---|---|
| I, \(\rho \le \rho_1\) | \(0\) | \(\rho\Lambda\) | \(0\) | \(\Delta_{\text{dir}}\) | \(0\) | \(0\) |
| II, \(\rho_1 \le \rho \le \min(\rho_2, \rho_g)\) | \(0\) | \(\rho\Lambda - x_C\) | \(\frac{S_{\text{dir}}\rho\Lambda - b}{S_{\text{dir}} - \pi S_{\text{cas}}}\) | \(\Delta_{\text{dir}} - q S_{\text{dir}}\) | \(0\) | \(\frac{\Delta_{\text{dir}} - \Delta_{\text{cas}}}{S_{\text{dir}} - \pi S_{\text{cas}}}\) |
| III, \(\rho_2 \le \rho \le \rho_g\) | \((\rho - \rho_2)\Lambda\) | \(0\) | \(\rho_2\Lambda\) | \(\Delta_g\) | \(0\) | \(\frac{\Delta_{\text{ref}}}{\pi S_{\text{cas}}}\) |
| IV, \(\rho \ge \rho_g\), (iii) holds, \(y_g \ge \rho_2\Lambda\) | \(y_g - \rho_2\Lambda\) | \(0\) | \(\rho_2\Lambda\) | \(0\) | \(\Delta_g\) | \(\frac{\Delta_{\text{ref}}}{\pi S_{\text{cas}}}\) |
| IV, \(\rho \ge \rho_g\), (iii) holds, \(y_g < \rho_2\Lambda\) | \(0\) | \(\rho_g\Lambda - y_g\) | \(y_g\) | \(0\) | \(\Delta_{\text{cas}} - \frac{\pi S_{\text{cas}}\Delta_{\text{dir}}}{S_{\text{dir}}}\) | \(\frac{\Delta_{\text{dir}}}{S_{\text{dir}}}\) |
| IV, \(\rho_g \le \rho \le \hat\rho\), (iii) fails | \(y_g - x_C\) | \(\rho\Lambda - y_g\) | \(\frac{b - S_{\text{dir}}(\rho\Lambda - y_g)}{\pi S_{\text{cas}}}\) | \(\Delta_{\text{dir}} - q S_{\text{dir}}\) | \(\Delta_g - \theta\) | \(\frac{\Delta_{\text{ref}}}{\pi S_{\text{cas}}}\) |
| IV, \(\rho \ge \hat\rho\), (iii) fails | \(y_g\) | \(\rho_1\Lambda\) | \(0\) | \(0\) | \(\Delta_g\) | \(\frac{\Delta_{\text{dir}}}{S_{\text{dir}}}\) |

Proof. In every row, conditions (i)–(iii) ensure nonnegative primal rates, nonnegative dual prices, exact equality on priced resource rows, and dual feasibility \(\iota(a) \le \theta\) with equality on active actions. If (ii) fails while (i) holds, replacing a unit cascade rate by direct service (when \(\pi S_{\text{cas}} \ge S_{\text{dir}}\)) or by \(\pi S_{\text{cas}}/S_{\text{dir}}\) direct plus \(1 - \pi S_{\text{cas}}/S_{\text{dir}}\) gate-only (when \(\pi S_{\text{cas}} < S_{\text{dir}}\)) preserves demand and specialist usage, uses no more gate capacity, and earns at least \(\Delta_{\text{cas}}\), so an optimal solution with \(x_C = 0\) exists at every load. ∎

## Proposition 10. Multi-class load path

Proof of (a). Writing the LP in standard form with explicit decline variables and four resource slacks, the constraint matrix has full row rank and right-hand side \((\rho\Lambda, b, \tilde\mu)\) affine in \(\rho\). Each dual-feasible simplex basis \(B\) yields an affine basic primal solution \(B^{-1}(\rho\Lambda, b, \tilde\mu)\) feasible on a closed interval of loads cut out by finitely many affine inequalities, with load-independent dual prices \(c_B B^{-1}\). Because the LP is feasible and bounded for all \(\rho \ge 0\), finitely many such closed basis intervals cover \([0, \infty)\). Taking their endpoints plus any interior roots where an affine basic variable or slack hits zero yields \(0 = \rho^0 < \rho^1 < \dots < \rho^K = \hat\rho\) such that on each closed interval \([\rho^{k-1}, \rho^k]\) one dual price vector and affine primal solution are optimal, and on every open subinterval \((\rho^{k-1}, \rho^k)\) the active support and binding-row set of that chosen basic solution are constant. ∎

Proof of (b). Let \(t(\rho) = \sum_i \Lambda_i \theta_i(\rho)\) and \(G(\rho) = \sum_j (\eta_j(\rho) b_j + \kappa_j(\rho)\tilde\mu_j)\). Since the dual feasible polyhedron is independent of \(\rho\), Lemma 1 and strong duality give \(\rho' t(\rho') + G(\rho') \le \rho' t(\rho) + G(\rho)\) and \(\rho t(\rho) + G(\rho) \le \rho t(\rho') + G(\rho')\) for \(\rho < \rho'\). Rearranging yields \((\rho' - \rho)(t(\rho) - t(\rho')) \ge 0\), hence \(t(\rho) \ge t(\rho')\) and \(G(\rho') \ge G(\rho)\). When one resource row carries the only positive price \(p(\rho)\) at both loads, \(G(\rho)\) is \(p(\rho)\) times that row's capacity, so \(p(\rho') \ge p(\rho)\). Assuming \((S_i(\ell), F_i(\ell))\) are nondecreasing in \(\ell\) (note that empirical non-monotonicity of answer length \(A(\ell)\) at cap 0 must be checked), the direct-service index \(\Delta_i(\ell) - p S_i(\ell)\) (or \(-p F_i(\ell)\)) has submodular differences in \((\ell, p)\), so Topkis's monotonicity theorem implies that the largest and smallest index-maximizing caps do not rise with \(p\). ∎

Proof of (c). Assigning each class an action maximizing \(\Delta_i(a)\) (and declining classes with \(\max_a \Delta_i(a) \le 0\)) achieves the unconstrained relaxation value \(\rho\sum_i \Lambda_i \max(0, \max_a \Delta_i(a))\). Its resource usage is linear in \(\rho\), so it is feasible and optimal on \([0, \rho_1]\) for some \(\rho_1 > 0\). ∎

Proof of (d). The demand-free reduced specialist program of Lemma 3 is bounded and has a basic optimal solution \(\tilde x\) (at most two positive rates) with dual prices \((\tilde\eta, \tilde\kappa)\). For \(\rho \ge \rho_2 = \max_i \sum_{a \in \mathcal A_s} \tilde x_{ia}/\Lambda_i\), \(\tilde x\) satisfies the reduced demand rows. Gate usage of its gate-only extension is affine and nondecreasing in \(\rho\), so feasibility on the gate rows defines a closed interval \([\rho_2, \rho_g]\) (possibly empty). On \([\rho_2, \rho_g]\), Lemma 3 ensures optimality of the extension, and setting \(\theta_i = \Delta_{ig}\), zero gate prices, and \((\tilde\eta, \tilde\kappa)\) on the specialist satisfies Lemma 1 by strong duality in the reduced program. ∎

Part (e) is T2(a).

### What does not extend

Between the windows of (c), (d), and (e), two-class counterexamples (specialist-only or reduced programs with \(b = 1\), actions written as \((S, F, \Delta)\), verified by Lemma 1 dual prices) prove that one-class monotonicity fails when the priced row switches:

- Example 1 (cap mix lengthens with load): \(\tilde\mu = 2.1\), \(\Lambda_A = \Lambda_B = 1\), class A has short \((1, 1, 3)\) and long \((2, 4, 7)\), class B has \((1, 2.5, 3.6)\). Class A's long-cap share is \(1\) on \([0, 21/65]\), falls to \(7/9\) at \(\rho = 0.36\) under memory pricing \((0, 4/3)\), and returns to \(1\) at \(\rho = 0.4\) under joint pricing \((1.6, 0.8)\) because displacing class B (memory/slot 2.5 > 2.1) frees memory absorbed by lengthening A's cap.
- Example 2 (binding row cycles memory → slots → memory): \(\tilde\mu = 2\), \(\Lambda_A = 1\), \(\Lambda_B = 0.2\), class A has short \((1, 1, 2)\) and long \((2, 5, 3)\), class B has \((1, 3, 7)\). The binding specialist row runs memory on \([5/14, 5/8]\), slots on \([5/8, 5/2]\) (where B displaces A's short cap), and back to memory on \([5/2, 10/3]\), with average memory per slot moving from 2.55 down to 1.33 and back up to 3.0.

## T5. Moment hierarchy and square-root margin

Lemma 5 (Campbell and Bernstein). Let \(\Pi\) be a Poisson point process of marked points \((\tau, \xi)\) with intensity measure \(\nu\), and let \(Y = \sum_{(\tau, \xi) \in \Pi} g(\tau, \xi)\) with \(0 \le g \le m\) and \(\int g\,d\nu < \infty\). Then \(E[Y] = \int g\,d\nu\), \(\operatorname{Var}(Y) = \int g^2\,d\nu\), and for every \(x > 0\) and \(V \ge \int g^2\,d\nu\),

\[
P(Y - E[Y] \ge x) \le \exp\!\left\{-\frac{x^2}{2(V + m x / 3)}\right\}.
\]

Proof. Campbell's theorem gives \(\log E[e^{uY}] = \int (e^{ug} - 1)\,d\nu\); differentiating at \(u = 0\) gives mean and variance. For \(0 \le y < 3\), \(e^y - 1 - y \le \frac{y^2}{2(1 - y/3)}\), so for \(0 < u < 3/m\), \(\log E[e^{u(Y - E[Y])}] \le \frac{u^2 V}{2(1 - um/3)}\). Optimizing Chernoff's bound at \(u = x / (V + mx/3) < 3/m\) yields the bound. ∎

Proof of T5(a)–(b). In the infinite-server Poisson benchmark of start rate \(n\lambda\) on \(\mathbb R\), a visit starting at \(\tau\) with primitives \((p, Z)\) holds memory \(m(u; p, Z)\) at age \(u = t - \tau\): \(m_{0,j}(p)\) during \(u \in [0, t_{\text{pre},j}(p)]\), \(m_{0,j}(p) + \gamma_j r(u - t_{\text{pre},j}(p))\) during decode, and 0 thereafter. Applying Lemma 5 to \(N(t)\) (with \(g = \mathbf{1}\{\text{active}\}, m = 1\)) and \(K(t)\) (with \(g = m, m = m_{\max}\)) gives \(E[N] = n\lambda S\), \(E[K] = n\lambda E\int m\,du = n\lambda F\), and \(\operatorname{Var}(K) = n\lambda E\int m^2\,du = n\lambda F_2\), where \(\int m^2\,du = m_{0,j}(p)^2 t_{\text{pre},j}(p) + \big((m_{0,j}(p) + \gamma_j Z)^3 - m_{0,j}(p)^3\big)/(3\gamma_j r)\). Setting \(V = n\lambda F_2 = n\sigma^2\) and \(x = n\mu - n\lambda F \ge z\sigma\sqrt{n}\) in Lemma 5 gives (b); restricting starts to \([0, \infty)\) only reduces mean and variance, so (b) holds at every \(t \ge 0\). ∎

Proof of T5(c) (heavy-tail variance breakdown and cap restoration). Relax the bounded-\(Z\) part of A4 and suppose \(P(L > u) \sim C u^{-\alpha}\) as \(u \to \infty\) with \(2 < \alpha < 3\) (and bounded \(p, A\)). For an uncapped visit, the expected time spent with memory above \(y = m_0 + \gamma u\) is \(E[(Z - u)^+]/r = r^{-1}\int_u^\infty P(Z > v)\,dv \sim \frac{C}{r(\alpha - 1)} u^{-(\alpha - 1)}\). Thus the Lévy jump measure \(\nu_K(dy) = \lambda E[\text{Leb}\{u : m(u) \in dy\}]\) of the stationary Poisson integral \(K_n = \sum_{(\tau, \xi)} m(t - \tau; \xi)\) satisfies \(\nu_K((y, \infty)) \sim c_1 y^{-(\alpha - 1)}\) with tail index \(\alpha - 1 \in (1, 2)\). Hence \(E[K_n] = n\int y\,\nu_K(dy) < \infty\) while \(\operatorname{Var}(K_n) = n\int y^2\,\nu_K(dy) = \infty\). By Campbell's characteristic exponent \(\log E[\exp(i\theta(K_n - E[K_n])/n^{1/(\alpha-1)})] = n\int (e^{i\theta y / n^{1/(\alpha-1)}} - 1 - i\theta y / n^{1/(\alpha-1)})\,\nu_K(dy) \to -c_2 |\theta|^{\alpha-1}(1 - i\,\mathrm{sgn}(\theta)\tan\frac{\pi(\alpha-1)}{2})\) as \(n \to \infty\), the centered occupancy \((K_n - E[K_n])/n^{1/(\alpha-1)}\) converges in distribution to a totally skewed \((\alpha - 1)\)-stable law, so fluctuations are of exact order \(n^{1/(\alpha-1)} \gg \sqrt{n}\) and no \(O(\sqrt{n})\) margin controls overflow. Imposing any finite reasoning cap \(\ell < \infty\) truncates the tail at \(Z \le A_{\max} + \ell\), yielding \(F_2(\ell) \asymp \int_0^\ell u^2 P(L > u)\,du = \Theta(\ell^{3-\alpha}) < \infty\) and restoring the \(\sqrt{n}\) Bernstein bound of (b). ∎

## Proposition 6. Margins and the benchmark

Proof of (a). Set \(b_j^z = \max(0, b_j - z\sqrt{b_j/n})\), \(\tilde\mu_j^z = \max(0, \tilde\mu_j - z\sigma_j/\sqrt{n})\), and \(\beta_n = \min\big(1, (z/\sqrt{n})\max_j \max(b_j^{-1/2}, \sigma_j/\tilde\mu_j)\big)\). If \(\beta_n = 1\), \(x = 0\) is feasible with value \(0 = (1 - \beta_n)V^*\). If \(\beta_n < 1\), then \((1 - \beta_n)b_j \le b_j^z\) and \((1 - \beta_n)\tilde\mu_j \le \tilde\mu_j^z\), so \((1 - \beta_n)x^*\) is feasible in the margined LP and earns \(n(1 - \beta_n)V^*\). ∎

Proof of (b). Let \(x^z\) be a basic optimal solution of the margined LP (including \(x^z_{i,\text{decline}} = \rho\Lambda_i - \sum_{a \in \mathcal A_i} x^z_{ia} \ge 0\)). Routing each class-\(i\) arrival independently to \(a \in \mathcal S_i(x^z) = \{a \in \mathcal A_{i,0} : x^z_{ia} > 0\}\) with probability \(x^z_{ia}/(\rho\Lambda_i)\) splits the Poisson arrival stream by Poisson thinning into independent Poisson processes of rates \(n x^z_{ia}\). In the infinite-server benchmark, every due visit starts immediately; tier \(j\)'s slot count and KV occupancy at any time \(t\) are Poisson sums of the form in Lemma 5 with means at most \(n b_j^z\) and \(n \tilde\mu_j^z\) and variance proxies at most \(n b_j\) and \(n \sigma_j^2\), so T5(b) bounds each row's exceedance probability by \(\exp\{-z^2/(2 + 2 z m/(3\sigma\sqrt{n}))\} \to e^{-z^2/2}\). By induction over visit due times, an engine that starts every fitting due visit and preempts only on memory overflow coincides sample-path-wise with the benchmark until the first exceedance. ∎

## Proposition 11. Static randomized policy with logarithmic margins

Statement. Assume A1–A3, bounded \(p, Z, Q\) as in A4, constant tier decode rates, and rebuild duration bounded by \(t_{\text{rb}}\) seconds. For \(n \ge 2\), set \(z_n = \sqrt{12 \log n}\), \(\sigma_j^2 = m_{\max}\mu_j\), and solve the margined LP at clamped capacities \(b_j^{z_n} = \max(0, b_j - z_n\sqrt{b_j/n})\) and \(\mu_j^{z_n} = \max(0, \mu_j - z_n\sigma_j/\sqrt{n})\). Operate in regenerative cycles starting empty: during \([0, T_n)\) with \(T_n = \lceil\sqrt{n}\rceil\), independently assign each class-\(i\) arrival action \(a \in \mathcal S_i(x^{z_n})\) with probability \(x^{z_n}_{ia}/(\rho\Lambda_i)\) (declining all arrivals when any clamped capacity is zero); from \(T_n\) onward decline all arrivals until the system empties, ending the cycle. A request's first visit is due on admission and a cascade's specialist visit is due upon gate completion with \(I = 1\). The engine enforces preemptive priority ordered by **external request arrival timestamp** (inherited by referred specialist visits): a due visit starts whenever it fits, preempting the youngest running visit only to keep memory within \(n\mu_j\) or to admit an older due visit. Then A4 holds and as \(n \to \infty\),

\[
n V^*(\rho) - W \le z_n \sqrt{n}\,V^*(\rho)\max_j \max\!\left(\frac{1}{\sqrt{b_j}}, \frac{\sigma_j}{\mu_j}\right) + 2\bar s\,V^*(\rho)\sqrt{n} + o(\sqrt{n}) = O(\sqrt{n \log n}).
\]

The same bound holds for the Two-Price Index Policy using prices fixed at \(x^{z_n}\), randomized primal-support tie splitting, the same drain pauses, and the same oldest-first discipline.

Proof. For all \(n\) large enough that \(b_j^{z_n} > 0\), \(\mu_j^{z_n} > 0\), and a single visit fits in every tier, shift a cycle's start to time 0.

Step 1, benchmark coupling. By Poisson thinning, admitted class-\(i\) action-\(a\) arrivals form independent Poisson processes of rates \(n x^{z_n}_{ia}\) on \([0, T_n)\). In the infinite-server benchmark every admitted request departs within \(2\bar s\) of arrival with benchmark value \(\mathcal V^0\). Let \(\mathcal E\) be the event that the benchmark exceeds \(n b_j\) slots or \(n\mu_j\) MiB on some tier during \([0, T_n + 2\bar s]\). Off \(\mathcal E\), the engine coincides with the benchmark, so cycle value \(\mathcal V = \mathcal V^0\) and cycle duration \(\Gamma \le T_n + 2\bar s\).

Step 2, crude worst-case bounds on \(\mathcal E\). Let \(Y\) be total admitted requests in the cycle, Poisson with mean at most \(n\rho\Lambda_{\text{tot}} T_n\). Because priority is ordered by external arrival timestamp and a single visit fits alone, the oldest request present always has a due visit that runs unpreempted and finishes within \(\bar s + t_{\text{rb}}\). After \(T_n\) no new requests enter, so the at most \(2Y\) remaining visits finish within \(2Y(\bar s + t_{\text{rb}})\), giving \(\Gamma \le T_n + 2\bar s + 2(\bar s + t_{\text{rb}})Y\mathbf{1}_{\mathcal E}\). Since \(X \le Y\), \(|\mathcal V - \mathcal V^0| \le C_1(Y + T_n Y + Y^2)\) for a constant \(C_1\) independent of \(n\).

Step 3, expectations and renewal reward. By Proposition 6(a), \(E[\mathcal V^0] \ge n T_n (1 - \beta_n) V^*\). Applying Cauchy-Schwarz on \(\mathcal E\) gives \(E[\mathcal V] \ge n T_n(1 - \beta_n)V^* - C_1 E[(Y + T_n Y + Y^2)^2]^{1/2} P(\mathcal E)^{1/2}\) and \(T_n \le E[\Gamma] \le T_n + 2\bar s + 2(\bar s + t_{\text{rb}}) E[Y^2]^{1/2} P(\mathcal E)^{1/2}\). Cycles are i.i.d. with finite expected reward and duration \(\Gamma \ge T_n \ge 1\), so renewal-reward (Ross 1996, Theorem 3.6.1) gives \(W = E[\mathcal V]/E[\Gamma]\) and \(E[X(t)]\) is uniformly bounded (satisfying A4).

Step 4, grid-Bernstein bound on \(P(\mathcal E)\). Partition \([0, T_n + 2\bar s]\) into at most \((T_n + 2\bar s)n + 1\) intervals \([s, s + 1/n]\). For any nondecreasing-then-zero visit footprint \(h(t)\) with peak \(H\), \(\int_{\mathbb R} \sup_{t \in [w, w + 1/n]} h(t)\,dw = \int h + H/n\) (both when support length \(\ge 1/n\) and \(< 1/n\)). Hence the interval-supremum sums \(\tilde N_j(s), \tilde K_j(s)\) satisfy Lemma 5 with means inflated by at most \(m\rho\Lambda_{\text{tot}}\) and variance proxies inflated by at most \(m^2\rho\Lambda_{\text{tot}}\). Since \(z_n/\sqrt{n} \to 0\), Lemma 5 bounds each grid exceedance by \(\exp\{-(z_n^2/2)(1 - o(1))\} = n^{-6 + o(1)}\). A union bound over \(O(n^{3/2})\) grid points and four rows gives \(P(\mathcal E) = O(n^{-4.5 + o(1)})\).

Step 5, assembly. Using \(E[Y^4] = O((n T_n)^4) = O(n^6)\), the error in \(E[\mathcal V]\) is \(O(n^3) O(n^{-2.25 + o(1)}) = O(n^{0.75 + o(1)})\) and in \(E[\Gamma]\) is \(o(1)\). Dividing \(E[\mathcal V]\) by \(E[\Gamma] \le T_n + 2\bar s + o(1)\) with \(n/T_n \le \sqrt{n}\) yields the stated bound. ∎

## Conjecture 7. What remains

Five steps separate Proposition 11 from an \(O(\sqrt{n})\) guarantee for the unpaused online Two-Price Index Policy: (1) replacing \(z_n = \sqrt{12\log n}\) with \(z = O(1)\) margins requires showing post-overflow queueing and rebuild cost stays \(O(\sqrt{n})\) per unit time; (2) removing drain pauses requires a Lyapunov or fluid-stability recovery proof after overflow; (3) online re-solving introduces history dependence, breaking Poisson thinning; (4) deterministic deficit tie-tracking must be shown no worse than random splitting; and (5) vLLM's default admission/preemption rule must be proved to avoid starving the oldest request on \(\mathcal E\).

## Proposition 12. Closed-loop dual-resource Lyapunov primal-dual policy

Statement. Consider the virtual-work primal-dual controller (`PrimalDualPolicy`) driven by stationary Poisson arrivals of rate \(n\rho\Lambda_{\text{tot}}\) (\(\Lambda_{\text{tot}} = \sum_i \Lambda_i\), unknown to the controller) with exact expected footprints \((S_{ij}(a), F_{ij}(a))\), zero prior (\(\eta^0 = \kappa^0 = 0, w_0 = 0\)), zero physical floor (\(Q^{\text{floor}} = 0\)), and \(z_{\text{risk}} = 0\). At arrival \(k\) (inter-arrival gap \(\Delta t_k \sim \mathrm{Exp}(n\rho\Lambda_{\text{tot}})\)), virtual queues update by

\[
Q_{j,S}(t_k^-) = \big[Q_{j,S}(t_{k-1}^+) - n b_j \Delta t_k\big]_+, \qquad Q_{j,F}(t_k^-) = \big[Q_{j,F}(t_{k-1}^+) - n \tilde\mu_j \Delta t_k\big]_+,
\]

shadow prices are \(\eta_j(t_k) = Q_{j,S}(t_k^-)/(n v_{\text{scale}} b_j^2)\) and \(\kappa_j(t_k) = Q_{j,F}(t_k^-)/(n v_{\text{scale}} \tilde\mu_j^2)\) (equivalently \(\tilde W_{j,S}/(v_{\text{scale}} b_j)\) and \(\tilde W_{j,F}/(v_{\text{scale}} \tilde\mu_j)\)), arrival \(k\) selects \(a_k \in \arg\max_{a \in \mathcal A_{i_k,0}} \big[\Delta_{i_k}(a) - \sum_j(\eta_j(t_k) S_{i_k j}(a) + \kappa_j(t_k) F_{i_k j}(a))\big]\), and \(Q_{j,S}(t_k^+) = Q_{j,S}(t_k^-) + S_{i_k j}(a_k)\), \(Q_{j,F}(t_k^+) = Q_{j,F}(t_k^-) + F_{i_k j}(a_k)\). Define the time-averaged assigned fluid value \(\bar V_K = \frac{n\rho\Lambda_{\text{tot}}}{K} E\big[\sum_{k=1}^K \Delta_{i_k}(a_k)\big]\) and mean normalized drain-time backlog \(\bar W_K = \frac{1}{K} E\big[\sum_{k=1}^K \sum_j (\tilde W_{j,S}(t_k^-) + \tilde W_{j,F}(t_k^-))\big]\). Then for every \(n \ge 1\) and \(v_{\text{scale}} > 0\), starting from \(Q(0) = 0\):

1. (Optimality gap) \(\liminf_{K \to \infty} \bar V_K \ge n V^*(\rho) - \frac{C_{\text{lyap}}\,\rho\Lambda_{\text{tot}}}{v_{\text{scale}}}\), where \(C_{\text{lyap}} = \sum_j \big(\frac{S_{\max,j}^2}{b_j^2} + \frac{F_{\max,j}^2}{\tilde\mu_j^2}\big) + \frac{8}{\rho^2 \Lambda_{\text{tot}}^2}\) is independent of \(n\) and \(v_{\text{scale}}\).
2. (Backlog bound) With \(\Delta_{\max} = \max_{i, a \in \mathcal A_{i,0}} \Delta_i(a)\), every \(K \ge 1\) satisfies \(\bar W_K \le v_{\text{scale}}\,\rho\Lambda_{\text{tot}}\Delta_{\max} + \frac{C_{\text{lyap}}\,\rho\Lambda_{\text{tot}}}{n}\). Moreover, for any feasible fluid plan with value \(V^\epsilon\) leaving slack \(\epsilon b_j\) and \(\epsilon \tilde\mu_j\) on every resource row (\(\epsilon \in (0, 1]\), e.g., \(x = 0\) gives \(\epsilon = 1, V^\epsilon = 0\)), \(\limsup_{K \to \infty} \bar W_K \le \frac{v_{\text{scale}}(V^*(\rho) - V^\epsilon) + C_{\text{lyap}}\,\rho\Lambda_{\text{tot}}/n}{\epsilon}\).
3. (Square-root scaling) Choosing \(v_{\text{scale}} = v_0 / \sqrt{n}\) achieves simultaneously an \(O(\sqrt{n})\) cluster optimality gap (\(\liminf_{K \to \infty} \bar V_K \ge n V^*(\rho) - O(\sqrt{n})\)) and \(O(1/\sqrt{n})\)-second average virtual drain-time backlogs (\(\limsup_{K \to \infty} \bar W_K = O(1/\sqrt{n})\), corresponding to \(O(\sqrt{n})\) total virtual work across \(n\) replicas) without prior knowledge of \(\rho\) or \(\Lambda\).

Proof. Define the scaled quadratic Lyapunov potential over normalized backlogs \(w_{j,S} = Q_{j,S}/(n b_j)\) and \(w_{j,F} = Q_{j,F}/(n \tilde\mu_j)\) (units: seconds):

\[
L(Q) = \frac{n}{2}\sum_{j \in \{g, s\}} \big(w_{j,S}^2 + w_{j,F}^2\big) = \frac{1}{2n}\sum_{j \in \{g, s\}} \left(\frac{Q_{j,S}^2}{b_j^2} + \frac{Q_{j,F}^2}{\tilde\mu_j^2}\right).
\]

Step 1, one-step quadratic expansion. Track the post-arrival state \(Q^{(k)} = Q(t_k^+)\) to \(Q^{(k+1)} = Q(t_{k+1}^+)\). For each coordinate \(r \in \{S, F\}\) with capacity \(c_{j,r} \in \{b_j, \tilde\mu_j\}\) and footprint \(u_{j,r,k+1} \in \{S_{i_{k+1} j}(a_{k+1}), F_{i_{k+1} j}(a_{k+1})\}\), write \(w_{j,r}^{(k+1)} = [w_{j,r}^{(k)} - \Delta t_{k+1}]_+ + \frac{u_{j,r,k+1}}{n c_{j,r}}\). Using \(([a - d]_+ + b)^2 \le a^2 + 2 a (b - d) + b^2 + d^2\) for all \(a, b, d \ge 0\) (which follows from \([a - d]_+ \le a\) and \([a - d]_+^2 \le (a - d)^2\)):

\[
\frac{n}{2}\Big((w_{j,r}^{(k+1)})^2 - (w_{j,r}^{(k)})^2\Big) \le w_{j,r}^{(k)}\Big(\frac{u_{j,r,k+1}}{c_{j,r}} - n \Delta t_{k+1}\Big) + \frac{u_{j,r,k+1}^2}{2 n c_{j,r}^2} + \frac{n}{2} \Delta t_{k+1}^2.
\]

Because the controller evaluates prices at \(w_{j,r}(t_{k+1}^-) = [w_{j,r}^{(k)} - \Delta t_{k+1}]_+\), we have \(0 \le w_{j,r}^{(k)} - w_{j,r}(t_{k+1}^-) \le \Delta t_{k+1}\), so replacing \(w_{j,r}^{(k)}\) by \(w_{j,r}(t_{k+1}^-)\) inside the linear \(u_{j,r,k+1}/c_{j,r}\) term adds at most \(\Delta t_{k+1} u_{j,r,k+1}/c_{j,r} \le \frac{n}{2}\Delta t_{k+1}^2 + \frac{u_{j,r,k+1}^2}{2n c_{j,r}^2}\). Summing over all four coordinates \((j, r)\) and taking conditional expectation given \(Q^{(k)}\) using \(E[\Delta t_{k+1}] = \frac{1}{n\rho\Lambda_{\text{tot}}}\) and \(E[\Delta t_{k+1}^2] = \frac{2}{n^2 \rho^2 \Lambda_{\text{tot}}^2}\) yields

\[
E\!\left[\Delta L_{k+1} - v_{\text{scale}}\Delta_{i_{k+1}}(a_{k+1}) \;\middle|\; Q^{(k)}\right] \le E\!\left[\sum_{j,r} w_{j,r}(t_{k+1}^-) \frac{u_{j,r,k+1}}{c_{j,r}} - v_{\text{scale}}\Delta_{i_{k+1}}(a_{k+1}) \;\middle|\; Q^{(k)}\right] - \frac{1}{\rho\Lambda_{\text{tot}}}\sum_{j,r} w_{j,r}^{(k)} + \frac{C_{\text{lyap}}}{n}.
\]

Step 2, myopic minimization against any stationary randomized plan. Because \(a_{k+1}\) minimizes \(\sum_{j,r} \frac{w_{j,r}(t_{k+1}^-)}{c_{j,r}} u_{j,r} - v_{\text{scale}}\Delta_{i_{k+1}}(a)\) point-by-point over \(a \in \mathcal A_{i_{k+1},0}\), its expectation is bounded above by that of any feasible stationary randomized plan \(x\) of the fluid LP (which draws \(a\) with probability \(x_{ia}/(\rho\Lambda_i)\) independently of \(Q^{(k)}\) and \(\Delta t_{k+1}\)). For an optimal fluid plan \(x^*\), \(E[u_{j,r}^* / c_{j,r}] \le \frac{1}{\rho\Lambda_{\text{tot}}}\) and \(E[\Delta^*] = \frac{V^*(\rho)}{\rho\Lambda_{\text{tot}}}\); since \(w_{j,r}(t_{k+1}^-) \le w_{j,r}^{(k)}\), the \(w_{j,r}\) terms cancel to at most zero, yielding

\[
E\!\left[\Delta L_{k+1} - v_{\text{scale}}\Delta_{i_{k+1}}(a_{k+1}) \;\middle|\; Q^{(k)}\right] \le -\frac{v_{\text{scale}} V^*(\rho)}{\rho\Lambda_{\text{tot}}} + \frac{C_{\text{lyap}}}{n}.
\]

Telescoping from \(k = 0\) to \(K - 1\) with \(L(Q^{(0)}) = 0\) and \(L(Q^{(K)}) \ge 0\), multiplying by \(\frac{n\rho\Lambda_{\text{tot}}}{K v_{\text{scale}}}\), and letting \(K \to \infty\) proves Claim 1.

Step 3, backlog bound. Comparing in Step 2 against any \(\epsilon\)-slack plan \(x^\epsilon\) with \(E[u_{j,r}^\epsilon / c_{j,r}] \le \frac{1 - \epsilon}{\rho\Lambda_{\text{tot}}}\) and \(E[\Delta^\epsilon] = \frac{V^\epsilon}{\rho\Lambda_{\text{tot}}}\) gives

\[
E\!\left[\Delta L_{k+1} \;\middle|\; Q^{(k)}\right] \le -\frac{\epsilon}{\rho\Lambda_{\text{tot}}}\sum_{j,r} w_{j,r}^{(k)} + v_{\text{scale}}\Big(E[\Delta_{i_{k+1}}(a_{k+1}) \mid Q^{(k)}] - \frac{V^\epsilon}{\rho\Lambda_{\text{tot}}}\Big) + \frac{C_{\text{lyap}}}{n}.
\]

First taking \(x^\epsilon = 0\) (\(\epsilon = 1, V^\epsilon = 0\)), bounding \(\Delta_{i_{k+1}}(a_{k+1}) \le \Delta_{\max}\), telescoping over \(k = 0, \dots, K - 1\) with \(L(Q^{(K)}) \ge 0\), and using \(w_{j,r}(t_{k+1}^-) \le w_{j,r}^{(k)}\) yields the finite-\(K\) bound \(\bar W_K \le v_{\text{scale}}\rho\Lambda_{\text{tot}}\Delta_{\max} + C_{\text{lyap}}\rho\Lambda_{\text{tot}}/n\). Because \(E[w_{j,r}^{(K)}]/K \to 0\) (from bounded quadratic drift \(E[L(Q^{(K)})] = O(K)\) and Jensen's inequality \(E[w^{(K)}] \le \sqrt{2 E[L(Q^{(K)})]/n} = O(\sqrt{K})\)), the time-averaged assigned rates \(\bar x^K_{ia} = \frac{\rho\Lambda_{\text{tot}}}{K} E[\sum_{k=1}^K \mathbf{1}\{i_k = i, a_k = a\}]\) violate each resource row by at most \(O(1/\sqrt{K})\), so \(\limsup_{K \to \infty} \bar V_K \le n V^*(\rho)\). Substituting this limit into the telescoped \(\epsilon\)-slack inequality proves the sharper asymptotic bound in Claim 2. Setting \(v_{\text{scale}} = v_0 / \sqrt{n}\) immediately gives Claim 3. ∎

Remark (Bernstein third-moment KKT pricing). Differentiating the T5(b) safety-margined memory constraint \(\sum x F_j + (z_{\text{risk}}/\sqrt{n})\sqrt{\sum x F_{2,j}} \le \tilde\mu_j\) with respect to \(x_{ia}\) adds the exact marginal risk surcharge \(\frac{z_{\text{risk}}}{2\sqrt{n}\,\sigma_j} F_{2,ij}(a)\) inside the \(\kappa_j\) price term, penalizing high-variance long-cap actions smoothly as memory congestion rises.

## Proposition 8. Value of estimation precision

Statement. Let estimates satisfy \((1 - \delta)S \le \hat S \le (1 + \delta)S\), \((1 - \delta)F \le \hat F \le (1 + \delta)F\) (\(0 \le \delta < 1\)), and \(|\hat\Delta - \Delta| \le \omega\) with arrival rates known. Let \(\hat x\) be optimal in the estimated LP. Then \((1 - \delta)\hat x\) is feasible in the true LP and has true value at least \(\frac{1-\delta}{1+\delta}V^* - 2\omega\rho\sum_i \Lambda_i\).

Proof. Feasibility of \((1 - \delta)\hat x\) follows from \(S \le \hat S/(1 - \delta)\) and \(F \le \hat F/(1 - \delta)\). Feasibility of \(x^*/(1 + \delta)\) in the estimated LP gives \(\sum \hat x \hat\Delta \ge (V^* - \omega\rho\sum_i \Lambda_i)/(1 + \delta)\). Multiplying by \(1 - \delta\) and deducting at most \((1 - \delta)\omega\rho\sum_i \Lambda_i\) for the value error gives \(\frac{1-\delta}{1+\delta}V^* - \omega\rho\sum_i \Lambda_i\big(\frac{1-\delta}{1+\delta} + 1 - \delta\big) \ge \frac{1-\delta}{1+\delta}V^* - 2\omega\rho\sum_i \Lambda_i\). ∎

## Proposition 9. Value of length information

Setting. Each coarse class \(i\) partitions into subclasses \(i'\) with rates \(\Lambda_{i'} > 0\) summing to \(\Lambda_i\), so coarse qualities and footprints are arrival-weighted averages of the subclasses'. Let \(V^*_c\) and \(V^*_f\) denote coarse and fine optimal values, and fix an optimal coarse plan \(x\).

Proof of (a). The split plan \(x_{i'a} = (\Lambda_{i'}/\Lambda_i) x_{ia}\) satisfies every subclass demand row, uses identical resources, and earns \(V^*_c\), so \(V^*_f \ge V^*_c\). ∎

Proof of (b). If every action \(a \in \mathcal A_{i,0}\) with \(x_{ia} > 0\) maximizes \(\iota_{i'}(a)\) for every subclass \(i'\) at some optimal coarse prices \((\eta, \kappa)\), setting \(\theta_{i'} = \max_{a \in \mathcal A_{i,0}} \iota_{i'}(a) \ge 0\) satisfies Lemma 1 for the split plan in the fine LP, proving \(V^*_f = V^*_c\). Conversely, if \(V^*_f = V^*_c\), then the split plan is optimal in the fine LP; taking any optimal fine prices \((\theta', \eta', \kappa')\), the aggregated prices \(\theta_i = \sum_{i'}(\Lambda_{i'}/\Lambda_i)\theta'_{i'}\) with \((\eta', \kappa')\) are dual feasible in the coarse LP and attain objective \(V^*_f = V^*_c\), so they are optimal coarse prices and Lemma 1 forces every active coarse action (including decline when \(x_{i,\text{decline}} > 0\)) to maximize \(\iota_{i'}\) for every subclass \(i'\). ∎

Proof of (c). Take one slot-bound tier with \(b = 1\), one class with \(\rho\Lambda = 1\), one action of slot-time 1, and two equal-rate subclasses with net values 2 and 0 (coarse value 1). Both \(V^*_c = V^*_f = 1\). Optimal coarse prices are \(\eta \in [0, 1], \theta = 1 - \eta\); the condition holds at \(\eta = 0\) and fails at \(\eta = 1/2\). ∎
