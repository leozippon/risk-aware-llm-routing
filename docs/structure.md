# Proofs of the structural results

This note proves every result that the [problem formulation](problem-formulation.md) labels as proved, in the formulation's model and notation, and records what remains open. The formulation states the results and links to the sections here. Each section lists any assumption it adds to the formulation's, restates a result where the formulation abbreviates it, and gives the proof.

## Conventions and three lemmas

Values are measured from \(v_0\), so decline earns zero and uses nothing, and the delay cost \(c\) is nonnegative. The prompt memory \(m_0\) is fixed given the class and the tier, as the formulas for \(F\) and \(F_2\) assume. Rates \(x_{ia}\) are written for actions other than decline, so class \(i\)'s demand row reads \(\sum_ax_{ia}\le\rho\Lambda_i\) and its declined rate is the slack. Every other action has positive slot-time on some tier, because a visit holds a slot for \(t_0+E[Z]/r>0\). A row binds when it holds with equality. Write \(Z_{\max}\) and \(Q_{\max}\) for the bounds on \(Z\) and on realized quality in A4, \(\bar s=t_0+Z_{\max}/r\) for the longest visit without preemption and \(m_{\max}=m_0+\gamma Z_{\max}\) for the most memory a visit holds, each maximized over classes and tiers. At prices \((\eta,\kappa)\) the index of action \(a\) for class \(i\) is

\[
\iota_i(a)=\Delta_i(a)-\sum_j\big[\eta_jS_{ij}(a)+\kappa_jF_{ij}(a)\big],
\]

and decline has index zero.

Lemma 1 (prices). The dual of the fluid program minimizes \(\rho\sum_i\Lambda_i\theta_i+\sum_j(\eta_jb_j+\kappa_j\mu_j)\) over \(\theta,\eta,\kappa\ge0\) subject to \(\theta_i\ge\iota_i(a)\) for every class and action. For feasible rates and feasible prices the program's objective is at most the dual objective. The two are equal, and both are optimal, when every action in use has \(\iota_i(a)=\theta_i\), every row with a positive price binds and every class with \(\theta_i>0\) is served in full. These statements hold unchanged for an infinite menu, such as a continuum of caps, when rates have finite support and the dual constraint is imposed for every action. With a finite menu optimal prices exist, and every optimal solution meets the three conditions with every set of optimal prices.

Proof. For feasible \(x\) and prices,

\[
\sum_{i,a}x_{ia}\Delta_i(a)\le\sum_{i,a}x_{ia}\Big(\theta_i+\sum_j\big[\eta_jS_{ij}(a)+\kappa_jF_{ij}(a)\big]\Big)\le\rho\sum_i\Lambda_i\theta_i+\sum_j(\eta_jb_j+\kappa_j\mu_j).
\]

The first step uses \(x\ge0\) and the dual constraints, and the second uses the primal rows and nonnegative prices. The three conditions make both steps equalities. With a finite menu the program is feasible at \(x=0\) and bounded, since the demand rows bound every rate, so linear programming duality gives optimal prices with the same value, and both steps must then be equalities for every optimal pair. ∎

Lemma 2 (start independence). Assume A1 and A3. The time at which a class-\(i\) request's first visit starts, and the action it then receives, are independent of the request's primitives, meaning its lengths \(L\) and \(A\) on each tier, its signal \(I\) and its realized qualities. Let \(\mathcal S_{ia}(T)\) be the set of class-\(i\) requests whose first visit starts by time \(T\) under action \(a\). For every bounded function \(g\) of the primitives, \(E\big[\sum_{\mathcal S_{ia}(T)}g\big]=E\lvert\mathcal S_{ia}(T)\rvert\,E[g]\), with \(E[g]\) taken under the class-\(i\) distribution of primitives.

Proof. Replace one request's primitives by an independent copy with the same distribution and keep all other randomness. Until the request's first visit starts it holds no resources and its primitives are unseen (A1), so the two systems evolve identically up to that time, and by A3 the start time and the action are the same in both. The pair is therefore almost surely unchanged when the primitives are replaced by an independent copy, which forces it to be almost surely a function of the other randomness alone, and A1 makes that randomness independent of the primitives. Summing over requests in arrival order gives the identity, and the sum converges because the number of arrivals by \(T\) has finite mean. ∎

Lemma 3 (gate default). Let \(\mathcal A_s\) be the actions with positive specialist slot-time, and call every other action except decline gate-only. Let \(\Delta_{ig}\) be the largest net value of a gate-only action of class \(i\), or zero if none is positive. The reduced program at load \(\rho\) maximizes \(\sum_i\sum_{a\in\mathcal A_s}x_{ia}(\Delta_i(a)-\Delta_{ig})\) subject to \(\sum_{a\in\mathcal A_s}x_{ia}\le\rho\Lambda_i\) and the specialist's slot and memory rows. Write \(\tilde V(\rho)\) for its value. Then \(V^*(\rho)\le\rho\sum_i\Lambda_i\Delta_{ig}+\tilde V(\rho)\). If \(\tilde x\) is optimal in the reduced program and its extension, which sends the remaining rate \(\rho\Lambda_i-\sum_{a\in\mathcal A_s}\tilde x_{ia}\) of every class with \(\Delta_{ig}>0\) to a best gate-only action, satisfies the gate's two rows, then the extension is optimal in the full program and the bound holds with equality.

Proof. Take \(x\) feasible in the full program. Gate-only actions earn at most \(\Delta_{ig}\ge0\), so the demand row gives \(\sum_ax_{ia}\Delta_i(a)\le\sum_{a\in\mathcal A_s}x_{ia}(\Delta_i(a)-\Delta_{ig})+\rho\Lambda_i\Delta_{ig}\). Gate-only actions use nothing on the specialist, so the restriction of \(x\) to \(\mathcal A_s\) is feasible in the reduced program, which gives the bound. The extension is feasible by assumption and attains it. ∎

## T1. Fluid upper bound

Statement. Assume A1 to A4 and that the system starts empty. Every policy then has \(W\le nV^*(\rho)\), for every \(n\).

Proof. Step 1, one visit. A visit that decodes \(Z\) tokens holds its slot during a setup of length \(t_0\), with memory at least \(m_0\). By A2 it decodes at the constant rate \(r\), and with \(u\) tokens decoded it holds \(m_0+\gamma u\). A preemption releases the slot and the memory, and the rebuild that follows restores the retained tokens without decoding them again, so each token is decoded exactly once. The visit therefore holds its slot for at least \(t_0+Z/r\) seconds and accumulates at least \(m_0t_0+\int_0^Z(m_0+\gamma u)\,du/r=m_0t_0+(m_0Z+\gamma Z^2/2)/r\) MiB seconds. Call these its slot floor and memory floor. For a request, let \(s_j\) and \(\phi_j\) be the sums of the floors of its visits on tier \(j\), including visits that end after \(T\). Given the class and the action, the expectations of \(s_j\) and \(\phi_j\) are \(S_{ij}(a)\) and \(F_{ij}(a)\), with a cascade's specialist visit counted only when \(I=1\).

Step 2, areas. Let \(N_j\) and \(K_j\) be tier \(j\)'s running visits and occupied memory, so \(N_j\le nb_j\) and \(K_j\le n\mu_j\) by A2. Let \(\mathcal S(T)\) be the union of the sets \(\mathcal S_{ia}(T)\) of Lemma 2. A request of \(\mathcal S(T)\) that is complete by \(T\) spent all its time in \([0,T]\), and its floors fit under the areas \(\int_0^TN_j\) and \(\int_0^TK_j\), where the floors of distinct visits add because the areas sum over running visits. A request of \(\mathcal S(T)\) that is not complete is in the system at \(T\), and it has at most two visits, so its floors are at most \(2\bar s\) and \(2m_{\max}\bar s\). Hence

\[
\sum_{\mathcal S(T)}s_j\le nb_jT+2\bar sX(T),\qquad\sum_{\mathcal S(T)}\phi_j\le n\mu_jT+2m_{\max}\bar sX(T).
\]

A request's visits run one after another while it is in the system, so the time a completed request spends in the system is at least \(\sum_js_j\), and \(\sum_{\mathcal S(T)}\sum_js_j\le\int_0^TX(t)\,dt+2\bar sX(T)\).

Step 3, value. Every request completed by \(T\) is in \(\mathcal S(T)\), and the requests of \(\mathcal S(T)\) not completed by \(T\) are in the system at \(T\). With \(\lvert Q\rvert\le Q_{\max}\),

\[
\text{quality completed by }T-c\int_0^TX(t)\,dt\le\sum_{\mathcal S(T)}\Big(Q-c\sum_js_j\Big)+(Q_{\max}+2c\bar s)X(T).
\]

Step 4, expectations. Let \(x^T_{ia}=E\lvert\mathcal S_{ia}(T)\rvert/(nT)\). Class-\(i\) arrivals by \(T\) have mean \(n\rho\Lambda_iT\), so \(\sum_ax^T_{ia}\le\rho\Lambda_i\). Lemma 2 applied to \(Q-c\sum_js_j\), \(s_j\) and \(\phi_j\), which are bounded by A4, turns Steps 2 and 3 into

\[
\sum_{i,a}x^T_{ia}S_{ij}(a)\le b_j+\epsilon_T,\qquad\sum_{i,a}x^T_{ia}F_{ij}(a)\le\mu_j+\epsilon_T,\qquad\frac{E[\text{value by }T]}{T}\le n\sum_{i,a}x^T_{ia}\Delta_i(a)+\epsilon'_T,
\]

with \(\epsilon_T=2\max(1,m_{\max})\bar sE[X(T)]/(nT)\) and \(\epsilon'_T=(Q_{\max}+2c\bar s)E[X(T)]/T\). Both tend to zero by A4.

Step 5, scaling. With \(\beta_T=\epsilon_T\max_j\max(1/b_j,1/\mu_j)\) the rates \(x^T/(1+\beta_T)\) satisfy every row, so \(\sum_{i,a}x^T_{ia}\Delta_i(a)\le(1+\beta_T)V^*(\rho)\). Letting \(T\to\infty\) gives \(W\le nV^*(\rho)\). ∎

The bound holds at every \(n\) and needs neither stationarity nor Little's law. Both resource rows come from the area inequality of Step 2, and the delay cost is linear, so no convexity argument enters.

## T2. Saturation invariance

Let \(P_\infty\) be the fluid program without its demand rows. Each of its rates is at most \(b_j/S_{ij}(a)\) for a tier on which the action has positive slot-time, so \(P_\infty\) is bounded and has a basic optimal solution \(x^\infty\).

Proof of (a). For \(\rho\ge\hat\rho\), \(\sum_ax^\infty_{ia}\le\hat\rho\Lambda_i\le\rho\Lambda_i\), so \(x^\infty\) is feasible at load \(\rho\). Every solution feasible at load \(\rho\) is feasible in \(P_\infty\). Hence \(V^*(\rho)\) is at most the value of \(x^\infty\), which is at most \(V^*(\rho)\), so \(x^\infty\) is optimal at every load \(\rho\ge\hat\rho\) and \(V^*(\rho)=V^*(\hat\rho)\). The same sandwich shows that every optimal solution at such a load is optimal in \(P_\infty\), so its rates are bounded independently of \(\rho\) and every served share is \(O(1/\rho)\). For \(\rho>\hat\rho\) every class has a positive declined rate under \(x^\infty\), so by Lemma 1 every optimal price has \(\theta_i=0\), and an action in use has index zero, the largest. ∎

Proof of (b). By Lemma 1, \(V^*(\rho)\) is the minimum over the dual polyhedron of \(\rho\sum_i\Lambda_i\theta_i+\sum_j(\eta_jb_j+\kappa_j\mu_j)\). The polyhedron does not depend on \(\rho\) and lies in the nonnegative orthant, so it has finitely many vertices, and the objective, which is bounded below by zero there, attains its minimum at one of them. So \(V^*\) is the minimum of finitely many affine functions of \(\rho\) with nonnegative slopes \(\sum_i\Lambda_i\theta_i\), which makes it concave, piecewise linear and nondecreasing. ∎

Proof of (c). Let \((\theta,\eta,\kappa)\) be optimal prices. By Lemma 1 every optimal solution gives class \(i\) only actions with \(\iota_i(a)=\theta_i\), and \(\theta_i\) is at least every index of the class and at least zero, the index of decline. If every index of class \(i\) is negative, then \(\theta_i\ge0>\iota_i(a)\) for every action, so no action is in use and the class is declined. If the largest index is positive, then \(\theta_i>0\) and the class is served in full. ∎

Proof of the corollary. Write the demand rows as equalities with decline as an explicit action, and add a slack to each of the four resource rows. A basic feasible solution has at most as many positive variables as rows, the number of classes plus four. Every class has at least one positive action, since \(\rho\Lambda_i>0\), and if \(\beta\) resource rows bind, \(4-\beta\) slacks are positive. Hence the number of positive actions beyond one per class is at most \(\beta\), which bounds the number of split classes. At saturation \(x^\infty\) is basic in \(P_\infty\), which has only the four resource rows, so it has at most \(\beta\) positive rates. ∎

The reduced form with gate service as the default is Lemma 3.

## T3. Kink pinning and four load phases of the cap

Setting. One class has arrival rate \(n\rho\Lambda\). The gate offers one action with net value \(\Delta_g>0\), footprints \(S_g\) and \(F_g\) and capacity \(y_g=\min(b_g/S_g,\mu_g/F_g)\). The specialist offers direct service at every cap \(\ell\) in an interval \([\ell_{\min},\ell_{\max}]\) with \(\ell_{\min}\ge0\) and net value \(\Delta_s(\ell)\), and \(b\) and \(\mu\) denote \(b_s\) and \(\mu_s\). There is no cascade. The program allows any finite mix of caps, and Lemma 1 applies to it. The assumptions are these.

- (H1) \(A\) is independent of \(L\), \(L\) has no atoms in the interval, and \(P(L>\ell_{\max})>0\).
- (H2) \(k(\ell)>f(\ell)\) on the interval.
- (H3) \(\Delta_s\) is differentiable.
- (H4) For parts (c) to (e), \(\Delta_s\) is strictly concave as a function of \(S\).

The balance cap \(\bar\ell\) solves \(f(\bar\ell)=\mu/b\). If \(f>\mu/b\) on the whole interval put \(\bar\ell=\ell_{\min}\), and if \(f<\mu/b\) on the whole interval put \(\bar\ell=\ell_{\max}\). By (a) \(f\) is strictly increasing, so \(\bar\ell\) is unique, \(y=b/S\) for \(\ell\le\bar\ell\) where \(f\le\mu/b\) and \(y=\mu/F\) for \(\ell\ge\bar\ell\) where \(f\ge\mu/b\). In the first convention case only the memory case of (iii) below applies, and in the second only the slot case.

### Derivatives and the kink

Proof of (a). \(E[\min(L,\ell)]=\int_0^\ell P(L>u)\,du\) and \(E[\min(L,\ell)^2]=\int_0^\ell2uP(L>u)\,du\). Under (H1) the integrands are continuous, so both are continuously differentiable with derivatives \(P(L>\ell)\) and \(2\ell P(L>\ell)\). Independence of \(A\) and \(L\) gives \(E[Z]=E[A]+E[\min(L,\ell)]\) and \(E[Z^2]=E[A^2]+2E[A]E[\min(L,\ell)]+E[\min(L,\ell)^2]\), hence \(S'=P(L>\ell)/r\) and \(F'=\big(m_0+\gamma(\ell+E[A])\big)P(L>\ell)/r=kS'\). Then \(\varepsilon_F=\ell kS'/F=\varepsilon_Sk/f\) and \(f'=(F'S-FS')/S^2=S'(k-f)/S\), which is positive under (H1) and (H2). ∎

Proof of (b). Let \(\bar\ell\) be interior with \(\Delta_s(\bar\ell)>v\). Near \(\bar\ell\), \(\Phi_v=(\Delta_s-v)b/S\) on the left and \((\Delta_s-v)\mu/F\) on the right. The left derivative of \(\log\Phi_v\) at \(\bar\ell\) is \(\Delta_s'/(\Delta_s-v)-S'/S=(\varepsilon_\Delta-\varepsilon_S)/\bar\ell\), and the right derivative is \((\varepsilon_\Delta-\varepsilon_F)/\bar\ell\). If \(\varepsilon_S<\varepsilon_\Delta<\varepsilon_F\) the first is positive and the second negative, so \(\bar\ell\) is a strict local maximum. If \(\varepsilon_\Delta<\varepsilon_S\) both are negative, and if \(\varepsilon_\Delta>\varepsilon_F\) both are positive, so \(\bar\ell\) is not a local maximum. Since \(f=\mu/b\) at \(\bar\ell\), \(\varepsilon_F-\varepsilon_S=\varepsilon_S\big(k(\bar\ell)b/\mu-1\big)\), which is positive exactly when \(\varepsilon_S>0\), that is \(P(L>\bar\ell)>0\), and \(k(\bar\ell)>\mu/b\). From the definitions, \(f=m_0+\gamma E[Z^2]/\big(2(E[Z]+rt_0)\big)\), so \(\gamma=0\) gives \(f\equiv m_0=k\). Then \(f\) equals \(\mu/b\) at no cap or at every cap, and \(\varepsilon_F=\varepsilon_S\). ∎

### The saturated specialist

Fix \(v<\Delta_s(\ell_u)\), where \(\ell_u\) is the cap that maximizes \(\Delta_s\), unique under (H4). By (a) and (H1) the slot-time \(s=S(\ell)\) is a strictly increasing, continuously differentiable function of the cap, so caps and slot-times correspond one to one. Write \(d(s)=\Delta_s-v\) and \(\phi(s)=F\) as functions of \(s\). By (H4) \(d\) is strictly concave. By (a) \(\phi'(s)=k\), which increases with the cap because (H2) forces \(\gamma>0\), so \(\phi\) is strictly convex, and \(\phi/s=f\) is strictly increasing. The set \(P_v\) of caps with \(d>0\) is an interval containing \(\ell_u\). Let \(\ell_S\) maximize \(d/s=(\Delta_s-v)/S\) and \(\ell_F\) maximize \(d/\phi=(\Delta_s-v)/F\).

Lemma 4. (i) Each ratio is strictly quasi-concave on \(P_v\), \(\ell_S\) and \(\ell_F\) are unique, a stationary point of either ratio in \(P_v\) is its maximizer, and \(\ell_F\le\ell_S\). (ii) \(\Phi_v\) has the unique maximizer \(\ell(v)=\operatorname{median}(\ell_F,\bar\ell,\ell_S)\). (iii) Define prices \((\eta_v,\kappa_v)\) as follows. If \(\ell_S\le\bar\ell\), \(\eta_v=(\Delta_s-v)/S\) at \(\ell_S\) and \(\kappa_v=0\). If \(\ell_F\ge\bar\ell\), \(\eta_v=0\) and \(\kappa_v=(\Delta_s-v)/F\) at \(\ell_F\). If \(\ell_F<\bar\ell<\ell_S\), \(\eta_v=w(\Delta_s-v)/S\) and \(\kappa_v=(1-w)(\Delta_s-v)/F\) at \(\bar\ell\), with \(w=(\varepsilon_F-\varepsilon_\Delta)/(\varepsilon_F-\varepsilon_S)\). Then \(\eta_vS(\ell)+\kappa_vF(\ell)\ge\Delta_s(\ell)-v\) at every cap, with equality at \(\ell(v)\), the cap \(\ell(v)\) at rate \(y(\ell(v))\) fills every specialist row with a positive price, and \(\eta_vb+\kappa_v\mu=\Phi_v(\ell(v))\). (iv) \(\ell(v)\le\ell_u\), \(\ell(v)\) is continuous and nondecreasing in \(v\), and \(\ell(v)\to\ell_u\) as \(v\) rises to \(\Delta_s(\ell_u)\).

Proof. (i) For \(t>0\) the functions \(d-ts\) and \(d-t\phi\) are strictly concave. If \(d/\phi\ge t\) at two caps of \(P_v\), then \(d-t\phi\ge0\) at both and \(d-t\phi>0\) strictly between them, so \(d/\phi>t\) there. This is strict quasi-concavity, and the same argument applies to \(d/s\). Each ratio is continuous on the compact interval and positive somewhere, so it has a maximizer, which lies in \(P_v\) and is unique. If \(d/\phi\) is stationary at \(s_0\in P_v\), put \(t^*=d(s_0)/\phi(s_0)\). The concave function \(d-t^*\phi\) vanishes at \(s_0\) with zero derivative there, so it is nonpositive everywhere and \(d/\phi\le t^*\). The same holds for \(d/s\). Finally \(d/\phi=(d/s)/f\). To the right of \(\ell_S\), \(d/s\) is nonincreasing and, on \(P_v\), positive, while \(f\) strictly increases, so \(d/\phi\) strictly decreases there and \(\ell_F\le\ell_S\).

(ii) On \(P_v\), \(\Phi_v=\min(b\,d/s,\mu\,d/\phi)\) is strictly quasi-concave as the minimum of two strictly quasi-concave functions, and off \(P_v\) it is at most zero, so its maximizer is unique. It equals \(b\,d/s\) left of \(\bar\ell\) and \(\mu\,d/\phi\) right of \(\bar\ell\), and a strictly quasi-concave function rises up to its maximizer and falls after it. If \(\ell_S\le\bar\ell\), the left piece peaks at \(\ell_S\) and the right piece falls from \(\bar\ell\), which lies right of \(\ell_F\), so the maximizer is \(\ell_S\). If \(\ell_F\ge\bar\ell\), the maximizer is \(\ell_F\) by the symmetric argument. Otherwise the left piece rises up to \(\bar\ell\) and the right piece falls from it, so the maximizer is \(\bar\ell\). In each case it is the median.

(iii) In the first case the dual inequality is the maximality of \((\Delta_s-v)/S\) at \(\ell_S\), with equality there. The cap \(\ell_S\le\bar\ell\) at rate \(y=b/S(\ell_S)\) fills the slots, and \(\eta_vb=\Phi_v(\ell_S)\). The second case is symmetric. In the third case \(\bar\ell\) is interior. At \(\bar S=S(\bar\ell)\) the prices solve \(\eta+\kappa k=d'\) and \(\eta\bar S+\kappa\phi(\bar S)=d\), that is \(\kappa=(d'-d/\bar S)/(k-f)\) and \(\eta=d/\bar S-\kappa f\). Since \(\bar\ell\) lies strictly between the two maximizers and neither ratio has another stationary point, the derivative of \(d/s\) at \(\bar S\) is positive and that of \(d/\phi\) is negative. So \(d'>d/\bar S\) and \(d'/d<\phi'/\phi=k/(f\bar S)\), which make \(\kappa>0\) and \(\eta>0\). The function \(\eta s+\kappa\phi(s)-d(s)\) is convex, vanishes at \(\bar S\) and has zero derivative there, so it is nonnegative, which is the dual inequality at every cap. The cap \(\bar\ell\) at rate \(y(\bar\ell)=b/\bar S=\mu/\phi(\bar S)\) fills both rows, and \(\eta b+\kappa\mu=y(\bar\ell)\big(\eta\bar S+\kappa\phi(\bar S)\big)=\Phi_v(\bar\ell)\). Since \(\varepsilon_\Delta/\varepsilon_S=\bar Sd'/d\) and \(\varepsilon_F/\varepsilon_S=k/f\), these prices are the ones stated in terms of \(w\) after T3 in the formulation.

(iv) For a cap above \(\ell_u\), \(\Delta_s\) is smaller and \(y\) no larger than at \(\ell_u\), so \(\Phi_v\) is smaller than at \(\ell_u\), and \(\ell(v)\le\ell_u\). On \([\ell_{\min},\ell_u]\), \(\Delta_s\) increases. Take \(v<v'\) and a cap \(\ell<\ell(v)\). If \(\Delta_s(\ell)\le v'\), then \(\Phi_{v'}(\ell)\le0\), below the maximum of \(\Phi_{v'}\). Otherwise \(\Delta_s(\ell(v))\ge\Delta_s(\ell)>v'\) and

\[
\Phi_{v'}(\ell)=\Phi_v(\ell)\,\frac{\Delta_s(\ell)-v'}{\Delta_s(\ell)-v}<\Phi_v(\ell(v))\,\frac{\Delta_s(\ell(v))-v'}{\Delta_s(\ell(v))-v}=\Phi_{v'}(\ell(v)),
\]

because \(0<\Phi_v(\ell)<\Phi_v(\ell(v))\) and the fraction is positive and increases with \(\Delta_s\). So no cap below \(\ell(v)\) maximizes \(\Phi_{v'}\), and \(\ell(v')\ge\ell(v)\). \(\Phi_v(\ell)\) is jointly continuous in \(v\) and \(\ell\) and its maximizer is unique, so \(\ell(v)\) is continuous by the maximum theorem. Finally \(\ell(v)\in P_v\), and \(P_v\) shrinks to \(\{\ell_u\}\) as \(v\) rises to \(\Delta_s(\ell_u)\), because \(\ell_u\) is the unique maximizer of the continuous \(\Delta_s\) on a compact interval. ∎

Proof of (c). The program in (c) is the specialist's saturated program against \(v\). By Lemma 4(iii) and Lemma 1 the single cap \(\ell(v)\) at rate \(y(\ell(v))\) is optimal among all mixes of caps, and Lemma 4 gives the median and the monotonicity. Let \(\bar\ell\) be interior with \(\Delta_s(\bar\ell)>v\). Then \(\ell(v)=\bar\ell\) exactly when \(\ell_F\le\bar\ell\le\ell_S\). The derivative of \(\log(d/s)\) at \(\bar\ell\) is \((\varepsilon_\Delta-\varepsilon_S)/\bar\ell\). If \(\bar\ell<\ell_S\) the ratio rises at \(\bar\ell\), so the derivative is nonnegative. If \(\bar\ell=\ell_S\) it is zero. If \(\bar\ell>\ell_S\) the ratio falls at \(\bar\ell\), and the derivative is negative, since a zero would make \(\bar\ell\) a stationary point and hence the maximizer. So \(\bar\ell\le\ell_S\) exactly when \(\varepsilon_\Delta\ge\varepsilon_S\), and in the same way \(\ell_F\le\bar\ell\) exactly when \(\varepsilon_\Delta\le\varepsilon_F\). ∎

Finite menu. When the menu is a finite set of caps from the interval, every optimal solution of the saturated program uses at most two caps, and they are adjacent in the menu. Suppose caps with slot-times \(s_a<s_b<s_c\) are in the menu and those at \(s_a\) and \(s_c\) are in use. At optimal prices the function \(g(s)=\eta s+\kappa\phi(s)-d(s)\) is nonnegative at the three points and zero at \(s_a\) and \(s_c\), by Lemma 1. It is strictly convex by (H4), so \(g(s_b)<0\), a contradiction. When two caps are in use and both rows bind, their rates solve the two rows.

### Four load phases

Proof of (d). Assume (H1) to (H4) and \(\Delta_s(\ell_u)>\Delta_g\). By Lemma 4(iv), \(\ell^{**}\le\ell^*\le\ell_u\), and since \(y\) is continuous and strictly decreasing, \(\rho_1\le\rho_2\le\rho_g\le\hat\rho\). Let the gate's unit prices be \((\eta^1_g,\kappa^1_g)=(1/S_g,0)\) if \(b_g/S_g\le\mu_g/F_g\) and \((0,1/F_g)\) otherwise. At prices \(p\,(\eta^1_g,\kappa^1_g)\) the gate action's footprint costs \(p\), the priced row is the one that binds when the gate serves \(y_g\), and the gate's resource value is \(py_g\). In each phase below the rates are feasible and the prices meet the three conditions of Lemma 1, with the dual constraint at every cap given by Lemma 4(iii).

(I) For \(\rho\le\rho_1\) the specialist serves \(\rho\Lambda\le y(\ell_u)\) at \(\ell_u\). The prices are \(\theta=\Delta_s(\ell_u)\) and zero on every row. Every cap has \(\Delta_s\le\theta\), the gate has \(\Delta_g<\theta\), and the class is served in full.

(II) For \(\rho_1\le\rho\le\rho_2\) the cap \(\ell_\rho\) with \(y(\ell_\rho)=\rho\Lambda\) lies in \([\ell^*,\ell_u]\) and falls continuously as \(\rho\) rises. If \(\ell_\rho=\ell_u\) the prices of (I) apply. Otherwise, since \(\ell(\Delta_g)=\ell^*\) and \(\ell(v)\to\ell_u\), Lemma 4(iv) gives \(\theta\in[\Delta_g,\Delta_s(\ell_u))\) with \(\ell(\theta)=\ell_\rho\). The prices are \(\theta\), \((\eta_\theta,\kappa_\theta)\) on the specialist and zero on the gate. Every cap has index at most \(\theta\), with equality at \(\ell_\rho\), the gate has index \(\Delta_g\le\theta\), the priced specialist rows are full and the class is served in full. Memory binds when \(\ell_\rho>\bar\ell\) and slots when \(\ell_\rho<\bar\ell\), and \(\ell_\rho\) falls with load, so the binding row can change only from memory to slots.

(III) For \(\rho_2\le\rho\le\rho_g\) the specialist serves \(y(\ell^*)=\rho_2\Lambda\) at \(\ell^*\) and the gate serves \((\rho-\rho_2)\Lambda\le y_g\). The prices are \(\theta=\Delta_g\), \((\eta_{\Delta_g},\kappa_{\Delta_g})\) on the specialist and zero on the gate. Both actions in use have index \(\Delta_g\). If the band holds at \(\bar\ell\) with \(v=\Delta_g\), then \(\ell^*=\bar\ell\) by (c).

(IV) For \(\rho_g\le\rho\le\hat\rho\) the gate serves \(y_g\) and the specialist serves \(\rho\Lambda-y_g\in[y(\ell^*),y(\ell^{**})]\) at the cap \(\ell_O\) with \(y(\ell_O)=\rho\Lambda-y_g\), so \(\ell_O\in[\ell^{**},\ell^*]\). Lemma 4(iv) gives \(\theta\in[0,\Delta_g]\) with \(\ell(\theta)=\ell_O\). The prices are \(\theta\), \((\eta_\theta,\kappa_\theta)\) and \((\Delta_g-\theta)(\eta^1_g,\kappa^1_g)\), so the gate's index is \(\theta\) and its priced row is full. For \(\rho\ge\hat\rho\) the gate serves \(y_g\), the specialist serves \(y(\ell^{**})\) at \(\ell^{**}\) and the rest is declined, with prices \(\theta=0\), \((\eta_0,\kappa_0)\) and \(\Delta_g(\eta^1_g,\kappa^1_g)\). Decline is in use with index \(0=\theta\).

The request prices used here fall from \(\Delta_s(\ell_u)\) to \(\Delta_g\) in (II), stay at \(\Delta_g\) in (III), fall to zero in (IV) and stay at zero. Every choice of optimal request price is nonincreasing in load, because Lemma 1 gives \(V^*(\rho')\le V^*(\rho)+(\rho'-\rho)\Lambda\theta(\rho)\), so \(\Lambda\theta(\rho)\) is a supergradient of the concave \(V^*\). ∎

### The shortest cap

Proof of (e). Take \(v=0\), so \(d=\Delta_s\), and let \(N(s)=sd'(s)-d(s)\), the numerator of \((d/s)'\). For \(s_1<s_2\), concavity gives \(d(s_2)-d(s_1)\ge d'(s_2)(s_2-s_1)\), so \(N(s_2)-N(s_1)\le s_1\big(d'(s_2)-d'(s_1)\big)\le0\) and \(N\) is nonincreasing. If \(\Delta_s\ge S\,d\Delta_s/dS\) at \(\ell_{\min}\), then \(N\le0\) everywhere and \(\Delta_s/S\) is nonincreasing. Since also \(\Delta_s(\ell_u)>0\), \(\Delta_s>0\) at \(\ell_{\min}\), so \(P_0\) starts at \(\ell_{\min}\), and \(\Delta_s/F=(\Delta_s/S)/f\) strictly decreases on \(P_0\). Both pieces of \(\Phi_0\) are then nonincreasing on \(P_0\), so \(\ell^{**}=\ell_{\min}\). Conversely, if \(\ell_{\min}<\bar\ell\) and \(\ell^{**}=\ell_{\min}\), then \(\Phi_0=b\Delta_s/S\) just right of \(\ell_{\min}\), so the right derivative of \(\Delta_s/S\) there is at most zero, which is \(N\le0\) at \(\ell_{\min}\). ∎

### Conditions for a nonempty band

These facts support the remarks that follow T3 in the formulation.

1. Since \(\varepsilon_\Delta=\varepsilon_S\,S\,(d\Delta_s/dS)/(\Delta_s-v)\) and \(\varepsilon_F=\varepsilon_Sk/f\), the band reads \(1<S\,(d\Delta_s/dS)/(\Delta_s-v)<k/f\) at \(\bar\ell\). The left ratio is an elasticity in \(S\), so requests that stop before the cap scale \(\varepsilon_S\) and \(\varepsilon_\Delta\) by one factor and leave it unchanged.
2. With \(\Delta_s=R_s-cS\), \(S\,d\Delta_s/dS-(\Delta_s-v)=S\,dR_s/dS-(R_s-v)\), so the left inequality is \(S\,dR_s/dS>R_s-v\) and \(c\) cancels.
3. If \(\Delta_s-v\), as a concave function of \(S\), extends to \(S=0\) with a nonnegative value, concavity gives \(0\le(\Delta_s-v)-S\,d\Delta_s/dS\), so the ratio in item 1 is at most one and the cap is never strictly pinned.
4. If \(R_s\) is concave in \(S\) and \(S\,dR_s/dS>R_s-v\) at \(\bar\ell\), concavity between \(S_{\min}=S(\ell_{\min})\) and \(\bar S=S(\bar\ell)\) gives \(R_s(\ell_{\min})\le R_s(\bar\ell)-(\bar S-S_{\min})\,dR_s/dS<v+S_{\min}\,dR_s/dS\), with the derivative taken at \(\bar\ell\). Pinning therefore needs \(S_{\min}\,dR_s/dS\) at \(\bar\ell\) to exceed \(R_s-v\) at \(\ell_{\min}\).
5. With \(\gamma>0\), the formula for \(f\) shows that \(k>f\) exactly when \(2(\ell+E[A])(E[Z]+rt_0)>E[Z^2]\). Since \(E[\min(L,\ell)^2]\le\ell E[\min(L,\ell)]\), expanding \(E[Z]\) and \(E[Z^2]\) gives \(2(\ell+E[A])E[Z]-E[Z^2]\ge2E[A](\ell+E[A])-E[A^2]+\ell E[\min(L,\ell)]\). So under (H1) \(k>f\) whenever \(E[A^2]\le2E[A](\ell+E[A])\) and \(\ell>0\), in particular without answer tokens. At \(\ell=0\) with \(t_0=0\), \(k-f=\gamma\big(E[A]-E[A^2]/(2E[A])\big)\), which is negative when the coefficient of variation of \(A\) exceeds one.

### One-way switch of the binding resource

This is the Stage 1 two-resource result in the formulation's notation. Under (H1) and (H2), in phase II of (d) the cap \(\ell_\rho\) solves \(y(\ell_\rho)=\rho\Lambda\). The binding specialist row is memory while \(\ell_\rho>\bar\ell\) and slots while \(\ell_\rho<\bar\ell\), and \(\ell_\rho\) falls as load rises, so the switch runs only from memory to slots. Differentiating \(y(\ell_\rho)=\rho\Lambda\) gives the load elasticity of the cap, \(d\log\ell_\rho/d\log\rho=-1/\varepsilon_S\) while slots bind and \(-1/\varepsilon_F=-(f/k)/\varepsilon_S\) while memory binds. Because \(f<k\), the cap contracts more slowly with load while memory binds than it would on a slot-bound tier with the same \(\varepsilon_S\), which contradicts the faster contraction proposed in the [original design](mvp-design.md). When every request reaches its cap, there are no answer tokens and \(t_0=0\), then \(\varepsilon_S=1\), \(f=m_0+\gamma\ell/2\) and \(k=m_0+\gamma\ell\). The balance cap is \(\bar\ell=2(\mu/b-m_0)/\gamma\), the switch occurs at load \(rb/(\bar\ell\Lambda)\), and the elasticity is \(-(m_0+\gamma\ell/2)/(m_0+\gamma\ell)\), between \(-1\) and \(-1/2\), below that load and \(-1\) above it.

Planning with mean length alone replaces \(E[Z^2]\) by \(E[Z]^2\) in \(F\). It understates \(F\) by \(\gamma\operatorname{Var}(Z)/(2r)\) and leaves \(S\) unchanged, so it overstates memory-limited capacity \(\mu/F\) by the factor \(1+\gamma\operatorname{Var}(Z)/(2rF_{\mathrm{mean}})\), where \(F_{\mathrm{mean}}\) is the understated value. With \(t_0=0\) the factor is \(1+\gamma\operatorname{Var}(Z)/(2m_0E[Z]+\gamma E[Z]^2)\). With several classes the switch can reverse, as Example 2 after Proposition 10 shows.

## T4. Cascade share in four load phases

Write \(\Delta_{\mathrm{ref}}=\Delta_{\mathrm{cas}}-\Delta_g\) for the referral's value. When every visit on a tier has \(F/S\le\mu/b\), any rates give \(\sum xF\le(\mu/b)\sum xS\) on that tier, so the memory rows follow from the slot rows. The program then has three rates \(x_G\), \(x_D\) and \(x_C\) for gate-only, direct and cascade service, the demand row \(x_G+x_D+x_C\le\rho\Lambda\), the gate row \(S_g(x_G+x_C)\le b_g\) and the specialist row \(S_{\mathrm{dir}}x_D+\pi S_{\mathrm{cas}}x_C\le b\). The case where every visit has \(F/S\ge\mu/b\) is the same with \(F\) and \(\mu\). Write \(p=\eta_gS_g\) for the gate's price per visit and \(q=\eta_s\) for the specialist's slot price. The indices are \(\Delta_g-p\), \(\Delta_{\mathrm{dir}}-qS_{\mathrm{dir}}\), \(\Delta_{\mathrm{cas}}-p-q\pi S_{\mathrm{cas}}\) and zero for decline.

By (i), \(\Delta_{\mathrm{ref}}<\Delta_{\mathrm{dir}}-\Delta_g\), so (ii) gives \(\Delta_{\mathrm{ref}}/(\pi S_{\mathrm{cas}})>(\Delta_{\mathrm{dir}}-\Delta_g)/S_{\mathrm{dir}}>\Delta_{\mathrm{ref}}/S_{\mathrm{dir}}\), hence \(\pi S_{\mathrm{cas}}<S_{\mathrm{dir}}\) and \(\rho_1<\rho_2\). In phase II the specialist and demand rows bind, which gives \(x_C=(S_{\mathrm{dir}}\rho\Lambda-b)/(S_{\mathrm{dir}}-\pi S_{\mathrm{cas}})\), rising from 0 at \(\rho_1\) to \(\rho_2\Lambda\) at \(\rho_2\). The gate fills when \(x_C=y_g\), at \(\rho_g=\rho_1+y_g(1-\pi S_{\mathrm{cas}}/S_{\mathrm{dir}})/\Lambda\), and this is at most \(\rho_2\) exactly when \(y_g\le\rho_2\Lambda\). Otherwise the gate fills in phase III, at \(\rho_g=y_g/\Lambda\). The table gives the rates and prices of each phase, and in phase IV any remaining demand is declined.

| Phase and loads | \(x_G\) | \(x_D\) | \(x_C\) | \(\theta\) | \(p\) | \(q\) |
|---|---|---|---|---|---|---|
| I, \(\rho\le\rho_1\) | 0 | \(\rho\Lambda\) | 0 | \(\Delta_{\mathrm{dir}}\) | 0 | 0 |
| II, \(\rho_1\le\rho\le\min(\rho_2,\rho_g)\) | 0 | \(\rho\Lambda-x_C\) | \(\frac{S_{\mathrm{dir}}\rho\Lambda-b}{S_{\mathrm{dir}}-\pi S_{\mathrm{cas}}}\) | \(\Delta_{\mathrm{dir}}-qS_{\mathrm{dir}}\) | 0 | \(\frac{\Delta_{\mathrm{dir}}-\Delta_{\mathrm{cas}}}{S_{\mathrm{dir}}-\pi S_{\mathrm{cas}}}\) |
| III, \(\rho_2\le\rho\le\rho_g\) | \((\rho-\rho_2)\Lambda\) | 0 | \(\rho_2\Lambda\) | \(\Delta_g\) | 0 | \(\frac{\Delta_{\mathrm{ref}}}{\pi S_{\mathrm{cas}}}\) |
| IV, \(\rho\ge\rho_g\), (iii) holds, \(y_g\ge\rho_2\Lambda\) | \(y_g-\rho_2\Lambda\) | 0 | \(\rho_2\Lambda\) | 0 | \(\Delta_g\) | \(\frac{\Delta_{\mathrm{ref}}}{\pi S_{\mathrm{cas}}}\) |
| IV, \(\rho\ge\rho_g\), (iii) holds, \(y_g<\rho_2\Lambda\) | 0 | \(\rho_g\Lambda-y_g\) | \(y_g\) | 0 | \(\Delta_{\mathrm{cas}}-\frac{\pi S_{\mathrm{cas}}\Delta_{\mathrm{dir}}}{S_{\mathrm{dir}}}\) | \(\frac{\Delta_{\mathrm{dir}}}{S_{\mathrm{dir}}}\) |
| IV, \(\rho_g\le\rho\le\hat\rho\), (iii) fails | \(y_g-x_C\) | \(\rho\Lambda-y_g\) | \(\frac{b-S_{\mathrm{dir}}(\rho\Lambda-y_g)}{\pi S_{\mathrm{cas}}}\) | \(\Delta_{\mathrm{dir}}-qS_{\mathrm{dir}}\) | \(\Delta_g-\theta\) | \(\frac{\Delta_{\mathrm{ref}}}{\pi S_{\mathrm{cas}}}\) |
| IV, \(\rho\ge\hat\rho\), (iii) fails | \(y_g\) | \(\rho_1\Lambda\) | 0 | 0 | \(\Delta_g\) | \(\frac{\Delta_{\mathrm{dir}}}{S_{\mathrm{dir}}}\) |

Proof. In each row the rates are nonnegative and satisfy the three rows over the stated loads, which follows directly from the formulas, and the priced rows bind. Lemma 1 then needs only the indices and the signs of the prices.

- I. Direct service has index \(\theta=\Delta_{\mathrm{dir}}\), and the gate-only and cascade indices \(\Delta_g\) and \(\Delta_{\mathrm{cas}}\) are smaller by (i).
- II. Direct service and the cascade have index \(\theta\) by the choice of \(q\), which is positive by (i). Gate-only service has index \(\Delta_g\), and \(\theta-\Delta_g=\big(S_{\mathrm{dir}}\Delta_{\mathrm{ref}}-\pi S_{\mathrm{cas}}(\Delta_{\mathrm{dir}}-\Delta_g)\big)/(S_{\mathrm{dir}}-\pi S_{\mathrm{cas}})>0\) by (ii). The cascade share \(x_C/(\rho\Lambda)\) is the stated expression and rises with \(\rho\).
- III. Gate-only service and the cascade have index \(\Delta_g=\theta\), and direct service has \(\Delta_{\mathrm{dir}}-S_{\mathrm{dir}}\Delta_{\mathrm{ref}}/(\pi S_{\mathrm{cas}})<\Delta_g\) by (ii).
- IV with (iii) and \(y_g\ge\rho_2\Lambda\). Gate-only service and the cascade have index 0, and direct service has \(\Delta_{\mathrm{dir}}-S_{\mathrm{dir}}\Delta_{\mathrm{ref}}/(\pi S_{\mathrm{cas}})\le0\) by (iii).
- IV with (iii) and \(y_g<\rho_2\Lambda\). Direct service and the cascade have index 0, and gate-only service has \(\pi S_{\mathrm{cas}}\Delta_{\mathrm{dir}}/S_{\mathrm{dir}}-\Delta_{\mathrm{ref}}\le0\) by (iii). The same inequality gives \(p\ge\Delta_{\mathrm{cas}}-\Delta_{\mathrm{ref}}=\Delta_g>0\), and the direct rate \((b-\pi S_{\mathrm{cas}}y_g)/S_{\mathrm{dir}}\) is positive.
- IV without (iii), up to \(\hat\rho\). All three actions have index \(\theta\). \(\theta>0\) because (iii) fails, and \(p=\Delta_g-\theta>0\) by (ii). The cascade rate equals \(\min(y_g,\rho_2\Lambda)\) at \(\rho_g\) and falls linearly to zero at \(\hat\rho=y_g/\Lambda+\rho_1\), so \(x_G\ge0\).
- IV without (iii), beyond \(\hat\rho\). Gate-only and direct service have index 0, and the cascade has \(\Delta_{\mathrm{ref}}-\pi S_{\mathrm{cas}}\Delta_{\mathrm{dir}}/S_{\mathrm{dir}}<0\) because (iii) fails.

If (ii) fails while (i) holds, the cascade is dominated. When \(\pi S_{\mathrm{cas}}\ge S_{\mathrm{dir}}\), moving a cascade request to direct service frees its gate visit, uses no more specialist slot-time and earns more by (i). When \(\pi S_{\mathrm{cas}}<S_{\mathrm{dir}}\), replacing a unit rate of cascade by the fraction \(\pi S_{\mathrm{cas}}/S_{\mathrm{dir}}\) of direct service and the rest of gate-only service keeps the demand and the specialist use, uses no more gate, and earns \(\Delta_g+\pi S_{\mathrm{cas}}(\Delta_{\mathrm{dir}}-\Delta_g)/S_{\mathrm{dir}}\ge\Delta_{\mathrm{cas}}\). So at every load some optimal solution does not use the cascade. ∎

## Proposition 10. Multi-class load path

Setting. The full program with any finite menu, several classes, caps on both tiers and cascades. \(\mathcal A_s\), \(\Delta_{ig}\) and the reduced program are those of Lemma 3.

Statement. (a) There are finitely many loads \(0<\rho^1<\dots<\rho^K\) such that on \([0,\rho^1]\), on each closed interval between consecutive ones and on \([\rho^K,\infty)\) one set of prices \((\theta,\eta,\kappa)\) is optimal throughout and an optimal solution is affine in \(\rho\). After finitely many more loads are added, the set of (class, action) pairs in use and the set of binding rows are constant inside each interval.

(b) For \(\rho<\rho'\) and any optimal prices at the two loads, \(\sum_i\Lambda_i\theta_i\) is no larger at \(\rho'\) and the resource value \(\sum_j(\eta_jb_j+\kappa_j\mu_j)\) is no smaller. If one resource row carries the only positive price at both loads, that price is no smaller at \(\rho'\), and for each class, among its direct-service actions on that row's tier, the largest and the smallest index-maximizing caps are no higher at \(\rho'\).

(c) If the assignment that gives every class an action of largest net value, and declines a class whose values are all negative, satisfies the resource rows, then it is optimal and every optimal solution uses only actions of largest net value, or decline. This holds up to some load \(\rho_1>0\).

(d) Let \(\tilde x\) be a basic optimal solution of the reduced program without demand rows, \(\rho_2=\max_i\sum_{a\in\mathcal A_s}\tilde x_{ia}/\Lambda_i\), and for \(\rho\ge\rho_2\) let \(x(\rho)\) be the extension of \(\tilde x\) in Lemma 3. The loads \(\rho\ge\rho_2\) at which \(x(\rho)\) satisfies the gate's rows form an interval \([\rho_2,\rho_g]\), possibly empty and possibly unbounded. On it \(x(\rho)\) is optimal, the specialist's rates, caps and cascades are those of \(\tilde x\) and do not depend on load, at most two (class, action) pairs use the specialist, and the prices \(\theta_i=\Delta_{ig}\), zero on the gate and the reduced program's saturated prices on the specialist are optimal throughout.

(e) For \(\rho\ge\hat\rho\) the solution \(x^\infty\) of T2 is optimal.

Proof of (a). Write the program in standard form with a slack for every row, so the constraint matrix has full row rank and the right side \((\rho\Lambda,b,\mu)\) is affine in \(\rho\). For a basis with matrix \(B\), the basic solution \(B^{-1}(\rho\Lambda,b,\mu)\) is affine in \(\rho\), it is feasible on a closed interval of loads cut out by finitely many affine inequalities, and its prices \(c_BB^{-1}\) are dual feasible or not independently of \(\rho\). At each load the program is feasible and bounded, so the simplex method with an anticycling rule ends at a basis that is feasible with dual feasible prices. The finitely many intervals of such bases therefore cover \([0,\infty)\). Take their endpoints as the breakpoints. On a piece between breakpoints, a basis whose interval meets the inside of the piece covers all of it, so its affine solution and its constant prices are optimal there. An affine rate or slack is either zero on the whole piece or zero at one load at most, and adding these loads gives the last claim. ∎

Proof of (b). Write \(t(\rho)=\sum_i\Lambda_i\theta_i\) and \(G(\rho)=\sum_j(\eta_jb_j+\kappa_j\mu_j)\) for the chosen prices at \(\rho\). The dual feasible set does not depend on load, so Lemma 1 and strong duality give \(\rho't(\rho')+G(\rho')=V^*(\rho')\le\rho't(\rho)+G(\rho)\) and \(\rho t(\rho)+G(\rho)=V^*(\rho)\le\rho t(\rho')+G(\rho')\). Hence \(\rho\big(t(\rho)-t(\rho')\big)\le G(\rho')-G(\rho)\le\rho'\big(t(\rho)-t(\rho')\big)\), so \((\rho'-\rho)\big(t(\rho)-t(\rho')\big)\ge0\), \(t(\rho)\ge t(\rho')\), and then \(G(\rho')\ge G(\rho)\). With one priced row, \(G\) is that price \(p\) times the row's capacity. The index of a direct-service action with cap \(\ell\) on that tier is \(\Delta_i(\ell)-pS_i(\ell)\) or \(\Delta_i(\ell)-pF_i(\ell)\), and since \(S_i\) and \(F_i\) are nondecreasing in the cap, the index gain from a cap \(\ell\) to a cap \(\ell'>\ell\) does not increase with \(p\). If \(\ell\) maximizes at \(p\) and \(\ell'>\ell\) maximizes at \(p'>p\), then the gain from \(\ell\) to \(\ell'\) is at least as large at \(p\) as at \(p'\), where it is nonnegative, so \(\ell'\) also maximizes at \(p\), and in the same way \(\ell\) also maximizes at \(p'\). This is Topkis's monotonicity theorem for two caps, and it gives the claim on the largest and smallest maximizers. ∎

Proof of (c). The assignment is optimal in the program without resource rows, which is a relaxation. An optimal solution of the full program attains the relaxation's value only if it puts each class on actions of largest net value. The assignment's resource use is proportional to \(\rho\) and the capacities are positive, so it is feasible up to some \(\rho_1>0\). ∎

Proof of (d). The reduced program without demand rows is a finite linear program, bounded because every action in \(\mathcal A_s\) has positive specialist slot-time, so \(\tilde x\) and optimal prices \((\tilde\eta,\tilde\kappa)\) for it exist. For \(\rho\ge\rho_2\), \(\tilde x\) satisfies the reduced demand rows, so it is optimal in the reduced program at load \(\rho\). Where \(x(\rho)\) satisfies the gate's rows, Lemma 3 makes it optimal. The gate use of \(x(\rho)\) on each gate row is the fixed use of the cascades in \(\tilde x\) plus \(\sum_i(\rho\Lambda_i-\sum_{a\in\mathcal A_s}\tilde x_{ia})\) times the default action's footprint, over classes with \(\Delta_{ig}>0\), which is affine and nondecreasing in \(\rho\), so the feasible loads form an interval. A basic solution of a program with two rows has at most two positive rates. For the prices, gate-only actions have index \(\Delta_i(a)\le\Delta_{ig}\), actions in \(\mathcal A_s\) have index \(\Delta_i(a)-\tilde\eta S_{is}(a)-\tilde\kappa F_{is}(a)\le\Delta_{ig}\) by the reduced dual constraints, and decline has \(0\le\Delta_{ig}\). By strong duality in the reduced program, \(\tilde\eta b_s+\tilde\kappa\mu_s\) is the value of \(\tilde x\), so the dual objective \(\rho\sum_i\Lambda_i\Delta_{ig}+\tilde\eta b_s+\tilde\kappa\mu_s\) equals the value of \(x(\rho)\), and the prices are optimal by Lemma 1. ∎

Part (e) is T2(a).

### What does not extend

Outside the windows of (c), (d) and (e), two properties of the one-class path can fail. The two examples below are reduced programs in the sense of Lemma 3, with a gate that never fills. Values are net of each class's gate-only value, and a request that the specialist does not take goes to the gate. Each is also a specialist-only program in its own right, with decline in place of the gate. Each action is given as (slot-time, memory-time, net value), with \(b=1\). The memory per slot rises with the cap, and the marginal memory per slot of the longer cap exceeds its average, as (a) of T3 requires. Each optimal piece is certified by the stated prices through Lemma 1, and both paths were also checked by solving the linear program on a grid of loads.

Example 1, a cap mix that lengthens with load. Take \(\mu=2.1\) and \(\Lambda_A=\Lambda_B=1\). Class A has a short cap \((1,1,3)\) and a long cap \((2,4,7)\), and class B has one action \((1,2.5,3.6)\).

- For \(\rho\le21/65\approx0.323\) both classes are served in full, A at the long cap, and no row binds.
- On \([0.323,0.36]\) memory binds and A moves toward the short cap, with short rate \((6.5\rho-2.1)/3\). Prices \((\eta,\kappa,\theta_A,\theta_B)=(0,4/3,5/3,4/15)\).
- On \([0.36,0.4]\) both rows bind and B is displaced, with short rate \(0.8-2\rho\), long rate \(3\rho-0.8\) and B rate \(1.8-4\rho\). Prices \((1.6,0.8,0.6,0)\).
- From \(\hat\rho=0.4\) the solution is A at the long cap at rate 0.4 and B at 0.2, with prices \((3.1,0.2,0,0)\).

The share of A's served requests at the long cap is 1, falls to 7/9 at \(\rho=0.36\) and returns to 1 at \(\rho=0.4\). Each displaced B request frees memory and slots in the ratio 2.5, above the pool's 2.1, and A takes up the freed memory only by moving to the long cap, whose marginal memory per slot is 3. This needs the priced row to change, as (b) requires.

Example 2, a binding row that returns to memory. Take \(\mu=2\), \(\Lambda_A=1\) and \(\Lambda_B=0.2\). Class A has a short cap \((1,1,2)\) and a long cap \((2,5,3)\), and class B, a long-prompt class, has one action \((1,3,7)\).

- For \(\rho\le5/14\) both classes are served in full, A at the long cap, and the specialist's memory per slot is \(28/11\approx2.55\).
- On \([5/14,5/8]\) memory binds and A moves toward the short cap. Prices \((0,1/4,7/4,25/4)\).
- On \([5/8,5/6]\) slots bind, A completes its move to the short cap, and memory per slot falls as \(4-3.2\rho\) to \(4/3\). Prices \((1,0,1,6)\).
- On \([5/6,5/2]\) slots bind, B displaces A's short-cap requests, and memory per slot rises as \(1+0.4\rho\) to 2. Prices \((2,0,0,5)\).
- On \([5/2,10/3]\) memory binds and memory per slot rises as \(2/(2-0.4\rho)\) to 3. Prices \((0,2,0,1)\).
- From \(\hat\rho=10/3\) the specialist serves only B, at rate \(2/3\), with prices \((0,7/3,0,0)\).

The binding row goes from memory to slots and back to memory, and memory per slot falls from 2.55 to 1.33 and then rises to 3.

## T5. Moment hierarchy and square-root margin

Lemma 5 (Campbell and Bernstein). Let \(\Pi\) be a Poisson process of marked points \((\tau,\xi)\) with intensity measure \(\nu\), and let \(Y=\sum_{(\tau,\xi)\in\Pi}g(\tau,\xi)\) with \(0\le g\le m\) and \(\int g\,d\nu<\infty\). Then \(E[Y]=\int g\,d\nu\), \(\operatorname{Var}Y=\int g^2\,d\nu\), and for every \(x>0\) and every \(V\ge\int g^2\,d\nu\),

\[
P\big(Y-E[Y]\ge x\big)\le\exp\Big\{-\frac{x^2}{2(V+mx/3)}\Big\}.
\]

Proof. Campbell's theorem gives \(\log E[e^{uY}]=\int(e^{ug}-1)\,d\nu\), finite because \(g\) is bounded and integrable, and differentiating at \(u=0\) gives the mean and the variance. For \(0\le y<3\), \(e^y-1-y=\sum_{k\ge2}y^k/k!\le(y^2/2)\sum_{k\ge0}(y/3)^k\), since \(k!\ge2\cdot3^{k-2}\) for \(k\ge2\). So for \(0<u<3/m\), \(\log E[e^{u(Y-E[Y])}]\le u^2V/\big(2(1-um/3)\big)\). Chernoff's bound with \(u=x/(V+mx/3)\), which is below \(3/m\), gives the stated exponent. ∎

Setting. Visits start on a tier at the points of a Poisson process of rate \(n\lambda\) on the whole line, never wait, and have independent profiles. A visit \(u\) seconds after its start holds \(m(u)\) MiB, equal to \(m_0\) during setup, \(m_0+\gamma r(u-t_0)\) while it decodes and zero after it ends.

Proof of (a). \(N(t)\) counts the points whose visit is running at \(t\), a Poisson variable whose mean is \(n\lambda\) times the expected visit duration, \(n\lambda S\). \(K(t)=\sum m(t-\tau)\) has the form of Lemma 5 with \(g=m\), so \(E[K]=n\lambda E\int m=n\lambda F\) and \(\operatorname{Var}K=n\lambda E\int m^2\). Here \(\int m^2=m_0^2t_0+\int_0^Z(m_0+\gamma u)^2\,du/r=m_0^2t_0+\big((m_0+\gamma Z)^3-m_0^3\big)/(3\gamma r)\), whose expectation is \(F_2\) and expands to the stated form. ∎

Proof of (b). Apply Lemma 5 to \(K(t)\) with \(m=m_{\max}\), \(V=n\lambda F_2=n\sigma^2\) and \(x=n\mu-n\lambda F\ge z\sigma\sqrt n\). The exponent increases with \(x\), so \(P(K>n\mu)\le\exp\{-z^2\sigma^2n/(2n\sigma^2+2m_{\max}z\sigma\sqrt n/3)\}\), which is the stated bound. For slots, \(N(t)\) has the form of Lemma 5 with \(m=1\) and \(\int g^2\,d\nu=n\lambda S\le nb\), so \(V=nb\) and \(\sigma^2=b\) apply. ∎

A system that starts empty at time zero has the intensity measure restricted to \([0,\infty)\). The mean and \(\int g^2\,d\nu\) only shrink, so (b) holds at every time.

## Proposition 6. Margins and the benchmark

Proof of (a). \(\beta_n\ge z/\sqrt{nb_j}\) gives \((1-\beta_n)b_j\le b_j-z\sqrt{b_j/n}\), and \(\beta_n\ge z\sigma_j/(\mu_j\sqrt n)\) gives \((1-\beta_n)\mu_j\le\mu_j-z\sigma_j/\sqrt n\). So \((1-\beta_n)x^*\) satisfies the resource rows at the reduced capacities, and it satisfies the demand rows because it scales them down. Its value is \((1-\beta_n)V^*\), so the optimum \(x^z\) at the reduced capacities has fluid value at least \(nV^*-\beta_nnV^*\), with \(\beta_nn=z\sqrt n\max_j\max(b_j^{-1/2},\sigma_j/\mu_j)\). ∎

Proof of (b). Let \((\eta,\kappa)\) be the prices of \(x^z\). By Lemma 1 a class whose largest index belongs to a single action, decline included, receives only that action under \(x^z\), in full if the index is positive. So the index policy with ties split at random in the proportions of \(x^z\) gives each class-\(i\) arrival action \(a\) with probability \(x^z_{ia}/(\rho\Lambda_i)\), independently. By Poisson thinning the admitted requests of each class and action form independent Poisson processes of rates \(nx^z_{ia}\). In the infinite-server benchmark every visit starts when it is due, so a tier's slot count and memory at a time \(t\) are sums over the admitted requests of bounded functions of each request's arrival time and primitives, referrals included. They have the form of Lemma 5 with means at most \(nb_j^z\) and \(n\mu_j^z\) and \(\int g^2\,d\nu\) at most \(nb_j\) and \(n\sigma_j^2\), so the argument of T5(b) bounds each row's exceedance probability at a given time by \(\exp\{-z^2/(2+2zm/(3\sigma\sqrt n))\}\), with \(m\) and \(\sigma\) those of the row, which tends to \(e^{-z^2/2}\). An engine that starts every due visit that fits and preempts only when memory would overflow coincides with the benchmark, by induction over the times at which visits become due, until a row is first exceeded. ∎

## Proposition 11. Static randomized policy with logarithmic margins

Statement. Assume A1 to A3, that \(Z\) and realized quality are bounded as in A4, and that each rebuild after a preemption, including any setup it repeats, lasts at most \(t_{\mathrm{rb}}\) seconds. For \(n\ge2\) let \(z_n=\sqrt{12\log n}\) and \(\sigma_j^2=m_{\max}\mu_j\), and let \(x^{z_n}\) be an optimal solution of the fluid program at capacities \(b_j-z_n\sqrt{b_j/n}\) and \(\mu_j-z_n\sigma_j/\sqrt n\). The policy runs in cycles, each starting with an empty system. For the first \(T_n=\lceil\sqrt n\,\rceil\) seconds of a cycle, each class-\(i\) arrival independently receives action \(a\) with probability \(x^{z_n}_{ia}/(\rho\Lambda_i)\) and is declined otherwise. After that every arrival is declined until the system is empty, which ends the cycle. A request's first visit is due on admission, and a cascade's specialist visit is due when the gate visit ends with \(I=1\). The engine gives preemptive priority by arrival order. A due visit starts as soon as it fits, a running visit is preempted only to keep memory within the pool or to let an older due visit start, and the victim is always the youngest running visit. Then, as \(n\to\infty\),

\[
nV^*(\rho)-W\le z_n\sqrt n\,V^*(\rho)\max_j\max\Big(\frac{1}{\sqrt{b_j}},\frac{\sigma_j}{\mu_j}\Big)+2\bar sV^*(\rho)\sqrt n+o(\sqrt n)=O(\sqrt{n\log n}).
\]

By the proof of Proposition 6(b), the same holds for the Two-Price Index Policy with its prices fixed at those of \(x^{z_n}\), ties split at random in the proportions of \(x^{z_n}\), the same pauses and the same engine discipline.

Proof. Step 1, benchmark and coupling. Fix a cycle and shift time so that it starts at zero. By Poisson thinning the admitted class-\(i\) requests under action \(a\) form independent Poisson processes of rates \(nx^{z_n}_{ia}\) on \([0,T_n)\), and by A1 their primitives are independent of the admissions and of each other. In the infinite-server benchmark every admitted request's visits run without waiting, so each request leaves within \(2\bar s\) of its admission, and its benchmark value is \(Q\) minus \(c\) times the sum of its visits' \(t_0+Z/r\). Let \(\mathcal E\) be the event that at some time the benchmark's running visits on some tier exceed its \(nb_j\) slots or its \(n\mu_j\) MiB. Off \(\mathcal E\) the engine coincides with the benchmark, because whenever a visit becomes due it fits and starts at once, memory never overflows and nothing is preempted. So off \(\mathcal E\) the cycle value \(\mathcal V\) equals the benchmark value \(\mathcal V^0\) and the cycle ends by \(T_n+2\bar s\).

Step 2, crude bounds. Let \(Y\) be the number of admitted requests, a Poisson variable with mean at most \(n\rho\Lambda_{\mathrm{tot}}T_n\), where \(\Lambda_{\mathrm{tot}}=\sum_i\Lambda_i\). Take \(n\) large enough that a single visit fits in every tier. The oldest request in the system then always has a due visit that runs and is never preempted, since it fits alone and only younger visits are victims, and that visit ends within \(\bar s+t_{\mathrm{rb}}\). After \(T_n\) nothing is admitted, so the at most \(2Y\) remaining visits end within \(2Y(\bar s+t_{\mathrm{rb}})\), and the cycle length satisfies \(\Gamma\le T_n+2\bar s+2(\bar s+t_{\mathrm{rb}})Y1_{\mathcal E}\). Within a cycle \(X\le Y\), so \(\lvert\mathcal V\rvert\le Q_{\max}Y+c\Gamma Y\), while \(\lvert\mathcal V^0\rvert\le(Q_{\max}+2c\bar s)Y\). Hence \(\lvert\mathcal V-\mathcal V^0\rvert\le C_1(Y+T_nY+Y^2)\) for a constant \(C_1\) that does not depend on \(n\).

Step 3, expectations. By Step 1, \(E[\mathcal V^0]=nT_n\sum_{i,a}x^{z_n}_{ia}\Delta_i(a)\ge nT_n(1-\beta_n)V^*\) by Proposition 6(a), with \(z=z_n\) in \(\beta_n\). Since \(\mathcal V=\mathcal V^0\) off \(\mathcal E\), the Cauchy-Schwarz inequality gives

\[
E[\mathcal V]\ge nT_n(1-\beta_n)V^*-C_1E\big[(Y+T_nY+Y^2)^2\big]^{1/2}P(\mathcal E)^{1/2},\qquad T_n\le E[\Gamma]\le T_n+2\bar s+2(\bar s+t_{\mathrm{rb}})E[Y^2]^{1/2}P(\mathcal E)^{1/2}.
\]

Step 4, renewal reward. Cycles are independent and identically distributed, because each starts with an empty system, arrivals are Poisson and the randomization is fresh. The quality and delay cost of a cycle are bounded by \(Q_{\max}Y+c\Gamma Y\), which has finite mean, so the renewal-reward theorem (Ross, Stochastic Processes, 1996, Theorem 3.6.1) gives \(W=E[\mathcal V]/E[\Gamma]\). The number in the system is at most the number admitted in the cycle in progress, whose mean is bounded uniformly in time because \(E[Y\Gamma]<\infty\) and every cycle lasts at least \(T_n\ge1\) second, so the policy satisfies A4.

Step 5, the overflow probability. Cover \([0,T_n+2\bar s]\) by intervals of length \(1/n\) that start at grid points \(s\), at most \((T_n+2\bar s)n+1\) of them. For a grid point \(s\) and a tier \(j\), let \(\tilde N_j(s)\) and \(\tilde K_j(s)\) be the sums over admitted requests of the largest slot count and the largest memory that the request's visit on tier \(j\) holds in the benchmark during \([s,s+1/n]\). They bound \(N_j\) and \(K_j\) on that interval, so \(\mathcal E\) lies in the union of the events \(\tilde N_j(s)>nb_j\) and \(\tilde K_j(s)>n\mu_j\), and each of these variables has the form of Lemma 5. A visit's memory on its tier is zero, then nondecreasing, then zero, so the integral over \(w\) of its largest value on \([w,w+1/n]\) is its integral plus \(1/n\) times its peak, and the same holds for its square and for its slot indicator. With \(\sum_{i,a}x^{z_n}_{ia}\le\rho\Lambda_{\mathrm{tot}}\), the mean of \(\tilde K_j(s)\) is at most \(n\mu_j-z_n\sigma_j\sqrt n+m_{\max}\rho\Lambda_{\mathrm{tot}}\), and Lemma 5 applies with \(m=m_{\max}\) and \(V=n\sigma_j^2+m_{\max}^2\rho\Lambda_{\mathrm{tot}}\), because \(\sum_{i,a}x^{z_n}_{ia}F_{2,ij}(a)\le m_{\max}\sum_{i,a}x^{z_n}_{ia}F_{ij}(a)\le m_{\max}\mu_j=\sigma_j^2\). For slots the mean is at most \(nb_j-z_n\sqrt{nb_j}+\rho\Lambda_{\mathrm{tot}}\), with \(m=1\) and \(V=nb_j+\rho\Lambda_{\mathrm{tot}}\). Since \(z_n/\sqrt n\to0\), the exponent of Lemma 5 is \((z_n^2/2)(1-o(1))\), so each event has probability at most \(n^{-6+o(1)}\), and with \(O(n^{3/2})\) grid points and four rows, \(P(\mathcal E)=O(n^{-4.5+o(1)})\).

Step 6, assembly. \(E[Y^4]=O\big((nT_n)^4\big)=O(n^6)\), so the error term in \(E[\mathcal V]\) is \(O(n^3)\,O(n^{-2.25+o(1)})=O(n^{0.75+o(1)})\), and the error term in \(E[\Gamma]\) is \(O(n^{1.5})\,O(n^{-2.25+o(1)})=o(1)\). Since \(V^*\ge0\),

\[
W\ge\frac{nT_n(1-\beta_n)V^*-O(n^{0.75+o(1)})}{T_n+2\bar s+o(1)}\ge n(1-\beta_n)V^*\Big(1-\frac{2\bar s+o(1)}{T_n}\Big)-O(n^{0.25+o(1)}),
\]

and \(n/T_n\le\sqrt n\) gives the bound. ∎

## Conjecture 7. What remains

Proposition 11 gives a weaker form of Conjecture 7 by two devices. Margins of order \(\sqrt{\log n}\) make overflow polynomially rare, so its cost can be bounded crudely, and periodic pauses force the system empty, which makes it regenerative with short cycles. Without pauses an empty system recurs only rarely, since in the benchmark it has probability \(\exp(-n\sum_{i,a}x_{ia}\sum_jS_{ij}(a))\), so a union bound over the natural cycle fails. Four steps remain.

1. The \(\sqrt n\) order. It needs a margin \(z\) of order one, so rows are exceeded a fixed fraction of the time, and the delay and rebuilds after each overflow must be shown to cost \(O(\sqrt n)\) per unit time. That requires the engine to return to the benchmark within bounded time with a backlog of order \(\sqrt n\).
2. Removing the pauses. Even at the \(\sqrt{n\log n}\) order this needs a recovery argument after an overflow, which also settles stability.
3. Re-solving with estimates. Prices that depend on the history make each split depend on it, so starts are no longer a thinned Poisson process and Proposition 6(b) does not apply.
4. Deterministic tracking of ties. It has not been shown to do no worse than random splitting.
5. The default scheduling rule. Proposition 11 assumes oldest-first service. The default rule admits in arrival order and coincides with it off \(\mathcal E\), but on \(\mathcal E\) it has not been shown to keep the oldest request's visit running.

## Proposition 8. Value of estimation precision

Statement. Let estimates satisfy \((1-\delta)S\le\hat S\le(1+\delta)S\) and \((1-\delta)F\le\hat F\le(1+\delta)F\) for every class, action and tier, with \(0\le\delta<1\), and \(\lvert\hat\Delta-\Delta\rvert\le\omega\) for every class and action, with arrival rates known. Let \(\hat x\) be optimal in the program built from the estimates. Then \((1-\delta)\hat x\) is feasible in the true program and its true value is at least \(\frac{1-\delta}{1+\delta}V^*-2\omega\rho\sum_i\Lambda_i\).

Proof. \(S\le\hat S/(1-\delta)\), so \(\sum(1-\delta)\hat xS\le\sum\hat x\hat S\le b_j\), and memory is the same, while the demand rows only loosen. The rates \(x^*/(1+\delta)\) are feasible in the estimated program because \(\hat S\le(1+\delta)S\) and \(\hat F\le(1+\delta)F\), so the estimated optimum is at least \(\sum x^*\hat\Delta/(1+\delta)\ge(V^*-\omega\rho\sum_i\Lambda_i)/(1+\delta)\). The true value of \((1-\delta)\hat x\) is at least \((1-\delta)\big(\sum\hat x\hat\Delta-\omega\rho\sum_i\Lambda_i\big)\), and combining the two bounds gives \(\frac{1-\delta}{1+\delta}V^*-\omega\rho\sum_i\Lambda_i\big(\frac{1-\delta}{1+\delta}+1-\delta\big)\), where the last factor is at most 2. ∎

A price error \((d\eta,d\kappa)\) leaves class \(i\)'s index-maximizing action \(a\) in place when, for every other action \(a'\), \(\iota_i(a)-\iota_i(a')>\sum_j\big(\lvert d\eta_j\rvert\,\lvert S_{ij}(a)-S_{ij}(a')\rvert+\lvert d\kappa_j\rvert\,\lvert F_{ij}(a)-F_{ij}(a')\rvert\big)\), since the perturbation moves each index difference by at most that amount.

## Proposition 9. Value of length information

Setting. Each coarse class \(i\) splits into subclasses \(i'\) with rates \(\Lambda_{i'}>0\) summing to \(\Lambda_i\). By A1 a coarse class-\(i\) request is a subclass-\(i'\) request with probability \(\Lambda_{i'}/\Lambda_i\), independently of everything else, so the coarse quality and footprints are the arrival-weighted averages of the subclasses'. Let \(V^*_c\) and \(V^*_f\) be the coarse and fine values and fix an optimal coarse plan \(x\).

Statement. (a) \(V^*_f\ge V^*_c\). (b) \(V^*_f=V^*_c\) exactly when there are optimal coarse prices \((\eta,\kappa)\) at which, for every class \(i\), each action that \(x\) gives class \(i\), decline included when \(x\) does not serve the class in full, has the largest index for every subclass of \(i\), with decline at index zero. (c) When the coarse dual is degenerate, the condition can fail at some optimal coarse prices even though \(V^*_f=V^*_c\).

Proof. (a) The split plan \(x_{i'a}=(\Lambda_{i'}/\Lambda_i)x_{ia}\) meets each subclass's demand row, uses the same resources as \(x\) because footprints average, and earns the same value.

(b) Suppose the condition holds at optimal coarse prices \((\theta,\eta,\kappa)\). Put \(\theta_{i'}=\max(0,\max_a\iota_{i'}(a))\) at \((\eta,\kappa)\), which is dual feasible in the fine program. The split plan meets the three conditions of Lemma 1 with these prices. An action in use for \(i'\) is in use for \(i\) and has the largest index for \(i'\), so its index equals \(\theta_{i'}\). A priced resource row binds under \(x\) and the split plan uses the same resources. If \(x\) serves class \(i\) in full the split plan serves every \(i'\) in full, and otherwise decline has the largest index for every \(i'\), so \(\theta_{i'}=0\). The split plan is therefore optimal and \(V^*_f=V^*_c\). Conversely, suppose \(V^*_f=V^*_c\), so the split plan is optimal in the fine program, and take any optimal fine prices \((\theta',\eta',\kappa')\). The prices \(\theta_i=\sum_{i'}(\Lambda_{i'}/\Lambda_i)\theta'_{i'}\), \(\eta'\) and \(\kappa'\) are feasible in the coarse dual, because each coarse constraint is the weighted average of the fine ones, and their objective equals the fine dual objective, \(V^*_f=V^*_c\), so they are optimal coarse prices. By Lemma 1 the split plan and \((\theta',\eta',\kappa')\) meet the three conditions, so every action that \(x\) gives class \(i\) has index \(\theta'_{i'}\), the largest, for every subclass, and if \(x\) declines part of class \(i\), then \(\theta'_{i'}=0\) and decline has the largest index. So the condition holds at \((\eta',\kappa')\).

(c) Take one tier whose memory never binds, with \(b=1\), one class with \(\rho\Lambda=1\) and one action of slot-time 1, and two subclasses of rate \(1/2\) each with net values 2 and 0, so the coarse net value is 1. The coarse program serves the class in full with both rows binding, and every \(\eta\in[0,1]\) with \(\theta=1-\eta\) is optimal. The fine program serves the first subclass, at value 1, so \(V^*_f=V^*_c\). At \(\eta=0\) the condition holds, but at \(\eta=1/2\) the second subclass has index \(-1/2<0\) and the condition fails. ∎

A length predictor is such a partition, and its value is \(V^*_f-V^*_c\), not its prediction error.
