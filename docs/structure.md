# What follows from the model

## Memory and the service cap

Take memory in MiB and time in seconds. A cold visit reserves its prompt memory during setup. During decode its occupied memory at time \(s+u/r\) is \(m_0+\gamma u\). Integrating first over setup and then over \(0\leq u\leq Z\) gives

\[
K(Z)=m_0s+(m_0/r)Z+(\gamma/2r)Z^2.
\]

At fixed prompt size, replacing the random length by its mean understates the footprint by exactly \(\gamma\operatorname{Var}(Z)/(2r)\). If prompt size varies, the first-order decode term also requires the joint moment \(E[m_0 Z]\). Area under a memory curve has units MiB seconds; it is not the peak memory required for admission.

For \(Z=\min(L,\ell)\), the right derivative of \(E[K(Z)]\) with respect to the cap is \(P(L>\ell)(m_0+\gamma\ell)/r\), conditional on the prompt. This follows by integrating the survival probability. At atoms use the left derivative with \(P(L\geq\ell)\). With a separate convex delay term, the direct specialist's interior first-order condition includes the additional marginal charge \(E[1_{L>\ell} C'(W+s+\ell/r)]/r\) at a fixed queue state. The memory-only condition in the design is for a memory-only price trade-off, not in general the first-order condition of the stated net objective. Referral has a different marginal delay because the gate visit has already elapsed.

A positive memory price favors shorter service: at a fixed state and for any two caps, the incremental expected footprint of the larger cap is nonnegative. The difference in their net values therefore decreases weakly in the price. Pairwise comparison proves a nonincreasing cap for one fixed route with consistent tie-breaking. Adding the quadratic term at the same price can favor the shorter cap. Neither result says that the slope of depth with respect to price must be steeper at every price. For example, set \(L\) above both interior solutions, \(r=m_0=1\), and \(V=a\log(1+\ell)\). In the design's memory-only condition, \(1+\ell=a/\psi\) when \(\gamma=0\), but \(1+\ell=\sqrt{a/\psi}\) when \(\gamma=1\). The latter has *smaller* price elasticity in \(1+\ell\). For fixed discrete caps the depth is a step function. The defensible compression test is a comparison of cap-switch points and chosen depths at matched states, not a universal claim about the slope. Real early stopping, forced final answers and nonmonotone measured quality can further separate the fitted decisions from the continuous model.

## The referral region

Write \(I\) for the observable unresolved gate outcome. With \(C(d)=k d^2\), the referral's delay cost conditional on the arrival information is

\[
k\{E[D_1^2]+E[I D_2^2]+2E[I D_1D_2]\}.
\]

The last term is positive whenever referral takes positive time at both tiers. Separate per-tier delay costs or independent unconditional draws omit this serial charge. The referral gains quality only on the unresolved subset: its increment over direct gate service is \(E[I(V_2-V_1)]\), not \(E[I]E[V_2-V_1]\). A cold specialist visit includes prompt setup even after a long gate visit.

An informative sufficient condition follows by comparison with the gate at the *same* state. Suppose quality is bounded by 100 points, prices are nonnegative, and all classes under study have conditional referral probability at least \(q_0>0\). If the forecast cold specialist delay on every referred visit is at least \(w\), the referral loses to the gate whenever \(kq_0 w^2>100\), even before charging the serial cross term or specialist memory. This is a statement about queue state, not a critical Poisson arrival rate. An increase in arrivals changes the distribution of states and can also change routing. The primitives do not order all visited states or enforce single crossings of the three expected value curves in complexity. At low load a sufficient threshold pattern is that the adjacent differences \(U_R-U_G\) and \(U_S-U_R\) cross zero from below in that order. Increasing unconditional specialist advantage alone does not order those differences. A region can be empty or disconnected; report it rather than assigning a threshold by assumption.

## Which resource limits service

A tier has \(B\) sequence slots and \(M\) MiB of KV. Take one class of requests with prompt memory \(m_0<M/B\), constant decode rate \(r\), no setup time and capped length \(Z=\min(L,\ell)\), where \(E[Z]>0\). At arrival rate \(\lambda\), average slot use is \(\lambda E[Z]/r\) and average memory use is \(\lambda(m_0E[Z]+\gamma E[Z^2]/2)/r\). Serving every request requires the first to be at most \(B\) and the second at most \(M\). These are necessary fluid conditions. They ignore memory lost to admission limits and eviction. Memory is the tighter limit exactly when the time-average footprint of a visit exceeds the memory available per slot:

\[
m_0+\frac{\gamma}{2}\frac{E[Z^2]}{E[Z]}>\frac{M}{B}.
\]

The decode rate cancels. The left side is nondecreasing in the cap for any length distribution. At continuity points the derivative of \(E[Z^2]/E[Z]\) is \(P(L>\ell)(2\ell E[Z]-E[Z^2])/E[Z]^2\), which is nonnegative because \(Z\leq\ell\) gives \(E[Z^2]\leq\ell E[Z]\).

**Switch under rising load.** Suppose quality increases with the cap and the operator uses the largest cap that satisfies both conditions. Both uses increase with \(\lambda\) and with the cap, so the chosen cap falls as \(\lambda\) rises, and the footprint falls with it. The system can therefore pass from memory-limited to slot-limited service as load rises, but not back. If the footprint at the largest permitted cap is below \(M/B\), memory never limits service. With a fixed cap and request mix the ratio of memory use to slot use does not depend on \(\lambda\), so the same resource is the tighter one at every load.

When every request uses its full cap, the switch is at \(\ell^*=2(M/B-m_0)/\gamma\) and \(\lambda^*=rB/\ell^*\). Below \(\lambda^*\) the elasticity of the cap with respect to load is \(-(m_0+\gamma\ell/2)/(m_0+\gamma\ell)\), which lies strictly between \(-1\) and \(-1/2\). Above it the elasticity is \(-1\). Depth contracts proportionally more slowly while memory is the limit, contrary to the faster contraction proposed in the design.

Planning with mean length alone overstates memory-limited capacity by the factor \(1+\gamma\operatorname{Var}(Z)/(2m_0E[Z]+\gamma E[Z]^2)\) and has no effect on slot-limited capacity. The quadratic footprint and the role of the second moment in memory-limited stability are established in earlier work on LLM scheduling. The result here concerns how a chosen depth moves the system between the two limits.

The one-way switch is proved for one class. With several classes, or with a choice between tiers, the mix of prompts changes with load. In the development-data fluid program the specialist's memory use relative to its slot use fell and then rose again at the highest loads, when long prompts made up more of its work.

## Finite control calculation

Conditional on a fixed menu and a fixed number of complexity classes, the first two moments of visit duration, the joint referral moments and expected footprint suffice for the quadratic objective. Each choice is an arithmetic expression of these stored moments and the current state. One gate choice and three caps each for referral and direct specialist service give seven comparisons regardless of historical sample size. This argument concerns control arithmetic after the prompt score is available. Reading the prompt is not constant time. It proves exact maximization of the stated one-arrival priced comparison over its menu, not optimality of a stationary policy for the full stochastic control problem. Tail percentiles and goodput are outcomes of that policy, not alternative objectives used to select it.
