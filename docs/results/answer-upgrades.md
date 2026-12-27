# When to replace a gate answer before a deadline

Suppose the router already has a gate answer it can return on time. A specialist may correct it or spoil it. Paired evaluations tell us which happened and how long each answer was. Separate serving records suggest how many tokens the specialist could deliver. How much can the router gain without knowing which requests receive the shortest budgets?

In a replay using 12-second windows from the [archived burst](policy-benchmark.md), choosing caps under adverse dependence raised worst-case accuracy from 27.38% to 37.38% relative to choosing under independence. Under independence the same change reduced accuracy from 38.76% to 37.38%. Direct specialist service reached 37.62% under either evaluation. The replay gives little reason to run a gate solely to keep a backup.

## Sharp gain from an upgrade

Fix the information available at launch and a specialist reasoning cap \(\ell\). Let \(Z\) be the positive integer number of required output tokens including the final answer, \(M\) an observable completion mark, and \(D=Q_s-Q_g\in\{-1,0,1\}\) the difference in binary correctness. The router knows the finite joint law of \((Z,M,D)\) and the finite marginal law of the remaining integer token budget \(B\ge0\). Allow every coupling of those laws. The router may randomize using \((Z,M,B)\) on completion, but cannot observe \(D\). It keeps the gate answer whenever \(Z>B\).

[Signed Rescue Routing](https://arxiv.org/abs/2609.07786) uses the difference between correction and harm probabilities under a referral budget. [Frank, Nelsen and Schweizer](https://doi.org/10.1007/BF00569989) give sharp distribution bounds under unknown dependence. Here the router also chooses which completed answers to accept under uncertain service.

For each cell \(c=(z,m)\) define \(p_c^\pm=P((Z,M)=c,D=\pm1)\) and
\[
E_\ell(t)=\sum_{c:\,z\le t}[p_c^+-p_c^-]_+,\qquad F_<(t)=P(B<t).
\]
The maximum worst-case gain over keeping the gate is
\[
V_\ell=\max_{t\ge0}\{E_\ell(t)-F_<(t)\}.
\]
Take a maximizing integer \(t\). Accept exactly the on-time cells with \(z\le t\) and \(p_c^+>p_c^-\). Equality \(Z=B\) counts as on time. A sorted scan finds the cutoff offline and a table lookup implements the rule.

Proof. With unlimited service the selected cells earn \(E_\ell(t)\). A loss requires \(B<Z\le t\) and costs at most one. This proves the lower bound.

For the reverse bound, set aside the smaller of the two masses from each sign in each cell. Give each matched pair the same conditional budget distribution so that any selector earns zero on these pairs. An adversary first allocates budgets to hide the remaining positive mass by matching each unit of demand \(z\) to a budget \(b<z\). For any subset of demands with largest value \(t\), the eligible budgets are exactly \(b<t\). Including the entire prefix through \(t\) maximizes its deficit. By the max-flow min-cut theorem the unmatched mass is the largest such deficit, \(V_\ell\), including the option of zero. Assign the remaining budgets proportionally across all residual mass, including the set-aside pairs. The exposed positive mass contributes at most \(V_\ell\), and negative excess cannot help. This coupling bounds even selectors that see \(B\) on completion. ∎

For evaluation, freeze a deterministic acceptance set \(A\) of cells before seeing the test sample. Define \(P_\pm(S)=P((Z,M)\in A,D=\pm1,Z\in S)\). The sharp worst-case gain of this rule is
\[
\max_t\{P_+([0,t])-P(B<t)\}
-\min_t\{P_-([0,t))+P(B\ge t)\}.
\]
Include zero and a cut beyond both supports. The first term is the same prefix deficit for accepted corrections. The second is the maximum mass of accepted harms matchable to \(b\ge z\), by the reverse cut. Both optima hold together. Give accepted corrections the smallest budgets and accepted harms the largest, splitting atoms as needed. Moving a correction to a smaller budget or a harm to a larger one preserves its respective matching opportunity. Rejected and neutral rows absorb the rest. This formula applies to a fixed cell rule whose only budget test is timely completion.

## Reservation cost and the switch between caps

Suppose [Proposition 13](../theory-proofs.md#proposition-13-deadline-admission-on-one-replica) permits at most \(x_\ell^*\) output tokens for the relevant prompt. Reserve \(r\le x_\ell^*\) at deterministic, nonnegative, nondecreasing cost \(C_\ell(r)\), with zero cost for keeping the gate. Assume reservation only censors completions beyond \(r\), leaves the underlying laws unchanged and incurs the full cost even after early completion. A separate interruption or earlier external deadline may reduce \(B\). If the replica model guarantees the entire reservation, the shortfall probability vanishes through \(r\).

For fixed \(r\), the matching proof restricts the prefix maximum to \(t\le r\). Replacing \(r\) by its maximizing \(t\) cannot increase cost. Hence the optimum over deterministic launch choices, including no launch, is
\[
\max\left\{0,\ \max_{\ell,\,1\le t\le x_\ell^*}
  \{E_\ell(t)-C_\ell(t)-F_<(t)\}\right\}.
\]
The timeout must be enforceable without changing the answer process before it. Forcing an earlier final answer changes the specialist action and requires its own panel law.

For a common binary budget \(B\in\{l,h\}\), \(0\le l<h\), write \(q=P(B=l)\). Hold the panel laws, marks, costs and ceilings fixed as \(q\) varies. Optimize the cap first at each horizon \(u\) by setting \(A(u)=\max\{0,\max_{\ell,\,1\le t\le\min(u,x_\ell^*)}(E_\ell(t)-C_\ell(t))\}\), ignoring empty menus. The value is \(\max\{A(l),A(h)-q\}\). The penalty is zero through \(l\), then \(q\) through \(h\), then one. Horizons beyond \(h\) cannot improve on keeping the gate. If \(0<A(h)-A(l)<1\), the high-horizon plan wins below that difference and the low-horizon plan above it, with a tie at equality. A switch of reasoning cap requires different optimizers. For example, with zero cost and no binding ceiling, the development math panel gives \(A(128)=7/150\) at cap zero and \(A(1152)=56/150\) at cap 1,024 using the two budget buckets below. The switch occurs at \(49/150\).

## Replay and sensitivity

The [evaluation script](../../scripts/evaluate-rescue.py) pairs gate cap zero with all six specialist caps on each of the [420 development and 420 disjoint held-out questions](answer-elicitation.md). It chooses one cap per domain on development data and freezes the selector. Marks indicate an invalid gate parse or confidence below 0.5, and specialist parse validity. Lengths map to the smallest budget support point that can serve them, with a separate overflow bucket. This preserves timely completion for each supported budget and restricts the selector to coarse length information. Unseen cells default to keeping the gate for the fitted selectors. The replay charges no reservation cost.

The archived scheduler log records exceptions. For throughput, we use roughly 100 ms specialist token counters and running counts from all five policies in the 24-slot live burst. Tile seconds 160 through 210 from burst onset with complete, nonoverlapping windows of width \(w\). Require positive running counts at every scrape including the endpoints' bracketing samples. Linearly interpolate both series and round \(w\Delta\text{tokens}/\int N(s)\,ds\) down to a multiple of 16. Weight each eligible window equally. The 2, 6 and 12 s laws contain 123, 39 and 19 windows spanning 64–96, 224–288 and 480–560 tokens.

Each entry gives held-out accuracy in percent under the worst coupling / independence. Robust and direct choose caps for worst-case accuracy. Signed chooses under independence and accepts positive cells. The same-cap column applies signed acceptance to the robust caps. Replace takes every on-time specialist answer. Restricting replacement to valid parses gives the same rows here. Direct receives credit for the gate time saved, \(\lfloor 40 Z_g/60\rfloor\) specialist tokens at illustrative decode rates. The variable scenario assigns equal probability to 128, 1,152, 2,176 and 4,224 tokens.

| Budget | Robust | Signed | Same cap | Replace | Direct |
|---|---:|---:|---:|---:|---:|
| 2 s proxy | 32.14 / 32.14 | 31.90 / 32.16 | 31.90 / 32.16 | 31.90 / 32.39 | 35.24 / 35.53 |
| 6 s proxy | 36.19 / 36.19 | 36.19 / 36.48 | 36.19 / 36.48 | 36.19 / 36.72 | 37.38 / 37.58 |
| 12 s proxy | 37.38 / 37.38 | 27.38 / 38.76 | 37.38 / 37.38 | 37.38 / 37.61 | 37.62 / 37.62 |
| Variable | 37.98 / 42.74 | 25.24 / 48.10 | 37.74 / 45.42 | 37.74 / 45.42 | 40.83 / 45.60 |

At 12 s the robust cap was zero throughout. Signed chose 512 on math and multiple choice and zero on code. Holding caps fixed removed the 10-point worst-case difference. Keeping the gate earned 23.57% and confidence referral earned 26.90% across these rows. With fixed budgets of 128, 640, 1,152, 2,176, 4,224 and 9,216 tokens, robust and valid-only replacement tied at 34.05%, 46.19%, 58.57%, 68.57%, 73.81% and 82.62%. Direct earned 36.90%, 46.19%, 58.33%, 68.33%, 76.90% and 82.62%.

Each policy can face a different adverse coupling within each domain. These empirical bounds hold the margins fixed and give no sampling guarantee. The throughput proxy reuses held-out traffic, conditions on occupied slots and reflects the old policies. It can miss idle periods between scrapes and cannot establish a new request's service budget. The replay omits queue feedback and prefill costs.

Set the first two variables to the graded panel run directories and the last to the archived 24-slot routing benchmark file.

```bash
python3 scripts/evaluate-rescue.py --dev "$DEV_RUN" --heldout "$HELDOUT_RUN" --benchmark "$BURST_BENCHMARK"
```
