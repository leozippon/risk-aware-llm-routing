# AI Writing Vocabulary, Rhetorical Clichés, and Solution Anti-Patterns to Avoid

This reference document governs all modeling, algorithm design, and manuscript writing in this project. Because our target outlet is *Manufacturing & Service Operations Management* (*M&SOM*) in the classic INFORMS Operations Research / Management Science tradition, we strictly avoid both **LLM-flavored prose clichés** and **AI-conference engineering design tropes**.

---

## 1. Empirical Excess-Vocabulary Blacklist (Academic Prose)

Grounded in large-scale corpus audits of post-2022 scientific writing—Kobak et al. (*Science Advances*, arXiv:2406.07016), Liang et al. (Stanford, *ICML* 2024, arXiv:2403.07183 & arXiv:2404.01268), Geng & Trotta (2024), and *Wikipedia: Signs of AI Writing* (`WP:AISIGNS`)—the words below exhibit 5x–35x excess frequency in LLM-generated text and must not appear in our manuscript or response letter.

### 1.1 Banned Verbs
- `delve` / `delving (into)` (~28x excess ratio)
- `underscore` / `underscoring` (~14x excess ratio)
- `showcase` / `showcasing` (~11x excess ratio)
- `orchestrate` / `orchestrating`
- `harness` / `harnessing`
- `leverage` / `leveraging`
- `foster`, `bolster`, `garner`, `streamline`, `elevate`, `empower`, `navigate`, `revolutionize`, `cultivate`, `unleash`, `unlock`
- `boast` / `boasting`
- `serve as` / `act as` / `stand as` (when used purely to avoid plain `is` or `are`)

**Classic OR/OM Replacements:** Use austere, exact mathematical and causal verbs: *model, formulate, prove, show, establish, characterize, bound, decompose, dominate, converge, reduce to, imply, estimate, test, compare*.

### 1.2 Banned Adjectives and Adverbs
- `meticulous` / `meticulously` (~35x excess ratio)
- `intricate` / `intricacies` / `intricately` (~11x excess ratio)
- `commendable` (~10x excess ratio)
- `pivotal`, `crucial`, `vital`, `paramount`, `indispensable`
- `multifaceted`, `holistic`, `seamless`, `overarching`, `nuanced`, `comprehensive`, `versatile`, `innovative`, `groundbreaking`, `transformative`
- `notable` / `notably`, `promising`, `profound`, `vibrant`, `steadfast`
- `robust` (never use as generic praise; use only in a formally defined statistical or worst-case optimization sense)

### 1.3 Banned Abstract Nouns and Pop-AI Metaphors
- `tapestry`, `testament`, `realm`, `landscape` (e.g., *in the rapidly evolving landscape of...*)
- `interplay`, `synergy`, `paradigm` / `paradigm shift`, `nexus`, `beacon`, `catalyst`, `cornerstone`
- Pop-cognitive or marketing labels: `System 1 / System 2`, `Elastic Intelligence`, `Cognitive Orchestration`, `North Star`, `Black Swan` (unless citing Taleb in finance), `brain` / `thinking` as anthropomorphic metaphors when a formal service-operations term (*generalist / specialist*, *triage / referral*, *service depth / diagnostic budget*) is exact.

---

## 2. Structural and Sentence-Level Rhetorical Clichés to Avoid

1. **Dangling Participial Tail Clauses (`-ing` Padding):**
   - *Avoid:* `"...reduces queue length by 18%, underscoring the importance of congestion-aware routing and paving the way for scalable deployment."`
   - *Rule:* State the quantitative or analytical fact and stop. Every causal claim belongs in a main clause or formal proposition.
2. **Negative Parallelisms:**
   - *Avoid:* `"It is not only X, but also Y"`, `"Not just a router, rather a holistic controller"`, `"Far from being a simple heuristic, ..."`.
3. **Compulsive Rule-of-Three Lists:**
   - *Avoid:* Mechanical triplets of adjectives or nouns (`"scalable, interpretable, and adaptive"`, `"efficiency, reliability, and fairness"`).
4. **False Continuum Phrases:**
   - *Avoid:* `"From X to Y"` rhetorical flourishes that do not define a mathematical interval.
5. **Meta-Discourse Filler & Formulaic Transitions:**
   - *Avoid:* `"It is worth noting that"`, `"Importantly,"`, `"Crucially,"`, `"Notably,"`, and mechanical paragraph openers (`"Furthermore,"`, `"Moreover,"`, `"Additionally,"`, `"Overall,"`).
6. **Synonym Rotation ("Elegant Variation"):**
   - *Avoid:* Calling the same object *router*, *dispatcher*, *scheduler*, *orchestrator*, and *controller* across adjacent paragraphs. In OR/MS writing, one mathematical object has **one fixed term and one symbol** throughout the paper.
7. **Typography Telltales:**
   - *Avoid:* Overuse of mid-sentence em-dashes (`—`) for dramatic pauses, and uniform `**Bold Phrase:** explanation` bullet blocks in place of connected analytical prose.

---

## 3. Overused AI/ML Solution & Architecture Clichés to Avoid

Classic *Operations Research*, *Management Science*, and *M&SOM* reviewers evaluate papers by **parsimony, structural insight, and causal transparency**, not engineering complexity. Avoid the following six AI-conference design anti-patterns:

### 3.1 Frankenstein Module Stacking (`Module A + Module B + Module C`)
- **Anti-Pattern:** Bolting together an off-the-shelf pre-trained neural encoder + an off-the-shelf uncertainty calibration wrapper + an off-the-shelf RL/bandit algorithm and claiming novelty in the pipeline combination.
- **Classic OR Rule:** Never add a predictive or learning module unless the core operational theorem fails without it. In a Minimal Viable Design, treat job characteristics (e.g., difficulty score or task class) as clean primitives first; isolate control structure from statistical estimation.

### 3.2 Contrived Acronyms and Marketing Box Diagrams
- **Anti-Pattern:** Naming a simple policy with a forced acronym (`SMART-LLM`, `NEURO-ROUTE`, `OERC`) and drawing a multi-colored 8-box "Framework Overview" figure full of arrows.
- **Classic OR Rule:** Name policies descriptively by their operational structure (e.g., *Congestion-Threshold Referral Policy*, *Variance-Adjusted Index Rule*, *Dynamic Service-Cap Policy*). Figures should plot **decision regions in state space**, **queueing topology**, or **empirical phase transitions**.

### 3.3 Black-Box Function Approximation & Heuristic Reward Shaping
- **Anti-Pattern:** Training a deep neural policy (DQN, PPO, IQN) on a low-dimensional queueing control problem using multi-term hand-tuned reward shaping (`w1 * acc - w2 * lat - w3 * entropy + w4 * load_bonus`).
- **Classic OR Rule:** Derive the structure of the optimal or asymptotically optimal policy analytically (threshold optimality, monotonicity, index decomposition, shadow-price characterization) directly from the exact objective and physical constraints.

### 3.4 Prompt-Engineering Tricks or LLM-as-a-Judge as Core Methodology
- **Anti-Pattern:** Elevating fragile prompt wording hacks, string-injection tricks, or uncalibrated LLM-as-a-judge scores into core methodological claims.
- **Classic OR Rule:** Keep operational mechanisms implementation-independent at the model level (e.g., *discretionary service cap* or *triage with noisy diagnostic signal*), and use deterministic, verifiable ground-truth evaluation (exact math equivalence, unit-test execution, multiple-choice ground truth) in experiments.

### 3.5 SOTA Leaderboard Tables Without Mechanism Isolation
- **Anti-Pattern:** Running 12 baselines across a giant table to claim a +1.5% composite score win without explaining *when* a simple heuristic is already optimal and *why* it breaks in specific regimes.
- **Classic OR Rule:** Compare against clairvoyant/fluid upper bounds and classic analytical rules ($c\mu$, JSQ, static triage, generalized $c\mu$), explicitly identifying **both** the regime where simple classical rules suffice and the exact structural condition (e.g., heavy-tailed memory accumulation or referral congestion) that induces regime reversal.

### 3.6 Predict-Then-Optimize Disconnection
- **Anti-Pattern:** Evaluating a predictor by MSE or $R^2$ in isolation and feeding point estimates into a deterministic rule.
- **Classic OR Rule:** Evaluate information precision strictly through its **operational value in the decision rule** (how estimation noise shifts thresholds, referral regions, and realized service-level performance).
