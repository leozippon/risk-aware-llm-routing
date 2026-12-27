# Architecture and evidence guide

The service chooses how much time and memory to spend on each answer. The immediate routing objective counts correct responses completed by the request deadline, divided by all arrivals. The planning model values correctness net of fallback and delay costs. A policy that improves one objective can lose on the other.

## Deadline decisions

The [live comparison](results/deadline-routing.md#live-results) found 35 timely correct responses per 96 offers for both immediate and adaptive service. Adaptive service finished every request on time, yet returned four fewer valid answers. The [clipping analysis](results/deadline-routing.md#who-can-benefit-from-clipping) measures how often shortening an answer helps other streams cross their deadlines and how often it destroys a timely correct answer.

1. [Admission](../src/triage/deadline.py) takes one replica's current token counts, residual caps and remaining deadlines. It computes the largest feasible total output reservation under a synchronous step law, serial prefill and paged KV. The [proof](theory-proofs.md#proposition-13-deadline-admission-on-one-replica) gives the assumptions needed for a guarantee. External HTTP dispatch and fitted speeds introduce uncertainty.
2. [Dispatch](../src/triage/dispatch.py) ranks thinking caps and final answer windows by development-panel yield. [Burst planning](../src/triage/wave.py) compares reserving short answers before upgrades with optimizing all offers jointly. If the individually best choices fit together at their full caps, the joint planner can certify optimality and skip the integer solver. [Deadline routing](results/deadline-routing.md) documents the model, sensitivity to speed and memory, and commands for live execution, replay and paired analysis.
3. [Answer replacement](../src/triage/rescue.py) treats an already available answer as a fallback. It combines paired correctness and output lengths with a separate distribution of available tokens. The [sharp bound and replay](results/answer-upgrades.md) explain why dependence changes the best reasoning cap and when direct specialist service performs better.

## Long-run planning

[Physics](../src/triage/physics.py) represents token throughput and the time a visit occupies a slot and KV pages. Mean KV demand depends on the second length moment and prompt-output correlation. The infinite-server variance involves the third moment. [Fluid optimization](../src/triage/fluid.py) solves a four-resource relaxation over model, reasoning and referral choices. The [phase maps](results/phase-diagram.md) describe the fitted breakpoints. The [packing counterexample](theory-proofs.md#replica-packing-cuts-and-counterexample) shows why aggregate slack can coexist with infeasible placements.

[Online policies](../src/triage/policy.py) use fluid prices or virtual work queues. Proposition 11 requires fully pooled service with special recovery. Proposition 12 bounds assigned fluid value and virtual backlog under fixed exact coefficients. The deployed policies also use rate feedback and risk adjustments. The [policy benchmark](results/policy-benchmark.md) reports their empirical behavior.

## Data and validation

[Benchmark construction](../src/triage/benchmark.py), [grading](../src/triage/judge.py) and [analysis](../src/triage/analysis.py) provide two disjoint 420-question panels spanning math, multiple choice and code. The [answer elicitation study](results/answer-elicitation.md) covers grading and format failures. Partition calibration and classification now use the same gate template.

[Serving](../src/triage/serving.py) manages vLLM, answer control and telemetry. [Live measurements](../src/triage/live.py) and [discrete-event simulation](../src/triage/simulation.py) support the earlier two-tier comparisons. Non-streaming calls expose response completion time only. The [allocator](results/allocator-physics.md) and [capacity](results/capacity-validation.md) reports document measured service behavior.

The [review map](revision-map.md) and [validation protocol](validation-protocol.md) distinguish the evidence from unresolved reviewer requests. Progress and source revisions are recorded in the [logbook](logbook/).
