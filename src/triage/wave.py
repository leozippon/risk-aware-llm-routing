"""Reservation heuristic and offline benchmark for simultaneous deadline offers."""

from collections.abc import Sequence
from math import lcm

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .deadline import Incumbent, max_output_cap
from .dispatch import Offer, Scores, plan_wave
from .physics import DEFAULT_PREFILL_RATE, StepLaw


def reserve_first(
    offers: Sequence[Offer], *, scores: Scores, step_law: StepLaw, slots: int, pages: int
) -> list[tuple[int, int] | None]:
    """Reserve short outputs, then upgrade before any prefills are submitted.

    Rank once by the best standalone development gain per extra output token.
    This favors cheap improvements when decode capacity is scarce. Arrival
    order breaks ties. Every upgrade must preserve all remaining commitments.
    """
    def length(action):
        cap, window = action
        return cap + bool(cap) + window

    short = {domain: sorted(options, key=length) for domain, options in scores.items()}
    plans = plan_wave(offers, menu=short, guarded=True, step_law=step_law, slots=slots, pages=pages)
    reservations = {}
    priorities = {}
    for i, (offer, plan) in enumerate(zip(offers, plans, strict=True)):
        if plan is None:
            continue
        reservations[i] = (offer.prompt_think if plan[0] else offer.prompt_zero, length(plan))
        options = scores[offer.domain]
        for action, reward in options.items():
            x = length(action)
            p = offer.prompt_think if action[0] else offer.prompt_zero
            if reward <= options[plan] or x <= length(plan) or p + x > pages * 16:
                continue
            if p / DEFAULT_PREFILL_RATE + (step_law.step + step_law.slope) * x <= offer.deadline:
                ratio = (reward - options[plan]) / (x - length(plan))
                priorities[i] = max(ratio, priorities.get(i, 0))

    for i in sorted(priorities, key=priorities.get, reverse=True):
        offer = offers[i]
        others = [(p, z, offers[j].deadline) for j, (p, z) in reservations.items() if j != i]
        elapsed = sum(p for p, _, _ in others) / DEFAULT_PREFILL_RATE
        incumbents = [Incumbent(p, z, d - elapsed) for p, z, d in others]
        options = scores[offer.domain]
        bounds = {}
        for action in options:  # fit_scores orders by yield, then shorter output.
            if options[action] <= options[plans[i]]:
                break
            p = offer.prompt_think if action[0] else offer.prompt_zero
            if p not in bounds:
                bounds[p] = max_output_cap(
                    incumbents, prompt_tokens=p, output_limit=max(map(length, options)),
                    deadline=offer.deadline - elapsed, prefill=p / DEFAULT_PREFILL_RATE,
                    slots=slots, pages=pages, step_law=step_law,
                )
            if length(action) <= bounds[p]:
                plans[i] = action
                reservations[i] = (p, length(action))
                break
    return plans


def joint_plan(
    offers: Sequence[Offer], *, scores: Scores, step_law: StepLaw, slots: int, pages: int
) -> list[tuple[int, int] | None]:
    """Maximize development expected hits under worst-case completion constraints.

    The entire wave is available before any prefills. Tied objectives prefer
    fewer reserved output tokens. Decline means selecting no option for an offer.
    """
    options = []
    independent = {}
    for i, offer in enumerate(offers):
        best = None
        for (cap, window), score in scores[offer.domain].items():
            p = offer.prompt_think if cap else offer.prompt_zero
            x = cap + bool(cap) + window
            if score <= 0 or (p + x + 15) // 16 > pages:
                continue
            if p / DEFAULT_PREFILL_RATE + (step_law.step + step_law.slope) * x <= offer.deadline:
                rank = (-score, x, cap, window)
                if best is None or rank < best:
                    best = rank
                    independent[i] = len(options)
                options.append((i, (cap, window), p, x, score))

    def checked_plan(columns):
        plans: list[tuple[int, int] | None] = [None] * len(offers)
        selected = []
        for col in columns:
            i, action, p, x, _ = options[col]
            plans[i] = action
            selected.append(Incumbent(p, x, offers[i].deadline))
        if selected:
            pause = sum(job.tokens for job in selected) / DEFAULT_PREFILL_RATE
            candidate = selected.pop()
            bound = max_output_cap(
                selected, prompt_tokens=candidate.tokens, output_limit=candidate.remaining,
                deadline=candidate.deadline, prefill=pause, slots=slots, pages=pages, step_law=step_law,
            )
            if bound < candidate.remaining:
                return None
        return plans

    # The sum of individual maxima bounds every joint plan. If their shortest
    # maximizers fit together, they also minimize tokens among all optima.
    plans = checked_plan(independent.values())
    if plans is not None:
        return plans

    indices, _, prompts, lengths, rewards = zip(*options)
    owners, prompt, length = np.array(indices), np.array(prompts), np.array(lengths)
    choices = np.equal.outer(np.arange(len(offers)), owners)
    rows = [*choices, np.ones(len(options))]
    limits = [1] * len(offers) + [slots]

    for x in np.unique(length):
        # Allocate pages for the final step before releasing any completions.
        active = length >= x
        rows.append(active * ((prompt + x + 15) // 16))
        limits.append(pages)
        # Use milliseconds to keep time coefficients on the same scale as pages.
        work = 1000 * (prompt / DEFAULT_PREFILL_RATE + step_law.slope * np.minimum(x, length))
        for i in np.unique(owners[length == x]):
            # If i runs through x, its deadline also bounds completion of x.
            # When it doesn't, sum the largest permitted workloads for at
            # most 'slots' requests to deactivate this deadline constraint.
            through = choices[i] & active
            maxima = np.max(choices * np.where(through, 0, work), axis=1)
            upper = np.sort(maxima)[-slots:].sum()
            slack = 1000 * (offers[i].deadline - step_law.step * x)
            big_m = max(0.0, upper - slack)
            rows.append(work + big_m * through)
            limits.append(slack + big_m)

    # A one-unit advantage in total hits dominates every token-count difference.
    scale = lcm(*(r.denominator for r in rewards))
    hits = np.array([int(r * scale) for r in rewards])
    cost = length - hits * (1 + len(offers) * length.max())
    result = milp(
        cost, integrality=1, bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(rows), -np.inf, limits),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise RuntimeError(f"joint wave optimization failed: {result.message}")
    # A solver's feasibility tolerance can hide a missed deadline.
    plans = checked_plan(np.flatnonzero(result.x > 0.5))
    if plans is None:
        raise RuntimeError("joint wave optimizer returned an infeasible plan")
    return plans
