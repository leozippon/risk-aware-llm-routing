"""Per-replica admission compared with direct synchronous token execution."""

import math
from random import Random

import pytest

from triage.deadline import Incumbent, max_output_cap
from triage.physics import StepLaw


def _stepwise(incumbents, *, prompt_tokens, output_limit, deadline, prefill, slots, pages, step_law, page_tokens):
    """Try every candidate length, checking each step before any page releases."""
    best = 0
    for cap in range(1, output_limit + 1):
        jobs = [*incumbents, Incumbent(prompt_tokens, cap, deadline)]
        elapsed = prefill
        for k in range(1, max(i.remaining for i in jobs) + 1):
            active = [i for i in jobs if i.remaining >= k]
            used = sum(math.ceil((i.tokens + k) / page_tokens) for i in active)
            elapsed += step_law.step + step_law.slope * len(active)
            if len(active) > slots or used > pages or any(elapsed > i.deadline for i in active):
                break
        else:
            best = cap
    return best


def test_random_snapshots_match_token_execution() -> None:
    rng = Random(97)
    for _ in range(1000):
        jobs = [
            Incumbent(rng.randrange(31), rng.randint(1, 13), rng.randint(1, 100) / 4)
            for _ in range(rng.randint(0, 5))
        ]
        # Binary fractions make the step-by-step reference clock exact.
        args = dict(
            prompt_tokens=rng.randrange(31),
            output_limit=rng.randint(1, 19),
            deadline=rng.randint(1, 100) / 4,
            prefill=rng.randrange(8) / 4,
            slots=rng.randint(1, 8),
            pages=rng.randint(0, 40),
            step_law=StepLaw(rng.randint(1, 4) / 4, rng.randrange(4) / 8),
            page_tokens=rng.choice([1, 3, 4, 8, 16]),
        )
        assert max_output_cap(jobs, **args) == _stepwise(jobs, **args)


def test_incumbent_slack_charges_prefill_and_only_shared_steps() -> None:
    args = dict(prompt_tokens=5, output_limit=20, deadline=40, prefill=1, slots=2, pages=20, step_law=StepLaw(1, 1))
    # Five steps alone cost 10. With prefill, three shared steps cost 14.
    assert max_output_cap([Incumbent(9, 5, 14)], **args) == 3
    assert max_output_cap([Incumbent(9, 5, math.nextafter(14, 0))], **args) == 2
    assert max_output_cap([Incumbent(9, 5, 16)], **args) == 17
    assert max_output_cap([Incumbent(9, 5, 11)], **args) == 0


def test_simultaneous_departures_use_pages_through_the_last_step() -> None:
    args = dict(prompt_tokens=14, output_limit=50, deadline=100, prefill=0, slots=3, step_law=StepLaw(1, 0))
    jobs = [Incumbent(13, 3, 3), Incumbent(14, 3, 3)]
    # At step three the incumbents use 1+2 pages and the candidate needs 2.
    assert max_output_cap(jobs, pages=4, **args) == 2
    assert max_output_cap(jobs, pages=5, **args) == 50
    assert max_output_cap(jobs, pages=2, **args) == 0


def test_spare_pages_on_separate_replicas_cannot_be_pooled() -> None:
    args = dict(prompt_tokens=5, output_limit=1, deadline=1, prefill=0, step_law=StepLaw(1, 0), page_tokens=1)
    # Two replicas each have four pages free at the first step. A new
    # six-page sequence fits the pooled relaxation but neither replica.
    job = Incumbent(5, 1, 1)
    assert max_output_cap([job, job], slots=4, pages=20, **args) == 1
    assert max_output_cap([job], slots=2, pages=10, **args) == 0


def test_invalid_bounds_fail_explicitly() -> None:
    args = dict(prompt_tokens=0, deadline=1, prefill=0, slots=1, pages=1, step_law=StepLaw(1, 0))
    with pytest.raises(ValueError, match="output_limit"):
        max_output_cap([], output_limit=0, **args)
    with pytest.raises(ValueError, match="remaining"):
        Incumbent(1, 0, 2)
    with pytest.raises(ValueError, match="deadline"):
        Incumbent(1, 1, float("nan"))


def test_wave_prefills_and_shared_steps_protect_prior_offers():
    from triage.dispatch import Offer, plan_wave

    # Each job fits by itself. Together they require 16 * 3s plus both prefills.
    offer = Offer("math", 100, 97, 48.01)
    args = dict(step_law=StepLaw(1, 1), slots=2, pages=100, menu={"math": [(0, 16)]})
    assert plan_wave([offer, offer], guarded=False, **args) == [(0, 16)] * 2
    assert plan_wave([offer, offer], guarded=True, **args) == [(0, 16), None]
