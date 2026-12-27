"""Isolate the effect of shortening answers in an otherwise unchanged decode batch."""

from collections.abc import Sequence

from .physics import StepLaw, _check_float, _check_int


def clipping_effects(
    *,
    full: Sequence[int],
    clipped: Sequence[int],
    correct: Sequence[bool],
    deadlines: Sequence[float],
    prefill: float,
    step_law: StepLaw,
) -> dict[str, int]:
    """Count changes in timely correctness after a common prefill.

    Cutting any token invalidates the answer. Formerly late clipped visits
    count regardless of correctness or whether the cut meets the deadline.
    Only uncut answers can gain credit from shorter overlapping service.
    """
    _check_float(prefill, "prefill")
    rescued = lost = formerly_late_clipped = 0
    for z, y, hit, deadline in zip(full, clipped, correct, deadlines, strict=True):
        _check_int(z, "full length", 1)
        _check_int(y, "clipped length")
        _check_float(deadline, "deadline")
        if y > z or type(hit) is not bool:
            raise ValueError("clipping cannot increase length and correctness must be boolean")
        base = prefill + step_law.step * z
        before = base + step_law.slope * sum(min(z, other) for other in full)
        if y < z:
            formerly_late_clipped += before > deadline
            lost += hit and before <= deadline
        elif hit and before > deadline:
            after = base + step_law.slope * sum(min(z, other) for other in clipped)
            rescued += after <= deadline
    return {"rescued": rescued, "lost": lost, "formerly_late_clipped": formerly_late_clipped}
