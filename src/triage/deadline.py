"""Immediate admission at a synchronous decode boundary on one replica."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
import math
from operator import attrgetter

from .physics import StepLaw, _check_float, _check_int


@dataclass(frozen=True)
class Incumbent:
    """Current prompt plus generated tokens, remaining output cap and seconds left."""

    tokens: int
    remaining: int
    deadline: float

    def __post_init__(self) -> None:
        _check_int(self.tokens, "tokens")
        _check_int(self.remaining, "remaining", 1)
        if not math.isfinite(self.deadline):
            raise ValueError("deadline must be finite")


def max_output_cap(
    incumbents: Sequence[Incumbent],
    *,
    prompt_tokens: int,
    output_limit: int,
    deadline: float,
    prefill: float,
    slots: int,
    pages: int,
    step_law: StepLaw,
    page_tokens: int = 16,
) -> int:
    """Largest safe total output cap up to output_limit, or zero if admission fails.

    Deadlines are seconds from now. Prefill pauses all incumbents. Each survivor
    decodes one token per step and releases its pages after its last step. There
    is no eviction or waiting. Recheck before every subsequent insertion.

    All streams reaching their caps is the worst case for both pages and elapsed
    time. Scan distinct departure steps, using at most page_tokens residue bins
    per departure, independent of the output horizon.
    """
    _check_int(prompt_tokens, "prompt_tokens")
    _check_int(output_limit, "output_limit", 1)
    _check_int(slots, "slots", 1)
    _check_int(pages, "pages")
    _check_int(page_tokens, "page_tokens", 1)
    _check_float(prefill, "prefill")
    if not math.isfinite(deadline):
        raise ValueError("deadline must be finite")
    if len(incumbents) >= slots or deadline <= prefill:
        return 0

    # Use integer ticks so rounding a quotient cannot admit an extra token.
    # All input denominators are powers of two.
    times = (step_law.step, step_law.slope, prefill, deadline, *(i.deadline for i in incumbents))
    scale = max(t.as_integer_ratio()[1] for t in times)

    def ticks(t: float) -> int:
        numerator, denominator = t.as_integer_ratio()
        return numerator * (scale // denominator)

    step, slope = ticks(step_law.step), ticks(step_law.slope)
    pause = ticks(prefill)
    budget = ticks(deadline) - pause
    cap = min(output_limit, pages * page_tokens - prompt_tokens)
    whole, residue = divmod(prompt_tokens, page_tokens)
    counts = Counter([residue])
    residues = sorted({residue, *(i.tokens % page_tokens for i in incumbents)}, reverse=True)

    # Sweep backwards from the candidate running alone. Its decode time at x
    # is (step+slope)*x + slope*sum(min(x,d_i)), the minimum of affine pieces.
    # Its deadline therefore allows the largest cutoff over these pieces.
    completed = sum(i.remaining for i in incumbents)
    time_cap = (budget - slope * completed) // (step + slope)
    active = 0
    key = attrgetter("remaining")
    for d, group in groupby(sorted(incumbents, key=key, reverse=True), key):
        due = list(group)
        for job in due:
            blocks, residue = divmod(job.tokens, page_tokens)
            whole += blocks
            counts[residue] += 1
        active += len(due)
        completed -= d * len(due)
        time_cap = max(time_cap, (budget - slope * completed) // (step + slope * (active + 1)))

        # Every incumbent due at d pays the same extra slope*min(x,d).
        finish = pause + step * d + slope * (completed + active * d)
        slack = ticks(min(i.deadline for i in due)) - finish
        if slack < 0:
            return 0
        if slack < slope * d:
            cap = min(cap, slack // slope)

        # Page demand peaks immediately before a departure. Count the entire
        # departing group, including streams sharing the same last step.
        used = whole + sum(n * ((r + d + page_tokens - 1) // page_tokens) for r, n in counts.items())
        if used > pages:
            if used - (prompt_tokens + d + page_tokens - 1) // page_tokens > pages:
                return 0  # Incumbents overflow even after the candidate leaves.
            # Of the pages left after the whole blocks, give each stream q.
            # The extra pages go to the largest residues. The next residue
            # sets the last feasible step for this set of active streams.
            q, extra = divmod(pages - whole, active + 1)
            for r in residues:
                extra -= counts[r]
                if extra < 0:
                    cap = min(cap, q * page_tokens - r)
                    break

    return max(0, min(cap, time_cap))
