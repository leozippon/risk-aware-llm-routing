"""Choose a reasoning cap and an answer window for each arrival in a burst."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import benchmark, judge
from .deadline import Incumbent, max_output_cap
from .physics import DEFAULT_PREFILL_RATE, StepLaw


@dataclass(frozen=True)
class Offer:
    domain: str
    prompt_zero: int
    prompt_think: int
    deadline: float


# Within each domain, options are ordered by development-panel yield.
Menu = dict[str, list[tuple[int, int]]]
Scores = dict[str, dict[tuple[int, int], Fraction]]
REASONING_CAPS = (0, 512)


def fit_scores(dev_run: Path) -> Scores:
    """Order by exact development hit rate, breaking ties by shorter cap plus window."""
    scores = {}
    for domain, limit in benchmark.ANSWER_TOKENS.items():
        options = []
        panel = None
        for cap in REASONING_CAPS:
            rows = judge.read_cell(dev_run / "graded" / f"specialist-cap{cap}-{domain}.jsonl.gz")
            ids = {r["id"] for r in rows}
            if not ids or len(ids) != len(rows) or (panel is not None and panel != ids):
                raise ValueError(f"expected paired, unique development questions for {domain}")
            panel = ids
            window = 16
            while window <= limit:
                hits = sum(r["correct"] and r["answer_tokens"] <= window for r in rows)
                if hits:
                    options.append((-Fraction(hits, len(rows)), cap + bool(cap) + window, cap, window))
                window *= 2
        scores[domain] = {(cap, window): -loss for loss, _, cap, window in sorted(options)}
    return scores


def fit_menu(dev_run: Path) -> Menu:
    """Use the development ranking without consulting held-out outcomes."""
    return {domain: list(options) for domain, options in fit_scores(dev_run).items()}


def plan_wave(
    offers: Sequence[Offer],
    *,
    menu: Menu,
    guarded: bool,
    step_law: StepLaw,
    slots: int,
    pages: int,
) -> list[tuple[int, int] | None]:
    """Greedy in arrival order. The idle ablation ignores all other offers.

    All prefills precede decoding in the model. Each additional prefill
    pauses all earlier reservations. The two prompt templates have distinct
    lengths, so their feasible prefixes must be computed separately.
    """
    admitted: list[Incumbent] = []
    decisions = []
    elapsed = 0.0
    for offer in offers:
        bounds = {}
        decision = None
        for cap, window in menu[offer.domain]:
            prompt = offer.prompt_think if cap else offer.prompt_zero
            prefill = prompt / DEFAULT_PREFILL_RATE
            if prompt not in bounds:
                bounds[prompt] = max_output_cap(
                    admitted, prompt_tokens=prompt,
                    output_limit=max(REASONING_CAPS) + 1 + benchmark.ANSWER_TOKENS[offer.domain],
                    deadline=offer.deadline - elapsed, prefill=prefill,
                    slots=slots, pages=pages, step_law=step_law,
                )
            total = cap + bool(cap) + window
            if total <= bounds[prompt]:
                decision = (cap, window)
                if guarded:
                    elapsed += prefill
                    admitted = [Incumbent(j.tokens, j.remaining, j.deadline - prefill) for j in admitted]
                    admitted.append(Incumbent(prompt, total, offer.deadline - elapsed))
                break
        decisions.append(decision)
    return decisions
