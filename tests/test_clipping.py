import pytest

from triage.clipping import clipping_effects
from triage.physics import StepLaw


def finish_times(lengths, law, prefill):
    t = prefill
    times = [None] * len(lengths)
    for step in range(1, max(lengths) + 1):
        t += law.step + law.slope * sum(length >= step for length in lengths)
        for i, length in enumerate(lengths):
            if length == step:
                times[i] = t
    return times


@pytest.mark.parametrize("slope, rescued", [(0, 0), (1, 1)])
def test_stepwise_crossings_and_lost_credit(slope, rescued):
    law = StepLaw(1, slope)
    full, clipped = [4, 6, 6, 6], [1, 6, 2, 6]
    correct = [True, True, True, False]
    deadlines = [21, 22, 3, 22]
    before = finish_times(full, law, 1)
    after = finish_times(clipped, law, 1)
    old_hits = sum(q and t <= d for q, t, d in zip(correct, before, deadlines))
    new_hits = sum(q and z == y and t <= d for q, z, y, t, d in zip(correct, full, clipped, after, deadlines))
    counts = clipping_effects(full=full, clipped=clipped, correct=correct, deadlines=deadlines, prefill=1, step_law=law)
    assert counts == {"rescued": rescued, "lost": 1, "formerly_late_clipped": 1}
    assert counts["rescued"] - counts["lost"] == new_hits - old_hits


def test_clipped_answer_cannot_rescue_itself():
    args = dict(full=[4], correct=[True], deadlines=[2], prefill=0, step_law=StepLaw(1, 1))
    assert clipping_effects(clipped=[1], **args) == {"rescued": 0, "lost": 0, "formerly_late_clipped": 1}
    with pytest.raises(ValueError):
        clipping_effects(clipped=[5], **args)
    with pytest.raises(ValueError):
        clipping_effects(clipped=[], **args)
