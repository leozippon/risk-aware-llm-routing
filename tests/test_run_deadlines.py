import importlib.util
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import pytest

from triage.dispatch import Offer
from triage.physics import StepLaw

script = Path(__file__).resolve().parents[1] / "scripts" / "run-deadlines.py"
spec = importlib.util.spec_from_file_location("run_deadlines", script)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_policy_selection_retains_defaults_and_rejects_duplicates():
    required = ["--dev-run", "dev"]
    defaults = runner.parse_args(required)
    assert defaults.waves == 6 and defaults.seed == 42
    assert defaults.policies == ("cap0", "cap512", "idle", "guarded")
    names = ["cap0", "guarded", "reserve-first", "joint"]
    assert runner.parse_args([*required, "--policies", *names]).policies == names
    with pytest.raises(SystemExit) as exc:
        runner.parse_args([*required, "--policies", *names, "joint"])
    assert exc.value.code == 2


@pytest.mark.parametrize("policy", ["reserve-first", "joint"])
def test_wave_planners_use_development_scores(policy):
    offers = [Offer("math", 16, 12, 1), Offer("math", 16, 12, 0.01)]
    scores = {"math": {(0, 32): Fraction(4, 5), (0, 16): Fraction(1, 5)}}
    assert runner.choose_plans(offers, policy, StepLaw(.02, .001), scores) == [(0, 32), None]


def test_deadline_denominator_and_coverage():
    rows = [
        {"declined": False, "correct": True, "deadline_s": 2, "delay_s": 2, "completion_tokens": 4},
        {"declined": False, "correct": True, "deadline_s": 6, "delay_s": 7, "completion_tokens": 5},
        {"declined": False, "correct": False, "deadline_s": 12, "delay_s": 1, "completion_tokens": 6},
        {"declined": True, "correct": False, "deadline_s": 2, "completion_tokens": 0},
    ]
    result = runner.summarize([{"rows": rows, "decision_s": 0.1, "wall_s": 7}])
    assert result["correct_on_time_share"] == 0.25
    assert result["coverage"] == 0.75
    assert result["misses_including_declines"] == 2
    assert result["wrong_on_time"] == 1
    assert result["generated_tokens"] == 15


def test_clipped_request_and_offline_grading(monkeypatch, tmp_path):
    clock = 0.0
    monkeypatch.setattr(runner, "perf_counter", lambda: clock)

    class Prompt:
        end, eos, stops, blocked = 1, 2, (2,), (3,)

        def render(self, question, domain, thinking):
            return [4, 1] if thinking else [4, 1, 5]

        def cue_ids(self, domain, cap):
            return [6]

    class Client:
        prompt = Prompt()
        tier = "specialist"

        def complete(self, body, domain):
            assert body["max_tokens"] == 16
            assert body["vllm_xargs"]["triage_final"] == 16
            return {
                "completion_tokens": 3, "reasoning_tokens": 0, "answer_tokens": 3,
                "answer_window_full": False, "parse_status": "valid", "answer": "2",
            }

    def plan(offers, **kwargs):
        nonlocal clock
        clock += 0.02
        assert kwargs["guarded"]
        assert offers[0].prompt_zero == 3
        assert offers[0].prompt_think == 2
        return [(0, 16), None]

    monkeypatch.setattr(runner, "plan_wave", plan)
    sample = [{"id": i, "question": "1+1", "domain": "math"} for i in ("a", "b")]
    with ThreadPoolExecutor(2) as pool:
        batch = runner.serve(Client(), pool, sample, [2, 6], "guarded", StepLaw(.02, .001), {})
    runner.grade(batch, {"a": {"answer": "2"}}, tmp_path)
    first, second = batch["rows"]
    assert batch["decision_s"] == first["submitted_s"] == first["delay_s"] == 0.02
    assert first["correct"] and "answer" not in first
    assert second["declined"] and not second["correct"]
