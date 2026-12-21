import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from triage.stage1 import live
from triage.stage1.inference import ProtocolError
from triage.stage2 import analysis, answer, collect, grading, inference, panel

JUDGE = os.getenv("ROUTING_STAGE1_JUDGE_TEST_RUNTIME", "")
QWEN3 = os.getenv("ROUTING_QWEN3_TEST_SNAPSHOT", "")


class Tokenizer:
    # One token per character plus synthetic control IDs, as in the Stage 1 tests.
    special = {"<think>": 2001, "</think>": 2002, "<|im_end|>": 2003, "<|endoftext|>": 2004, "<|im_start|>": 2005}
    eos_token_id = 2003
    all_special_tokens = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]
    all_special_ids = [2003, 2004, 2005]

    def encode(self, text, *, add_special_tokens):
        ids = []
        while text:
            marker = next((m for m in self.special if text.startswith(m)), None)
            ids.append(self.special[marker] if marker else ord(text[0]))
            text = text[len(marker or text[0]):]
        return ids

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        inverse = {token: marker for marker, token in self.special.items()}
        return "".join(inverse.get(token, chr(token)) for token in ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        suffix = "" if enable_thinking else "<think>\n\n</think>\n\n"
        return "\n".join(m["content"] for m in messages) + "<|im_start|>assistant\n" + suffix


class Logits(dict):
    def __setitem__(self, key, value):
        for token in key if isinstance(key, list) else [key]:
            super().__setitem__(token, value)

    def fill_(self, value):
        for token in self:
            super().__setitem__(token, value)


@pytest.fixture
def prompt():
    return inference.Prompt(Tokenizer(), "qwen3")


def ids(text):
    return [ord(c) for c in text]


def simulate(prompt, body, wanted):
    """Decode greedily: the model prefers its next scripted token, the native budget closes reasoning at the cap.

    The script advances only on free steps, not while the processor forces a token.
    """
    params = SimpleNamespace(extra_args=body["vllm_xargs"], thinking_token_budget=body.get("thinking_token_budget"))
    control = inference.AnswerControl(*inference._processor_params(params), prompt.decode)
    vocabulary = {*range(32, 127), ord("\n"), *Tokenizer.special.values()}
    output, position = [], 0
    cap = body["vllm_xargs"]["stage2_cap"]
    while len(output) < body["max_tokens"] and (not output or output[-1] not in prompt.stops):
        if cap and prompt.end not in output and len(output) == cap:
            output.append(prompt.end)
            continue
        want = wanted[position] if position < len(wanted) else ord("x")
        logits = control(output, Logits({token: float(token == want) for token in vocabulary}))
        output.append(max(logits, key=logits.get))
        position += sum(x > -math.inf for x in logits.values()) > 1
    return output, control


def response(body, output, logprob=-0.1):
    return {"model": body["model"], "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(output)},
            "choices": [{"prompt_token_ids": body["prompt"], "token_ids": output, "finish_reason": "stop",
                         "logprobs": {"tokens": [f"token_id:{t}" for t in output], "token_logprobs": [logprob] * len(output)}}]}


def test_parser_is_strict():
    assert answer.parse("math", "> \\boxed{-6/8} </answer>\n") == ("valid", "-3/4")
    assert answer.parse("math", ">12</answer>") == ("valid", "12")
    assert answer.parse("mc", ">(C)</answer>") == ("valid", "C")
    assert answer.parse("code", "print(1)\n```") == ("valid", "print(1)")
    for domain, content in (("math", ">3/4"), ("math", ">x = 3</answer>"), ("math", ">1, 2</answer>"),
                            ("math", ">3</answer> or 4"), ("mc", ">B or C</answer>"), ("mc", ">K</answer>"),
                            ("mc", "C</answer>"), ("code", "\n```")):
        assert answer.parse(domain, content)[0] != "valid", (domain, content)


@pytest.mark.skipif(not QWEN3, reason="set ROUTING_QWEN3_TEST_SNAPSHOT to a local dense Qwen3 snapshot")
def test_forced_openings_end_on_a_token_boundary():
    # A forced opening must be a token prefix of the answers the model writes unforced, or the model cannot
    # continue naturally: "<answer>A" is "<", "answer", ">A" in Qwen3, so a forced ">" broke every letter.
    prompt = inference.Prompt.load(Path(QWEN3))
    answers = {"math": ["<answer>12</answer>", "<answer>-3/4</answer>", "<answer>\\boxed{5}</answer>"],
               "mc": [f"<answer>{letter}</answer>" for letter in "ABCDEFGHIJ"],
               "code": ["```python\nimport sys\n```", "```python\ndef main():\n    pass\n```", "```python\n# read\n```"]}
    for domain, texts in answers.items():
        for cap in (0, 512):
            cue = prompt.cue_ids(domain, cap)
            for text in texts:
                natural = ("\n\n" if cap else "") + text  # Qwen3 writes a blank line after closed reasoning.
                assert prompt.tokenizer.encode(natural, add_special_tokens=False)[:len(cue)] == cue, (domain, cap, text)


def test_exact_grades_and_unparsed_answers():
    assert answer.grade("math", "valid", "3/4", {"answer": "3/4"}, "unused")["correct"]
    assert not answer.grade("math", "valid", "1/2", {"answer": "3/4"}, "unused")["correct"]
    assert not answer.grade("mc", "valid", "A", {"answer": "B"}, "unused")["correct"]
    assert answer.grade("code", "unclosed", None, {"cases": []}, "unused") == {"correct": False, "grade": "unparsed"}


def test_judge_failure_stops_grading(tmp_path):
    with pytest.raises(RuntimeError, match="could not score"):
        answer.grade("code", "valid", "print(1)", {"cases": [{"input": "", "output": "1\n"}]}, tmp_path / "missing")


def test_grading_fits_the_cpu_quota(tmp_path):
    # The Zenith failure: a 12 to 14 CPU quota under an affinity mask that lists the host's CPUs.
    listed = len(os.sched_getaffinity(0))
    assert collect.usable_cpus(tmp_path) == listed
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu/cpu.cfs_quota_us").write_text("50000\n")
    (tmp_path / "cpu/cpu.cfs_period_us").write_text("100000\n")
    assert collect.usable_cpus(tmp_path) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert collect.usable_cpus(tmp_path) == listed
    (tmp_path / "cpu.max").write_text("250000 100000\n")
    assert collect.usable_cpus(tmp_path) == min(listed, 2)


@pytest.mark.skipif(not JUDGE, reason="set ROUTING_STAGE1_JUDGE_TEST_RUNTIME to a provisioned WASI runtime")
def test_code_is_graded_by_the_sandboxed_tests():
    label = {"cases": [{"input": "17 25\n", "output": "42\n"}, {"input": "3 -8\n", "output": "-5\n"}]}
    right = answer.grade("code", "valid", "print(sum(map(int, input().split())))", label, JUDGE)
    wrong = answer.grade("code", "valid", "print(42)", label, JUDGE)
    looping = answer.grade("code", "valid", "while True:\n    pass", label, JUDGE)
    assert right == {"correct": True, "grade": "accepted", "passed_tests": 2}
    assert wrong == {"correct": False, "grade": "wrong_answer", "passed_tests": 1}
    assert looping == {"correct": False, "grade": "time_limit", "passed_tests": 0}


def test_forced_answer_after_the_cap(prompt):
    body = inference.request(prompt, "What is 3 over 4?", "math", "gate", 512)
    output, _ = simulate(prompt, body, ids("a") * 512 + ids(">3/4</answer>more"))
    cue = prompt.cue_ids("math", 512)
    assert output == ids("a") * 512 + [prompt.end] + cue + ids(">3/4</answer>") + [prompt.eos]
    row = inference.decode(response(body, output), body, prompt, "math", 0.0)
    assert (row["parse_status"], row["answer"], row["reasoning_tokens"], row["reasoning_truncated"]) == ("valid", "3/4", 512, True)
    assert row["low_decile_confidence"] == pytest.approx(math.exp(-0.1)) and row["unresolved"] is False


def test_masks_and_the_answer_window(prompt):
    body = inference.request(prompt, "Add two numbers.", "code", "specialist", 0)
    output, control = simulate(prompt, body, [prompt.eos, prompt.end] + ids("1") * 5000)
    final = answer.ANSWER_TOKENS["code"]
    assert len(output) == final and output[-1] == prompt.eos and prompt.end not in output
    assert output[len(prompt.cue_ids("code", 0))] != prompt.eos  # EOS before a close is masked.
    row = inference.decode(response(body, output), body, prompt, "code", 0.0)
    assert row["parse_status"] == "unclosed" and row["answer_window_full"] and "unresolved" not in row
    reasoning = inference.AnswerControl(4, 64, prompt.end, prompt.eos, prompt.stops, prompt.blocked, [10], "x", "y", None)
    logits = reasoning([65], Logits({token: 1.0 for token in (65, prompt.end, *prompt.stops, *prompt.blocked)}))
    assert logits[prompt.end] == 1 and all(logits[t] == -math.inf for t in (*prompt.stops, *prompt.blocked))


def test_decode_rejects_a_missing_answer_opening(prompt):
    body = inference.request(prompt, "Pick one.", "mc", "gate", 0)
    with pytest.raises(ProtocolError):
        inference.decode(response(body, ids("B</answer>") + [prompt.eos]), body, prompt, "mc", 0.0)
    params = SimpleNamespace(extra_args=body["vllm_xargs"], thinking_token_budget=512)
    with pytest.raises(ValueError):
        inference._processor_params(params)  # The native budget must match the cap.


def synthetic_rows(count):
    math_source = next(s for s in panel.SOURCES if s.component == "math")
    mc_source = next(s for s in panel.SOURCES if s.component == "mc")
    for i in range(count):
        yield math_source, i, {"problem": f"Compute item {i}.", "level": "Level 4", "solution": f"\\boxed{{{i}}}"}
        yield mc_source, i, {"question_id": i, "question": f"Which option {i}?", "options": ["w", "x", "y", "z"],
                             "answer_index": 1, "answer": "B", "category": "physics", "src": "ori_mmlu-physics"}
    yield math_source, count, {"problem": "Compute item 0.", "level": "Level 4", "solution": "\\boxed{0}"}  # A duplicate.


def test_heldout_split_is_isolated(tmp_path):
    stage1 = [{"id": "old", "question": f"Compute item {i}."} for i in range(6)]
    built = panel.build_panel(synthetic_rows(10), stage1, {"math": 4, "mc": 3, "code": 0})
    heldout = {row["id"]: row for row in built.questions["heldout"]}
    dev = {row["id"]: row for row in built.questions["dev"]}
    assert len(heldout) == len(dev) == 7 and not heldout.keys() & dev.keys()
    assert all(int(row["question"].split()[-1][:-1]) >= 6 for row in heldout.values() if row["domain"] == "math")
    assert built.manifest["exclusions"] == {"math/duplicate_question": 1}

    directory = panel.write_panel(tmp_path / "panel", built, {"stage1.jsonl": b"{}\n"}).parent
    (directory / "heldout").chmod(0)  # Dev collection never opens the held-out directory.
    try:
        questions, _ = panel.load_questions(directory)
        labels, _ = panel.load_labels(directory)
        assert [row["id"] for row in questions] == list(dev) and labels.keys() == dev.keys()
        with pytest.raises(PermissionError):
            panel.load_questions(directory, heldout=True)
    finally:
        (directory / "heldout").chmod(0o700)
    assert [row["id"] for row in panel.load_questions(directory, heldout=True)[0]] == list(heldout)
    (directory / "dev" / "questions.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="manifest"):
        panel.load_questions(directory)
    with pytest.raises(ValueError, match="not empty"):
        panel.write_panel(directory, built, {})


def test_resume_copies_only_complete_cells_of_the_same_plan(tmp_path, capsys):
    questions = [{"id": f"{domain}{i}", "domain": domain, "question": "q"} for domain in answer.DOMAINS for i in range(2)]
    plan = collect.make_plan("dev", questions, {}, {tier: tier for tier in inference.TIERS})
    changed = json.loads(json.dumps(plan))
    changed["protocol"]["open"]["math"] = "<answer>"  # A new math answer format.
    prior, dest, other = tmp_path / "prior", tmp_path / "dest", tmp_path / "other"
    for run, run_plan in ((prior, plan), (dest, plan), (other, changed)):
        for kind in ("cells", "graded"):
            (run / kind).mkdir(parents=True)
        (run / "plan.json").write_text(json.dumps(run_plan))

    class Client:
        def __init__(self):
            self.calls = []

        def generate(self, question, domain, cap):
            self.calls.append((domain, cap))
            return {"parse_status": "valid"}

    first = Client()
    collect.run_tier(first, questions, [("gate", 0, "mc"), ("gate", 512, "math")], prior, 4)
    assert sorted(first.calls) == [("math", 512)] * 2 + [("mc", 0)] * 2
    (prior / "cells" / "gate-cap8192-code.jsonl.gz.tmp").write_bytes(b"partial")  # A cell cut off mid-write.
    assert collect.resume_cells(prior, dest, questions) == ["gate-cap0-mc", "gate-cap512-math"]
    rows = grading.read_cell(dest / "cells" / "gate-cap0-mc.jsonl.gz")
    assert [(r["id"], r["tier"], r["cap"]) for r in rows] == [("mc0", "gate", 0), ("mc1", "gate", 0)]
    assert collect.resume_cells(prior, other, questions) == ["gate-cap0-mc"]
    assert "different plan: gate-cap512-math" in capsys.readouterr().out
    assert not (other / "cells" / "gate-cap512-math.jsonl.gz").exists()

    with pytest.raises(ValueError, match="does not hold"):
        collect.resume_cells(prior, dest, questions[:2] + questions[3:])
    with pytest.raises(ValueError, match="more than one earlier run"):
        collect.resume_cells(prior, dest, questions)


def test_grade_only_merges_cells_of_the_same_plan_and_needs_every_cell(tmp_path, monkeypatch, capsys):
    built = panel.build_panel(synthetic_rows(10), [], {"math": 2, "mc": 2, "code": 0})
    directory = panel.write_panel(tmp_path / "panel", built, {"stage1.jsonl": b"{}\n"}).parent
    questions, questions_sha = panel.load_questions(directory)
    hashes = {"panel_manifest": live._sha((directory / "manifest.json").read_bytes()), "questions": questions_sha,
              "labels": panel.load_labels(directory)[1]}
    plan = collect.make_plan("dev", questions, hashes, {tier: tier for tier in inference.TIERS})
    earlier = json.loads(json.dumps(plan))
    earlier["protocol"]["open"].update(math="<answer>", mc="<answer>")  # The former forced opening.
    runs = {}
    for name, run_plan, domains in (("old", earlier, answer.DOMAINS), ("new", plan, ("math", "mc"))):
        runs[name] = tmp_path / name
        (runs[name] / "cells").mkdir(mode=0o700, parents=True)
        runs[name].chmod(0o700)
        live._write(runs[name] / "plan.json", run_plan)
        for tier, cap, domain in collect.all_cells():
            if domain in domains:
                rows = [{"id": row["id"], "tier": tier, "cap": cap} for row in questions if row["domain"] == domain]
                grading.write_cell(runs[name] / "cells" / f"{collect.cell_name(tier, cap, domain)}.jsonl.gz", rows)

    def grade_only(*names):
        dest = tmp_path / f"merged-{len(list(tmp_path.glob('merged-*')))}"
        dest.mkdir(mode=0o700)
        monkeypatch.setenv("ROUTING_RUN_DIR", str(dest))
        with pytest.raises(SystemExit):  # Every call stops at the judge at the latest, which does not exist here.
            collect.main(["--panel", str(directory), "--judge-dir", str(tmp_path / "judge"), "--grade-only",
                          *(arg for name in names for arg in ("--resume", str(runs[name])))])
        output = capsys.readouterr()
        return output.out + output.err

    assert "missing gate-cap0-math" in grade_only("old")
    assert "more than one earlier run" in grade_only("new", "new")
    merged = grade_only("old", "new")  # Old code cells and new math and multiple-choice cells.
    assert "resumed 36 complete cells" in merged and "could not score" in merged


def test_gate_check_curve_and_moments():
    rows = []
    for i in range(40):
        for cap in inference.CAPS:
            for tier in inference.TIERS:
                correct = cap >= 1024 * (i % 4)  # Accuracy rises with the cap.
                rows.append({"id": f"q{i}", "tier": tier, "domain": answer.DOMAINS[i % 3], "cap": cap,
                             "correct": correct, "parse_status": "valid", "completion_tokens": cap + 10,
                             "prompt_tokens": 100, "answer_tokens": 10, "reasoning_truncated": cap > 0,
                             "unresolved": not correct})
    gate = analysis.gate_check(rows)
    assert gate["passed"] and gate["gain"]["mean"] == pytest.approx(0.75)
    curve = analysis.fit_curve(rows, "specialist")
    assert curve["b"] > 0 and curve["b_interval"][0] > 0
    assert analysis.moments([r for r in rows if r["cap"] == 512 and r["tier"] == "gate"])["E[Z^2]"] == 522 ** 2
    report = analysis.report(rows)
    assert set(report["tiers"]["gate"]) == set(report["cascades"]) == {"all", *answer.DOMAINS}
    for row in rows[: len(rows) // 20 + 1]:
        row["parse_status"] = "unclosed"
    assert not analysis.gate_check(rows)["parse_passed"]


def test_cascade_quantities_pair_the_tiers_by_question():
    # The gate answers q0 and q2 and flags q1 and q3 unresolved. The specialist misses only q1. So P[I] = 1/2,
    # the cascade misses only q1, and the one useful referral, q3, gains 1/4 per question.
    def row(tier, cap, i):
        gate = tier == "gate"
        return {"id": f"q{i}", "tier": tier, "domain": "code", "cap": cap,
                "correct": i % 2 == 0 if gate else i != 1, "unresolved": i % 2 == 1 if gate else None,
                "completion_tokens": cap + 10 + i if gate else 2 * cap + 100 * i, "prompt_tokens": 100 + i,
                "answer_tokens": 10, "reasoning_truncated": False, "parse_status": "valid"}

    rows = [row(tier, cap, i) for tier in inference.TIERS for cap in inference.CAPS for i in range(4)]
    result = analysis.cascades(rows, "code")
    entry = result["512"]
    assert entry["n"] == 4 and entry["P[I]"] == .5
    assert entry["gate_moments_given_I"]["1"]["E[Z]"] == 524 and entry["gate_moments_given_I"]["0"]["E[Z]"] == 523
    pair = entry["specialist"]["2048"]
    assert pair["accuracy"]["mean"] == .75 and pair["referral_gain"]["mean"] == .25
    given = pair["moments_given_I"]
    assert (given["n"], given["E[Z]"], given["E[Z^2]"], given["E[prompt_tokens]"]) == (2, 4296, (4196**2 + 4396**2) / 2, 102)
    with pytest.raises(ValueError, match="pairing"):
        analysis.cascades(rows[:-1], "code")
