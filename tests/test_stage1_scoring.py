"""Synthetic capture/panel fixtures; no inference or bulk WASI execution."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from triage.stage1 import inference, judge, panel, scoring


SPEC = importlib.util.spec_from_file_location("stage1_score_cli", Path(__file__).resolve().parents[1] / "scripts/stage1-score.py")
assert SPEC is not None and SPEC.loader is not None
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)
CASES = [{"input": "", "output": "2\n"}]
SOURCE = "print(2)"


def _json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _outcome(phase, domain, arm, i):
    gate = arm == "gate"
    cap = 0 if gate else int(arm)
    reasoning = cap if cap == 512 and i == 0 else cap // 32
    final_cap = inference.FINAL_TOKENS[domain]
    format_valid = not (gate and domain == "math")
    final = final_cap if i == 0 and gate and domain == "math" else 4
    tokens = final + reasoning + bool(cap)
    text = SOURCE if domain == "code" else (
        "Answer: 2" if gate else "2" if (i > 0) == (cap in (0, 2048)) else "3"
    )
    result = {
        "correct": None, "text": text, "raw_text": "private candidate reasoning and output",
        "output_token_ids": [10] * tokens, "format_valid": format_valid, "reasoning_tokens": reasoning,
        "final_tokens": final, "tokens": tokens, "prompt_tokens": 7, "reasoning_budget_reached": cap > 0 and reasoning == cap,
        "final_budget_reached": final == final_cap, "capture_phase": phase, "seconds": cap + 1.0,
        "timing_mode": "isolated", "submitted_batch_size": 1, "not_a_metric": "private extra",
    }
    if gate:
        result.update(unresolved=not format_valid, chosen_logprobs=[-1.0], low_decile_confidence=0.12)
    return result


def _probes():
    def probe(reasoning, final):
        tokens = reasoning + final + bool(reasoning)
        return dict(reasoning_tokens=reasoning, final_tokens=final, tokens=tokens, cached_prompt_tokens=0,
                    output_token_ids=[10] * tokens)
    return {"gate.probe.pilot": {"none": probe(0, 4)},
            "specialist.probe.pilot": {"none": probe(0, 4), "forced_end": probe(2, 6)}}


class GradeTests(unittest.TestCase):
    def test_exact_math_final_comparator(self):
        result = scoring.grade("math", r"\boxed{\frac{1}{2}}", {"answer": "0.5"}, Path("unused"))
        self.assertEqual(result, dict(correct=True, parseable=True, diagnostic="accepted"))
        self.assertEqual(scoring.grade("math", "Final answer: 1", {"answer": "2"}, "unused")["diagnostic"], "wrong_answer")
        self.assertEqual(scoring.grade("math", "I do not know", {"answer": "2"}, "unused")["diagnostic"], "unparseable")
        with self.assertRaisesRegex(scoring.GradeError, "invalid math label"):
            scoring.grade("math", "2", {"answer": "a string"}, "unused")

    def test_wasi_distinguishes_model_failures_from_unscored(self):
        label = {"cases": CASES, "case_source": "livecodebench_private"}
        for readable, diagnostic in ((True, "wrong_answer"), (True, "time_limit"), (False, "syntax_error")):
            with self.subTest(diagnostic=diagnostic), patch.object(judge, "score_code", return_value=judge.CodeScore(False, readable, diagnostic, 0, 1)) as wasi:
                self.assertEqual(scoring.grade("code", SOURCE, label, "runtime"),
                                 dict(correct=False, parseable=readable, diagnostic=diagnostic, passed_tests=0, total_tests=1))
                wasi.assert_called_once_with(SOURCE, CASES, "runtime")
        with self.assertRaisesRegex(scoring.GradeError, "invalid_cases"):
            scoring.grade("code", SOURCE, {"cases": []}, "unused")
        # Valid source, missing runtime: does not run a guest or default to wrong-answer.
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(scoring.GradeError, "infrastructure_error"):
            scoring.grade("code", SOURCE, label, Path(root) / "nonexistent")


class ScoringCLITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.capture, self.panel, self.runtime, self.out = (root / name for name in ("capture", "panel", "runtime", "out"))
        for folder in (self.capture, self.panel, self.runtime):
            folder.mkdir(mode=0o700)

    def _prepare(self, phase):
        self.phase = phase
        settings = {"protocol": inference.protocol_manifest(), "pilot_per_domain": panel.PROBE_COUNT}
        bindings: dict[str, object] = {"settings": settings}
        if phase == "pilot":
            bindings.update(_probes())
        if phase == "test":
            header = _json({"controller": "frozen-synthetic"})
            marker = _json({"schema": 1, "settings": settings, "dev_responses_sha256": "a" * 64,
                            "policy_header_sha256": _sha(header)})
            (self.capture / "policy.header.json").write_bytes(header)
            (self.capture / "frozen.json").write_bytes(marker)
            bindings["freeze_sha256"] = _sha(marker)
        panel_manifest, hashes = {"protocol": panel.SALT, "counts_per_domain": panel.COUNTS,
                                  "calibration_probe_per_domain": panel.PROBE_COUNT, "files": {}, "splits": {}}, {}
        self.captured = []
        for split in CLI.PHASE_SPLITS[phase]:
            questions, labels = [], {}
            ids = {domain: [] for domain in panel.DOMAINS}
            for i in range(panel.COUNTS[split]):
                for domain in panel.DOMAINS:  # Interleave domains to verify subset selection uses domain order.
                    key = f"{split}/{domain}/{i}"
                    row = dict(id=key, split=split, domain=domain, question=f"Question {key}")
                    questions.append(row)
                    ids[domain].append(key)
                    labels[key] = {"answer": "2"} if domain == "math" else {"cases": CASES, "case_source": "livecodebench_private"}
                    if phase != "pilot" or i < panel.PROBE_COUNT:
                        origin = "pilot" if phase == "dev" and split == "calibration" and i < panel.PROBE_COUNT else phase
                        self.captured.append({**row, "gate": _outcome(origin, domain, "gate", i),
                                              "specialist": {str(cap): _outcome(origin, domain, str(cap), i) for cap in inference.DEPTHS}})
            info: dict[str, object] = {"ids": [row["id"] for row in questions]}
            if split == "calibration":
                info["development_probe_ids"] = {d: keys[:panel.PROBE_COUNT] for d, keys in ids.items()}
            panel_manifest["splits"][split] = info
            questions_raw = b"".join(map(_json, questions))
            hashes[split] = bindings[f"questions.{split}.sha256"] = _sha(questions_raw)
            for name, raw in ((f"{split}.questions.jsonl", questions_raw), (f"{split}.labels.json", _json(labels))):
                (self.panel / name).write_bytes(raw)
                panel_manifest["files"][name] = {"bytes": len(raw), "sha256": _sha(raw)}
        (self.panel / "manifest.json").write_bytes(_json(panel_manifest))
        self.manifest = dict(phase=phase, settings=settings, question_sha256=hashes, scored=False, bindings=bindings)
        self._write_capture()

    def _write_capture(self):
        raw = b"".join(map(_json, self.captured))
        (self.capture / f"{self.phase}.responses.jsonl").write_bytes(raw)
        (self.capture / f"{self.phase}.manifest.json").write_bytes(_json({**self.manifest, "rows": len(self.captured),
                                                                           "response_sha256": _sha(raw)}))

    def _run(self):
        CLI._run(self.phase, self.capture, self.panel, self.runtime, self.out)

    def _successful_run(self, expected_code_calls):
        with patch.object(CLI, "_verify_wasi", return_value="a" * 64) as smoke, patch.object(
            judge, "score_code", return_value=judge.CodeScore(True, True, "accepted", 1, 1),
        ) as wasi:
            self._run()
            smoke.assert_called_once_with(self.runtime)
            self.assertEqual(wasi.call_count, expected_code_calls)
        name = f"{self.phase}.scored.jsonl"
        marker = json.loads((self.out / f"{self.phase}.scoring.json").read_bytes())
        for filename, digest in marker["outputs_sha256"].items():
            path = self.out / filename
            self.assertEqual(digest, _sha(path.read_bytes()))
            self.assertEqual(0o600, stat.S_IMODE(path.stat().st_mode))
        self.assertEqual(set(marker["outputs_sha256"]) | {f"{self.phase}.scoring.json"}, {p.name for p in self.out.iterdir()})
        self.assertEqual(0o700, stat.S_IMODE(self.out.stat().st_mode))
        data = (self.out / name).read_bytes()
        for forbidden in (b'"text"', b'"raw_text"', b'"output_token_ids"', b'"chosen_logprobs"', b'"low_decile_confidence"',
                          b'"answer"', b'"cases"', b"private candidate", SOURCE.encode(), b'"not_a_metric"'):
            self.assertNotIn(forbidden, data)
        rows = list(map(json.loads, data.splitlines()))
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in self.captured])
        self.assertEqual(marker["rows_by_split"], Counter(r["split"] for r in rows))
        return rows, marker

    def test_pilot_reports_only_first_eight_per_domain_and_keeps_observable_signal(self):
        self._prepare("pilot")
        rows, marker = self._successful_run(panel.PROBE_COUNT)
        self.assertEqual(len(rows), panel.PROBE_COUNT * 2)
        self.assertTrue(rows[0]["gate"]["unresolved"])
        self.assertFalse(rows[0]["gate"]["format_valid"])
        self.assertTrue(rows[0]["gate"]["correct"] and rows[0]["gate"]["parseable"])
        self.assertEqual([rows[1]["specialist"][key]["seconds"] for key in scoring.ARMS[1:]], [1, 513, 2049, 4097])
        report_raw = (self.out / "pilot.report.json").read_bytes()
        self.assertNotIn(rows[0]["id"].encode(), report_raw)
        report = json.loads(report_raw)
        self.assertEqual(report["scored_sha256"], marker["outputs_sha256"]["pilot.scored.jsonl"])
        self.assertEqual(report["groups"]["pooled"]["n"], 16)
        self.assertEqual(report["synthetic_boundary_checks"]["specialist"]["forced_end"]["tokens"], 9)
        math = report["groups"]["math"]
        self.assertEqual(math["arms"]["gate"]["final_budget_hit_rate"], 1 / 8)
        self.assertEqual(math["arms"]["512"]["reasoning_budget_hit_rate"], 1 / 8)
        self.assertEqual(math["arms"]["gate"]["final_budget_and_unparseable_rate"], 0)
        self.assertEqual(math["arms"]["0"]["length_tokens"]["reasoning_tokens"]["top_decile_token_share"], None)
        pair = next(p for p in math["paired"] if p["from_arm"] == "0" and p["to_arm"] == "512")
        self.assertEqual((pair["up"], pair["down"], pair["accuracy_delta"]), (1, 7, -0.75))
        self.assertLess(pair["accuracy_delta_per_added_reasoning_token"], 0)
        self.assertEqual(len(pair["accuracy_delta_ci95"]), 2)
        negative_denominator = next(p for p in math["paired"] if p["from_arm"] == "512" and p["to_arm"] == "2048")
        self.assertLess(negative_denominator["mean_added_reasoning_tokens"], 0)
        self.assertIsNone(negative_denominator["accuracy_delta_per_added_reasoning_token"])
        self.assertIsNone(negative_denominator["accuracy_delta_per_added_reasoning_token_ci95"])
        self.assertFalse(math["staircase_point_criterion_met"])
        repeated = scoring.calibration_report(rows, phase="pilot", scored_sha256=report["scored_sha256"])
        self.assertEqual(repeated["groups"], report["groups"])
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self._run()

    def test_dev_export_is_combined_but_report_excludes_train(self):
        self._prepare("dev")
        rows, _ = self._successful_run(panel.COUNTS["train"] + panel.COUNTS["calibration"])
        self.assertEqual([r["split"] for r in rows], ["train"] * 48 + ["calibration"] * 48)
        report = json.loads((self.out / "calibration.report.json").read_bytes())
        self.assertEqual(report["groups"]["pooled"]["n"], 48)
        self.assertEqual(report["scored_file"], "dev.scored.jsonl")

    def test_test_freeze_verified_before_opening_test_responses(self):
        self._prepare("test")
        header = self.capture / "policy.header.json"
        original = header.read_bytes()
        header.write_bytes(_json({"controller": "changed"}))
        with patch.object(CLI, "_read", wraps=CLI._read) as opened, self.assertRaisesRegex(ValueError, "frozen marker"):
            self._run()
        self.assertEqual([entry.args[1] for entry in opened.call_args_list], ["test.manifest.json", "frozen.json", "policy.header.json"])
        self.assertEqual(list(self.out.iterdir()), [])
        header.write_bytes(original)
        rows, marker = self._successful_run(panel.COUNTS["test"])
        self.assertEqual(len(rows), 64)
        self.assertEqual(set(marker["outputs_sha256"]), {"test.scored.jsonl"})

    def test_rehash_does_not_hide_misaligned_rows_or_missing_arms(self):
        self._prepare("pilot")
        with patch.object(CLI, "_verify_wasi", return_value="a" * 64), patch.object(judge, "score_code") as wasi:
            self.captured[0], self.captured[1] = self.captured[1], self.captured[0]
            self._write_capture()
            with self.assertRaisesRegex(ValueError, "exact panel order"):
                self._run()
            self.captured[0], self.captured[1] = self.captured[1], self.captured[0]
            self.captured[-1]["specialist"].pop("4096")
            self._write_capture()
            with self.assertRaisesRegex(ValueError, "specialist arms"):
                self._run()
            wasi.assert_not_called()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_wrong_hash_or_unscored_result_has_no_artifacts(self):
        self._prepare("pilot")
        path = self.capture / "pilot.responses.jsonl"
        raw = path.read_bytes()
        path.write_bytes(raw + b"\n")
        with self.assertRaisesRegex(ValueError, "raw response SHA-256"):
            self._run()
        path.write_bytes(raw)
        label = self.panel / "calibration.labels.json"
        raw = label.read_bytes()
        label.write_bytes(raw + b"\n")
        with self.assertRaisesRegex(ValueError, "panel manifest byte count or SHA-256"):
            self._run()
        label.write_bytes(raw)
        with patch.object(CLI, "_verify_wasi", return_value="a" * 64), patch.object(
            judge, "score_code", return_value=judge.CodeScore(False, None, "infrastructure_error", 0, 1),
        ), self.assertRaisesRegex(scoring.GradeError, "calibration/code/0, arm gate: WASI scoring failed"):
            self._run()
        self.assertEqual(list(self.out.iterdir()), [])
