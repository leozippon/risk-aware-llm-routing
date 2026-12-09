import os
from pathlib import Path
import tempfile
import unittest

from triage.stage1.judge import score_code


SUM = "print(sum(map(int, input().split())))"
CASES = [
    {"input": "17 25\n", "output": "42\n", "testtype": "stdin"},
    {"input": "3 -8\n", "output": "-5\n"},
]
TEST_RUNTIME = os.getenv("ROUTING_STAGE1_JUDGE_TEST_RUNTIME", "")


class OfflineJudgeTests(unittest.TestCase):
    def test_missing_runtime_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            for runtime in (Path(temp), Path(temp) / "not-installed"):
                result = score_code(SUM, CASES, runtime)
                self.assertFalse(result.correct)
                self.assertIsNone(result.readable)
                self.assertFalse(result.scored)
                self.assertEqual((result.diagnostic, result.passed_tests, result.total), ("infrastructure_error", 0, 2))

    def test_incomplete_runtime_copy_is_not_a_score(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            (runtime / "SHA256SUMS").write_text(f"{'0' * 64}  python.wasm\n", encoding="utf-8")
            result = score_code(SUM, CASES, runtime)
            self.assertFalse(result.scored)
            self.assertEqual(result.diagnostic, "infrastructure_error")
            self.assertIn("SHA256SUMS", result.detail or "")

    def test_unusable_benchmark_cases_not_scored(self):
        for cases in ([], [{"input": "1", "output": "2", "testtype": "functional"}]):
            result = score_code(SUM, cases, Path("unused"))
            self.assertFalse(result.scored)
            self.assertEqual(result.diagnostic, "invalid_cases")

    def test_reject_ambiguous_or_missing_source(self):
        for text in (
            "```python\nprint(42)\n```\n```python\nassert True\n```",
            "```python\nprint(42)\n",
            "```javascript\nconsole.log(42)\n```",
            "\n",
        ):
            with self.subTest(text=text):
                result = score_code(text, CASES, Path("unused"))
                self.assertTrue(result.scored)
                self.assertFalse(result.readable)
                self.assertFalse(result.correct)
                self.assertEqual(result.diagnostic, "invalid_source")


@unittest.skipUnless(TEST_RUNTIME, "set ROUTING_STAGE1_JUDGE_TEST_RUNTIME to a provisioned WASI runtime")
class WasiJudgeTests(unittest.TestCase):
    def test_arithmetic_runs_in_wasi(self):
        for text in (SUM, f"Read and sum the integers.\n```python\n{SUM}\n```\n"):
            with self.subTest(text=text):
                result = score_code(text, CASES, TEST_RUNTIME)
                self.assertTrue(result.scored and result.readable and result.correct, result)
                self.assertEqual((result.diagnostic, result.passed_tests, result.total), ("accepted", 2, 2))

    def test_wrong_answer_reports_completed_cases(self):
        result = score_code("print(42)", CASES, TEST_RUNTIME)
        self.assertTrue(result.scored and result.readable and not result.correct, result)
        self.assertEqual((result.diagnostic, result.passed_tests, result.total), ("wrong_answer", 1, 2))

    def test_syntax_and_prose_not_readable(self):
        for text in ("A short explanation.\n" + SUM, "break\n", "# only a comment"):
            with self.subTest(text=text):
                result = score_code(text, CASES, TEST_RUNTIME)
                self.assertTrue(result.scored and not result.readable and not result.correct, result)
                self.assertEqual(result.diagnostic, "syntax_error")

    def test_infinite_arithmetic_times_out(self):
        result = score_code(
            "value = int(input().split()[0])\nwhile True:\n    value = (value + 1) % 100", CASES, TEST_RUNTIME
        )
        self.assertTrue(result.scored and result.readable and not result.correct, result)
        self.assertEqual((result.diagnostic, result.passed_tests, result.total), ("time_limit", 0, 2))
