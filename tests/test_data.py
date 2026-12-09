import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from triage import data, inference  # type: ignore[import-not-found]


def row(question, answer="5"):
    return {"question": question, "answer": f"calculation\n#### {answer}"}


class SourceTests(unittest.TestCase):
    def test_test_wins_even_when_holdout_is_not_selected(self):
        train = [row(f"Train {i}") for i in range(8)] + [row("  ＳHARED  item  ")]
        test = [row("Shared item"), row("Test only"), row("Shared  item", "5.0")]
        selected = data.select_rows(train, test, train=3, calibration=3, test=0)
        self.assertNotIn(data.question_id("shared item"), {r.id for r in selected})
        full = data.select_rows(train, test, train=4, calibration=4, test=2)
        self.assertEqual(len({r.id for r in full}), 10)
        self.assertIn(data.question_id("shared item"), {r.id for r in full if r.split == "test"})
        self.assertEqual(full, data.select_rows(reversed(train), reversed(test), train=4, calibration=4, test=2))
        self.assertLessEqual(set(selected), set(full))
        with self.assertRaisesRegex(ValueError, "capacity"):
            data.select_rows(train, test, train=5, calibration=4, test=2)

    def test_source_pack_checks_the_actual_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            src, dest = base / "hf", base / "source"
            (src / "main").mkdir(parents=True)
            hashes = {}
            for split in ("train", "test"):
                content = split.encode()
                (src / "main" / f"{split}-00000-of-00001.parquet").write_bytes(content)
                hashes[split] = hashlib.sha256(content).hexdigest()
            with patch.object(data, "SOURCE_SHA256", hashes):
                data.stage_source(dest, src)
                self.assertEqual(json.loads((dest / "source.json").read_text()), data.source_manifest())
                (dest / "main" / "test-00000-of-00001.parquet").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    data.stage_source(dest, src)

    def test_score_only_isolated_exact_numbers(self):
        self.assertTrue(data.correct("+1,234.00", "1234"))
        self.assertTrue(data.correct("-.25", "-0.250"))
        for invalid in ("", "probably 5", "5 or 4", "50.01", "NaN", "05,0"):
            self.assertFalse(data.correct(invalid, "5"))


class CollectorTests(unittest.TestCase):
    def test_private_split_checkpoints_resume_and_merge_without_gold_in_inference(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "collect.py"
        spec = importlib.util.spec_from_file_location("collector_under_test", script)
        assert spec is not None and spec.loader is not None
        collector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collector)
        rows = [data.Row(split, split, f"Question {split}", "5") for split in data.DEFAULT_COUNTS]
        calls = []

        class FakeGenerator:
            def __init__(self, _url, _model, tier):
                self.tier = tier

            def check_server(self):
                return "0.22.0"

            def generate(self, question, cap):
                calls.append((self.tier, question, cap))
                return {"answer": "5", "tokens": 7, "prompt_tokens": 8, "seconds": 0.1, "unresolved": False}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            with patch.object(collector.data, "load_rows", return_value=rows):
                collector.prepare(argparse.Namespace(source_dir=path, train=1, calibration=1, test=1), path)
            self.assertNotIn("gold", (path / "questions.jsonl").read_text())
            args = argparse.Namespace(base_url="http://localhost", model=None, workers=2, development_only=True)
            with patch.object(collector.inference, "Generator", FakeGenerator):
                for args.command in ("gate", "specialist"):
                    collector.collect(args, path)
                self.assertEqual(len(calls), 8)
                self.assertNotIn("Question test", {question for _, question, _ in calls})
                collector.merge(args, path)
                self.assertEqual(len((path / "development.jsonl").read_text().splitlines()), 2)
                args.development_only = False
                with self.assertRaisesRegex(ValueError, "missing tier responses"):
                    collector.merge(args, path)
                self.assertFalse((path / "responses.jsonl").exists())
                for args.command in ("gate", "specialist"):
                    collector.collect(args, path)
                self.assertEqual(len(calls), len(set(calls)))
                self.assertEqual(len(calls), 12)
            collector.merge(args, path)
            results = [json.loads(line) for line in (path / "responses.jsonl").read_text().splitlines()]
            self.assertEqual(len(results), 3)
            for row in results:
                self.assertEqual(set(row["specialist"]), set(map(str, inference.CAPS)))
                for outcome in (row["gate"], *row["specialist"].values()):
                    self.assertTrue(outcome["correct"])
                    self.assertEqual(outcome["timing_mode"], "batch")
