"""Exercise the real phase wrapper with private synthetic handoffs and no GPU."""

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from triage.stage1 import inference, panel

ROOT = Path(__file__).resolve().parents[1]
COLLECT = runpy.run_path(str(ROOT / "scripts/stage1-collect.py"))
SENTINEL = "private synthetic candidate; not for logs"


def encoded(value):
    return (COLLECT["_encode"](value) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


class Stage1PhaseTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.study = Path(temporary.name)
        self.prior = self.study / "runs/past/artifacts"
        self.out = self.study / "runs/fresh/artifacts"
        self.scripts = self.study / "checkout/scripts"
        self.judge = self.study / "judge"
        self.log = self.study / "calls.jsonl"
        self.physics = self.study / "physics.json"
        self.weights = {tier: self.study / f"{tier} weights" for tier in inference.TIERS}
        for directory in (self.prior, self.out, self.scripts, self.judge, *self.weights.values()):
            directory.mkdir(parents=True, mode=0o700)
        self.physics.write_bytes(encoded({
            "compatible": True, "tiers": {tier: {"weights": str(path)} for tier, path in self.weights.items()},
        }))
        self.wrapper = self.scripts / "stage1-phase.sh"
        shutil.copyfile(ROOT / "scripts/stage1-phase.sh", self.wrapper)
        (self.scripts.parent / "src").symlink_to(ROOT / "src", target_is_directory=True)
        (self.judge / "verified").touch()
        for script in ("judge-setup", "score", "evaluate", "collect"):
            (self.scripts / f"stage1-{script}.py").write_text(
                "import json, os, sys\nfrom pathlib import Path\n"
                "with open(os.environ['FAKE_CALLS'], 'a') as log:\n"
                "    log.write(json.dumps([Path(sys.argv[0]).stem, *sys.argv[1:]]) + '\\n')\n"
                "if 'judge-setup' in sys.argv[0] and not (Path(sys.argv[2]) / 'verified').is_file():\n"
                "    sys.exit(1)\n"
                "if sys.argv[1] == 'verify' and os.environ.get('FAKE_VERIFY_FAILURE'):\n"
                f"    sys.exit({SENTINEL!r})\n"
            )
        (self.scripts / "stage1-collect.sh").write_text('exec "$PYTHON" scripts/stage1-collect.py "$@"\n')

    def run_phase(self, phase, **overrides):
        env = {**os.environ, "ROUTING_RUN_DIR": str(self.out), "ROUTING_STAGE1_ROOT": str(self.study),
               "PYTHON": sys.executable, "FAKE_CALLS": str(self.log)}
        env.pop("ROUTING_STAGE1_JUDGE_DIR", None)
        env.update(overrides)
        self.log.unlink(missing_ok=True)
        args = ["bash", str(self.wrapper), phase, str(self.physics)]
        if phase != "pilot":
            args.append(str(self.prior))
        result = subprocess.run(args, env=env, capture_output=True, text=True, timeout=10)
        self.assertNotIn(SENTINEL, result.stdout + result.stderr)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return result, calls

    def make_pilot(self):
        rows = [dict(id=f"fake-{domain}-{i}", domain=domain, split="calibration", question=f"synthetic {domain} {i}")
                for domain in panel.DOMAINS for i in range(panel.PROBE_COUNT)]
        hashes = {"calibration": digest(b"synthetic calibration questions")}
        settings = {"protocol": inference.protocol_manifest(), "pilot_per_domain": panel.PROBE_COUNT}
        db_path = self.prior / "development.sqlite3"
        with sqlite3.connect(db_path) as db:
            db.execute("CREATE TABLE bindings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE responses (id TEXT, tier TEXT, depth INTEGER, result TEXT, PRIMARY KEY(id,tier,depth))")
            COLLECT["_bind"](db, "settings", settings)
            COLLECT["_bind"](db, "questions.calibration.sha256", hashes["calibration"])
            for row in rows:
                for tier in inference.TIERS:
                    COLLECT["_bind"](db, f"{tier}.probe.pilot", {"example": True})
                    for depth in COLLECT["_conditions"](tier):
                        response = COLLECT["_encode"](dict(capture_phase="pilot", text=SENTINEL))
                        db.execute("INSERT INTO responses VALUES (?, ?, ?, ?)", (row["id"], tier, depth, response))
            COLLECT["_merge"]("pilot", db, rows, hashes, settings, self.prior)
        scored = b"".join(encoded({**row, "gate": {"correct": False}, "specialist": {
            str(depth): {"correct": False} for depth in inference.DEPTHS
        }}) for row in rows)
        outputs = {"pilot.scored.jsonl": scored, "pilot.report.json": encoded({"scored_sha256": digest(scored)})}
        for name, raw in outputs.items():
            (self.prior / name).write_bytes(raw)
        (self.prior / "pilot.scoring.json").write_bytes(encoded(dict(
            schema=1, phase="pilot", rows_by_split={"calibration": len(rows)},
            inputs_sha256={key: digest((self.prior / name).read_bytes()) for key, name in (
                ("capture_manifest", "pilot.manifest.json"), ("raw_responses", "pilot.responses.jsonl"))},
            outputs_sha256={key: digest(raw) for key, raw in outputs.items()},
        )))

    def make_freeze(self):
        dev_hash = digest(b"synthetic development capture")
        header = encoded({"scoring": {"dev_raw_responses_sha256": dev_hash}})
        (self.prior / "load-manifest.json").write_bytes(header)
        (self.prior / "policy.header.json").write_bytes(header)
        (self.prior / "frozen.json").write_bytes(encoded({
            "schema": 1, "dev_responses_sha256": dev_hash, "policy_header_sha256": digest(header),
        }))

    def test_dev_accepts_checked_copy_and_will_not_replace_it(self):
        self.make_pilot()
        result, calls = self.run_phase("dev")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[1][0:2], ["stage1-collect", "dev"])
        db = self.out / "development.sqlite3"
        self.assertEqual(db.read_bytes(), (self.prior / db.name).read_bytes())
        before = db.read_bytes()
        result, calls = self.run_phase("dev")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(db.read_bytes(), before)

    def test_dev_rejects_incomplete_or_changed_pilot(self):
        self.make_pilot()
        for name in ("pilot.scoring.json", "pilot.scored.jsonl", "pilot.report.json",
                     "pilot.manifest.json", "pilot.responses.jsonl"):
            with self.subTest(name=name):
                path = self.prior / name
                before = path.read_bytes()
                if name == "pilot.scoring.json":
                    path.unlink()
                else:
                    path.write_bytes(before + b" ")
                result, calls = self.run_phase("dev")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("pilot scoring or checkpoint", result.stderr)
                self.assertEqual(len(calls), 1)
                self.assertFalse((self.out / "development.sqlite3").exists())
                path.write_bytes(before)

    def test_dev_rejects_different_responses_with_identical_checkpoint_bindings(self):
        self.make_pilot()
        with sqlite3.connect(self.prior / "development.sqlite3") as db:
            db.execute("UPDATE responses SET result = ? WHERE tier = 'gate'", (COLLECT["_encode"]({
                "capture_phase": "pilot", "text": "a different synthetic response",
            }),))
        result, calls = self.run_phase("dev")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pilot scoring or checkpoint", result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.out / "development.sqlite3").exists())

    def test_test_requires_full_verify_and_bound_header_before_collection(self):
        self.make_freeze()
        result, calls = self.run_phase("test", FAKE_VERIFY_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(calls[1:], [["stage1-evaluate", "verify", str(self.out), "--dev",
                                     str(self.prior / "dev.scored.jsonl"), "--physics", str(self.physics),
                                     "--frozen-dir", str(self.prior)]])
        self.assertFalse((self.out / "frozen.json").exists())
        header = self.prior / "policy.header.json"
        good = header.read_bytes()
        header.write_bytes(good + b" ")
        result, calls = self.run_phase("test")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen policy header or capture marker", result.stderr)
        self.assertEqual(len(calls), 2)
        self.assertFalse((self.out / "frozen.json").exists())
        header.write_bytes(good)
        result, calls = self.run_phase("test")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[2][:2], ["stage1-collect", "test"])
        for name in ("frozen.json", "policy.header.json"):
            self.assertEqual((self.out / name).read_bytes(), (self.prior / name).read_bytes())

    def test_explicit_judge_never_falls_back_to_verified_default(self):
        alternate = self.study / "alternate judge"
        alternate.mkdir(mode=0o700)
        result, calls = self.run_phase("pilot", ROUTING_STAGE1_JUDGE_DIR=str(alternate))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("judge runtime verification failed", result.stderr)
        self.assertEqual(calls, [["stage1-judge-setup", "--runtime-dir", str(alternate), "--verify-only"]])
        (alternate / "verified").touch()
        result, calls = self.run_phase("pilot", ROUTING_STAGE1_JUDGE_DIR=str(alternate))
        self.assertEqual(result.returncode, 0, result.stderr)
        collector, scorer = calls[1:]
        for tier, path in self.weights.items():
            self.assertEqual(collector[collector.index(f"--{tier}-weights") + 1], str(path))
        self.assertEqual(scorer[scorer.index("--runtime-dir") + 1], str(alternate))
