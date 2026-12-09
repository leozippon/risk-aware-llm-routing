"""CPU-only tests: real HTTP transport, no vLLM or GPU access."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch

from scripts.live import main
from triage.gateway import _check_port, _idle_gpu, run_fifo
from triage.inference import EOS, MODEL_REVISIONS, THINK_END, THINK_START, VLLM_VERSION, Generator, protocol_manifest


def _response(request, tier, *, unresolved):
    specialist = tier == "specialist"
    ids = [100, THINK_END, 101, EOS] if specialist else [102, 103, 104]
    return {
        "model": request["model"], "usage": {
            "completion_tokens": len(ids), "prompt_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0},
        },
        "choices": [{
            "token_ids": ids,
            "prompt_token_ids": [100, THINK_START if specialist else 200],
            "text": "work</think><final>9</final>" if specialist else "<final>5</final>",
            "finish_reason": "stop",
            "logprobs": {"tokens": ["<final>", "5", "</final>"],
                         "token_logprobs": [-0.1, -1.0 if unresolved else -0.1, -0.1]},
        }],
    }


@contextmanager
def _server(tier, respond, *, model=None, version=VLLM_VERSION):
    model = model or tier

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            payloads = {"/health": {}, "/version": {"version": version}, "/v1/models": {"data": [{"id": model}]}}
            if self.path in payloads:
                self._reply(payloads[self.path])
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if request.get("model") != model:
                self.send_error(400)
                return
            self._reply(respond(request))

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            port = server.server_address[1]
            yield port, Generator(f"http://127.0.0.1:{port}/v1", model, tier)
        finally:
            server.shutdown()
            thread.join()


class GatewayTest(unittest.TestCase):
    def test_open_loop_and_fifo_with_original_prompt_on_referral(self):
        direct_started, second_admitted, local_started = Event(), Event(), Event()
        gate_visits, specialist_visits = [], []
        questions = ["referral", "direct-one", "direct-two", "local"]

        class PanelPolicy:
            gamma = (1.0, 1.0)
            capacity = (1_000.0, 1_000.0)

            def expected_seconds(self, tier, question, cap):
                return 1.0

            def choose(self, policy, question, waits, counts, loads):
                if question == "direct-two":
                    second_admitted.set()
                return ("R", 256) if question in ("referral", "local") else ("S", 64)

        def question_for(request):
            return next(q for q in questions if f"user\n{q}<|im_end|>" in request["prompt"])

        def gate(request):
            question = question_for(request)
            gate_visits.append((question, request["max_tokens"]))
            if question == "referral":
                if not (direct_started.wait(2) and second_admitted.wait(2)):
                    raise RuntimeError("arrivals were blocked by the gate request")
            else:
                local_started.set()
            return _response(request, "gate", unresolved=question == "referral")

        def specialist(request):
            question = question_for(request)
            specialist_visits.append((question, request["thinking_token_budget"]))
            if question == "direct-one":
                direct_started.set()
                if not local_started.wait(2):
                    raise RuntimeError("the specialist request blocked the gate queue")
            return _response(request, "specialist", unresolved=False)

        with _server("gate", gate) as (gate_port, gate_client), _server("specialist", specialist) as (_, spec_client):
            with self.assertRaisesRegex(RuntimeError, "cannot bind"):
                _check_port(gate_port)
            results = run_fifo(
                [(at, q, (2, 2)) for at, q in zip((0.0, 0.0, 0.01, 0.02), questions)],
                PanelPolicy(), "panel", (gate_client, spec_client), timeout=5,
            )

        self.assertEqual(gate_visits, [("referral", 128), ("local", 128)])
        self.assertEqual(specialist_visits, [("direct-one", 64), ("direct-two", 64), ("referral", 256)])
        referral, direct, second, local = results
        self.assertEqual(second["counts"], (1, 1))
        self.assertEqual(second["loads"], (0.13, 0.099))
        self.assertEqual([hop["tier"] for hop in referral["hops"]], ["gate", "specialist"])
        self.assertEqual([hop["tier"] for hop in local["hops"]], ["gate"])
        self.assertLessEqual(direct["completed"], second["hops"][0]["started"])
        self.assertLessEqual(second["completed"], referral["hops"][1]["started"])
        self.assertLessEqual(referral["hops"][0]["completed"], local["hops"][0]["started"])
        self.assertGreater(referral["hops"][1]["queue_seconds"], 0)
        self.assertGreaterEqual(referral["delay"], sum(hop["service_seconds"] for hop in referral["hops"]))
        self.assertEqual((referral["answer"], local["answer"]), ("9", "5"))

    def test_live_cli_scores_observed_and_pairs_cross_platform_replay(self):
        def outcome(**extra):
            return {"correct": False, "tokens": 3, "seconds": 0.02, "prompt_tokens": 2, **extra}

        with (
            _server("gate", lambda request: _response(request, "gate", unresolved=True)) as (gate, _),
            _server("specialist", lambda request: _response(request, "specialist", unresolved=False)) as (specialist, _),
            tempfile.TemporaryDirectory() as directory,
        ):
            source, output = Path(directory) / "rows.jsonl", Path(directory) / "paired.json"
            rows = [{
                "id": split, "split": split, "question": f"Question from {split}", "gold": "9",
                "gate": outcome(unresolved=True), "specialist": {str(cap): outcome() for cap in (64, 256, 768)},
            } for split in ("train", "calibration", "test")]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            main([
                str(source), "--out", str(output), "--timing-source", "A100", "--retime-calibration", "1",
                "--rate", "100", "--requests", "3", "--policy", "static-cascade", "--timeout", "5",
                "--gate-port", str(gate), "--specialist-port", str(specialist),
            ])
            report = json.loads(output.read_text())
        self.assertEqual(report["run"]["retimed_calibration_ids"], ["calibration"])
        self.assertIn("cross-platform A100", report["run"]["comparison"])
        self.assertEqual(report["fidelity"]["paired_requests"], 3)
        self.assertEqual(report["fidelity"]["decision_disagreements"], 0)
        self.assertEqual(report["observed"]["mean_quality"], 100)
        self.assertEqual(report["simulated"]["mean_quality"], 0)
        prediction = report["l20_calibrated"]
        self.assertEqual(prediction["observed"], report["observed"])
        self.assertEqual(prediction["simulated"]["mean_quality"], 0)
        setup, rate = report["run"]["setup_seconds"], report["run"]["decode_tokens_per_second"]
        self.assertAlmostEqual(prediction["requests"][0]["simulated"]["delay"], sum(s + 3 / r for s, r in zip(setup, rate)))
        self.assertAlmostEqual(report["requests"][0]["simulated"]["delay"], 0.04)
        self.assertTrue(all(row["id"] == "test" and row["referred"] and "answer" not in row for row in report["requests"]))

    def test_live_cli_a100_uses_registered_load_and_labels_hardware(self):
        aliases = {tier: MODEL_REVISIONS[tier][0] for tier in ("gate", "specialist")}
        version = "0.22.0+cu129"
        gate = {"correct": False, "unresolved": True, "tokens": 3, "seconds": 0.02, "prompt_tokens": 2}
        specialist = {"correct": False, "tokens": 4, "seconds": 0.03, "prompt_tokens": 2}
        rows = [{"id": split, "split": split, "question": f"{split} question", "gold": "9", "gate": gate,
                 "specialist": {str(cap): specialist for cap in (64, 256, 768)}}
                for split in ("train", "calibration", "test")]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()

        with (
            _server("gate", lambda r: _response(r, "gate", unresolved=True),
                    model=aliases["gate"], version=version) as (gate_port, _),
            _server("specialist", lambda r: _response(r, "specialist", unresolved=False),
                    model=aliases["specialist"], version=version) as (specialist_port, _),
            tempfile.TemporaryDirectory() as directory,
        ):
            source, manifest, output = (Path(directory) / name for name in ("rows.jsonl", "manifest.json", "paired.json"))
            source.write_bytes(raw)
            manifest.write_text(json.dumps({
                "input_sha256": hashlib.sha256(raw).hexdigest(), "collection_protocol": protocol_manifest(),
                "policies": ["static-cascade"], "seeds": [1], "load_multipliers": [0.75, 1.25],
                "rates_per_second": [75.0, 125.0], "calibration_full_depth_capacity_per_second": 100.0,
                "kv_capacity_mib": [1000, 2000], "kv_growth_mib_per_token": [0.11, 0.14],
            }))
            main([
                str(source), "--out", str(output), "--sim-manifest", str(manifest), "--serving-hardware", "A100",
                "--timing-source", "A100", "--requests", "3", "--policy", "static-cascade", "--timeout", "5",
                "--gate-port", str(gate_port), "--specialist-port", str(specialist_port),
            ])
            report = json.loads(output.read_bytes())
        run = report["run"]
        self.assertEqual((run["serving_hardware"], run["replay_empirical_timing_source"]), ("A100", "A100"))
        self.assertEqual((run["rate_per_second"], run["load_multiplier"], run["kv_budget_mib"]), (125.0, 1.25, [1000, 2000]))
        self.assertEqual(run["model_aliases"], aliases)
        self.assertEqual(run["serving_vllm_version"], version)
        self.assertIn("same hardware type (A100)", run["comparison"])
        self.assertNotIn("l20_calibrated", report)
        self.assertEqual(report["fidelity"]["paired_requests"], 3)

    def test_gpu_idle_check_fails_closed(self):
        uuid = "GPU-deadbeef-dead-beef-dead-beefdeadbeef"
        xml = (
            f"<nvidia_smi_log><gpu><uuid>{uuid}</uuid><mig_mode><current_mig>Disabled</current_mig></mig_mode>"
            "<processes></processes><fb_memory_usage><used>0 MiB</used></fb_memory_usage>"
            "<utilization><gpu_util>0 %</gpu_util><memory_util>0 %</memory_util></utilization></gpu></nvidia_smi_log>"
        )
        with patch("triage.gateway.subprocess.run", return_value=subprocess.CompletedProcess([], 0, xml.encode())):
            self.assertEqual(_idle_gpu(0), uuid)
        for old, replacement in (
            ("<processes>", "<processes><process_info><pid>42</pid></process_info>"),
            ("<processes>", "<processes>N/A"),
            ("<processes></processes>", ""),
            ("0 MiB", "1 MiB"),
            ("<gpu_util>0 %", "<gpu_util>1 %"),
            ("<memory_util>0 %", "<memory_util>N/A"),
            ("<current_mig>Disabled", "<current_mig>Enabled"),
        ):
            with self.subTest(replacement=replacement):
                busy = subprocess.CompletedProcess([], 0, xml.replace(old, replacement).encode())
                with patch("triage.gateway.subprocess.run", return_value=busy), self.assertRaises(RuntimeError):
                    _idle_gpu(0)


if __name__ == "__main__":
    unittest.main()
