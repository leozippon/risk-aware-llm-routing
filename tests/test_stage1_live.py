"""CPU-only tests of real loopback concurrency, sampled state and negative paths."""

from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from triage.stage1.live import (
    METRICS, QUEUE_COUNT, QUEUE_SUM, Metrics, Question, _capture_policies, _checked_score_marker, _engine_command,
    _public_questions, _queue_time, _run, _wait_for_arrival, compare, main, measure, parse_metrics, pressure,
)


def _prometheus(running=0, waiting=0, kv=0.0, preemptions: float = 0):
    return "\n".join(f'{name}{{engine="0",model_name="test"}} {value}'
                     for name, value in zip(METRICS, (running, waiting, kv, preemptions), strict=True))


def _queue_histogram(n, seconds):
    return f'\n{QUEUE_COUNT}{{engine="0",model_name="test"}} {n}\n{QUEUE_SUM}{{engine="0",model_name="test"}} {seconds}'


class HTTPClient:
    def __init__(self, port):
        self.port = port

    def generate(self, question, depth=0, *, domain):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        start = monotonic()
        try:
            payload = json.dumps(dict(question=question, depth=depth, domain=domain))
            conn.request("POST", "/v1/completions", body=payload)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                result = json.load(response)
            result["seconds"] = monotonic() - start
            return result
        finally:
            conn.close()


@contextmanager
def _engine(tier, respond, *, healthy=True, queue_seconds=None):
    active = finished = 0
    lock = Lock()
    peak_scraped = Event()
    calls: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(b"", 200 if healthy else 503)
                return
            if self.path != "/metrics":
                self.reply(b"not found", 404)
                return
            with lock:
                count = active
                if count >= 2:
                    peak_scraped.set()
                histogram = _queue_histogram(finished, finished * queue_seconds) if queue_seconds is not None else ""
            self.reply((_prometheus(count, int(count >= 2), .95 if count >= 2 else .4 if count else 0) + histogram).encode())

        def do_POST(self):
            nonlocal active, finished
            raw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/completions" or raw.keys() != {"question", "domain", "depth"}:
                self.reply(b"bad request", 400)
                return
            with lock:
                calls.append(raw)
                active += 1
            try:
                ok = respond(raw, peak_scraped)
            finally:
                with lock:
                    active -= 1
                    finished += 1
            if not ok:
                self.reply(b"test failure", 503)
                return
            resolved = dict(prompt_tokens=15, tokens=5, reasoning_tokens=0, final_tokens=5, status="valid",
                            final_budget_reached=False, format_valid=True, text=r"\boxed{9}")
            if tier == "gate":
                resolved["unresolved"] = raw["question"] == "refer me"
            self.reply(json.dumps(resolved).encode())

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            port = server.server_address[1]
            yield port, HTTPClient(port), calls
        finally:
            server.shutdown()
            thread.join()


class Policy:
    def choose(self, policy, domain, question, state):
        assert len(state) == 2 and all(len(tier) == 3 for tier in state)
        return {"refer me": ("R", 512), "go direct": ("S", 0), "stay local": ("G", 0)}[question]


class Stage1LiveTest(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_cold_referral_and_sampled_engine_state(self):
        specialist_entered = Event()

        def gate(request, peak):
            if request["question"] == "refer me":
                with scheduler_events[0].open("a") as file:
                    file.write(json.dumps([monotonic(), "deny"]) + "\n")
            return specialist_entered.wait(2) and peak.wait(2)

        def specialist(_, peak):
            specialist_entered.set()
            return peak.wait(2)

        events = [(.00, Question("r", "math", "refer me")), (.01, Question("s", "math", "go direct")),
                  (.02, Question("g", "math", "stay local"))]
        with (TemporaryDirectory() as temp,
              _engine("gate", gate, queue_seconds=.125) as (gp, gc, gate_calls),
              _engine("specialist", specialist, queue_seconds=.25) as (sp, sc, spec_calls)):
            scheduler_events = (Path(temp) / "gate.jsonl", Path(temp) / "specialist.jsonl")
            for path in scheduler_events:
                path.write_text("{}\n")
            observed = await measure(events, Policy(), "test-policy", (gc, sc), (gp, sp), timeout=4, interval=.01,
                                     scheduler_events=scheduler_events)
        rows = observed["requests"]
        self.assertEqual(observed["failures"], 0)
        self.assertEqual([row["arrival"] for row in rows], [at for at, _ in events])
        self.assertEqual([[h["tier"] for h in row["hops"]] for row in rows], [["gate", "specialist"], ["specialist"], ["gate"]])
        self.assertEqual({call["question"] for call in gate_calls}, {"refer me", "stay local"})
        self.assertEqual({(call["question"], call["depth"]) for call in spec_calls}, {("go direct", 0), ("refer me", 512)})
        # Each engine observed two actual simultaneous HTTP handlers; the first
        # request could not complete until the second entered and was scraped.
        tiers = observed["pressure"]["tiers"]
        self.assertEqual([t["max_running"] for t in tiers.values()], [2, 2])
        self.assertEqual(tiers["gate"]["scheduler_events"]["allocation_denials"], 1)
        for tier, seconds in (("gate", .125), ("specialist", .25)):
            self.assertEqual(tiers[tier]["admission_queue"], dict(status="observed", n=2, sum_seconds=2 * seconds,
                                                                 mean_seconds=seconds))
            self.assertIsNone(tiers[tier]["scheduler_events"]["preemption_blocked"]["mean_seconds"])
        self.assertGreater(observed["pressure"]["simultaneous"]["both_running"]["seconds"], 0)
        self.assertLess(rows[2]["hops"][0]["started"], rows[0]["hops"][0]["completed"])
        self.assertLess(rows[0]["hops"][1]["started"], rows[1]["hops"][0]["completed"])
        self.assertLessEqual(rows[0]["hops"][0]["completed"], rows[0]["hops"][1]["started"])

        simulated = [dict(id=r["id"], arrival=r["arrival"], completed=r["arrival"]+1, delay=1.,
                          mode="G", cap=0, correct=False, referred=False) for r in rows]
        paired = compare(observed, simulated, {}, {r["id"]: {"answer": "9"} for r in rows}, Path("unused"), {})
        self.assertEqual(paired["observed"]["quality_points"], 100.)
        self.assertEqual(paired["fidelity"]["mode_disagreement"], 2)
        self.assertNotIn("candidate", paired["requests"][0]["observed"])
        self.assertIn("candidate", rows[0])

    async def test_http_503_retains_arrival_and_later_policy_runs(self):
        first_call = Event()

        def gate(*_):
            already_called = first_call.is_set()
            first_call.set()
            return already_called

        events = [(0., Question("same-id", "math", "stay local")), (.04, Question("same-id", "math", "stay local"))]
        with TemporaryDirectory() as path, _engine("gate", gate) as (gp, gc, _), _engine("specialist", lambda *_: True) as (sp, sc, _):
            out = Path(path)
            capture = await _capture_policies(out, events, Policy(), ("first", "later"), (gc, sc), (gp, sp), timeout=2)
            measured = json.loads((out / "first.private-measurement.json").read_text())
            later = json.loads((out / "later.private-measurement.json").read_text())
        self.assertTrue(capture["first"]["safe_to_continue"])
        self.assertEqual(later["failures"], 0)
        self.assertEqual(measured["failures"], 1)
        self.assertEqual([r["index"] for r in measured["requests"]], [0, 1])
        self.assertEqual(measured["requests"][0]["error"]["detail"], "HTTP 503")
        replayed = [dict(id=q.id, arrival=at, completed=at+1, delay=1., mode="G", cap=0, correct=True, referred=False)
                    for at, q in events]
        paired = compare(measured, replayed, {}, {"same-id": {"answer": "9"}}, Path("unused"), {})
        observed = paired["observed"]
        self.assertEqual((observed["n"], observed["completed_n"], observed["failure_rate"]), (2, 1, .5))
        self.assertAlmostEqual(observed["goodput"], 1 / measured["elapsed_seconds"])
        self.assertEqual(paired["fidelity"]["n"], 1)
        self.assertIsNone(paired["requests"][0]["delay_delta_seconds"])
        self.assertIsNone(paired["requests"][0]["mode_disagreement"])
        self.assertNotIn("completed", paired["requests"][0]["observed"])

    async def test_late_arrival_cannot_use_a_later_http_scrape(self):
        release = Event()
        first_arrival = None

        async def late(planned):
            nonlocal first_arrival
            if first_arrival is None:
                first_arrival = planned
            await _wait_for_arrival(planned + (.055 if planned == first_arrival else .13))

        class Recorder:
            def choose(self, policy, domain, question, state):
                if question == "second":
                    release.set()
                return "G", 0

        events = [(0., Question("a", "math", "first")), (.03, Question("b", "math", "second"))]
        with (
            _engine("gate", lambda request, _: request["question"] == "second" or release.wait(2)) as (gp, gc, _),
            _engine("specialist", lambda *_: True) as (sp, sc, _),
            patch("triage.stage1.live._wait_for_arrival", late),
        ):
            measured = await measure(events, Recorder(), "causal", (gc, sc), (gp, sp), timeout=3, interval=.01)
        row = measured["requests"][1]
        self.assertEqual(measured["failures"], 0)
        self.assertTrue(any(row["arrival"] < s["t"] <= row["decision"] and s["state"][0][0] == 1 for s in measured["metrics"]))
        self.assertEqual(row["state"][0], (0, 0, 0.0))
        self.assertLessEqual(row["arrival_snapshot_ended"], row["arrival"])
        self.assertAlmostEqual(row["arrival_snapshot_age_seconds"], row["arrival"] - row["arrival_snapshot_ended"])
        self.assertGreaterEqual(row["dispatch_lag_seconds"], .05)
        self.assertAlmostEqual(row["delay"], row["completed"] - row["arrival"])

    async def test_timeout_preserves_settled_and_unresolved_rows_before_safe_drain(self):
        def slow(*_):
            Event().wait(.25)
            return True

        events = [(0., Question("a", "math", "stay local")), (.02, Question("b", "math", "go direct"))]
        with _engine("gate", lambda *_: True) as (gp, gc, _), _engine("specialist", slow) as (sp, sc, _):
            measured = await measure(events, Policy(), "partial", (gc, sc), (gp, sp), timeout=.15, interval=.01)
        self.assertEqual(measured["termination"], "timeout")
        self.assertTrue(measured["safe_to_continue"])
        self.assertEqual(measured["censored"], 1)
        self.assertEqual([row["status"] for row in measured["requests"]], ["completed", "unresolved"])
        self.assertEqual(measured["requests"][1]["pending_tier"], "specialist")
        self.assertEqual(measured["elapsed_seconds"], .15)

    async def test_drain_health_failure_preserves_policy_and_blocks_next(self):
        events = [(0., Question("g", "math", "stay local"))]
        with (
            TemporaryDirectory() as path,
            _engine("gate", lambda *_: False, healthy=False) as (gp, gc, calls),
            _engine("specialist", lambda *_: True) as (sp, sc, _),
        ):
            out = Path(path)
            capture = await _capture_policies(out, events, Policy(), ("first", "later"), (gc, sc), (gp, sp), timeout=2)
            measured = json.loads((out / "first.private-measurement.json").read_text())
            self.assertFalse((out / "later.private-measurement.json").exists())
        self.assertEqual(len(calls), 1)
        self.assertFalse(capture["first"]["safe_to_continue"])
        self.assertEqual(capture["later"]["status"], "not_run")
        replayed = [dict(id="g", arrival=0., completed=1., delay=1., mode="G", cap=0, correct=True, referred=False)]
        paired = compare(measured, replayed, {}, {}, Path("unused"), {})
        self.assertEqual(paired["observed"]["failure_rate"], 1.)
        self.assertIsNone(paired["observed"]["mean_delay_cost"])
        self.assertIsNone(paired["observed"]["p99_seconds"])
        self.assertIsNone(paired["fidelity"]["mean_delay_delta_seconds"])

    def test_metrics_fail_closed_and_use_counter_deltas(self):
        self.assertEqual(parse_metrics(_prometheus(8, 2, .9, 5)), Metrics(8, 2, .9, 5))
        for text in (_prometheus(9), _prometheus(kv=1.1), _prometheus(preemptions=.1),
                     _prometheus().split("\n", 1)[1], _prometheus() + "\n" + _prometheus()):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_metrics(text)
        baseline, pressured, final = (
            dict(t=t, scrape_started=t, scrape_seconds=.01, state=states, preemptions=counters)
            for t, states, counters in [(0., ((0, 0, 0.), (0, 0, 0.)), (10, 4)),
                                        (1., ((2, 1, .9), (1, 0, .95)), (11, 6)),
                                        (3., ((0, 0, 0.), (0, 0, 0.)), (12, 6))]
        )
        result = pressure([baseline, pressured, final], 2.)
        self.assertEqual(result["tiers"]["gate"]["preemptions"], 2)
        self.assertEqual(result["simultaneous"]["both_kv_ge_90"]["seconds"], 1.)
        self.assertEqual(result["simultaneous"]["both_queued"]["seconds"], 0.)
        with self.assertRaisesRegex(ValueError, "counter reset"):
            pressure([baseline, pressured, {**final, "preemptions": (0, 0)}], 2.)

    def test_queue_histogram_is_optional_and_counts_finished_visits(self):
        def measured(n, seconds):
            return parse_metrics(_prometheus() + _queue_histogram(n, seconds))

        base, final = measured(8, 3.0), measured(10, 3.5)
        self.assertEqual(base.state, (0, 0, 0.0))
        self.assertEqual(_queue_time([base, final], 2, drained=True),
                         dict(status="observed", n=2, sum_seconds=.5, mean_seconds=.25))
        self.assertEqual(_queue_time([base, base], 0, drained=True),
                         dict(status="observed", n=0, sum_seconds=None, mean_seconds=None))
        for bad in ("", f"\n{QUEUE_SUM} 3", _queue_histogram(8.5, 3), _queue_histogram(8, "bogus"),
                    _queue_histogram(8, -3), _queue_histogram(8, 3) + f"\n{QUEUE_SUM} 3",
                    _queue_histogram(8, 3).replace(f'{QUEUE_COUNT}{{engine="0"', f'{QUEUE_COUNT}{{engine="1"')):
            with self.subTest(bad=bad):
                invalid = parse_metrics(_prometheus() + bad)
                self.assertEqual(invalid, Metrics(0, 0, 0, 0))
                self.assertEqual(_queue_time([base, invalid], 0, drained=True)["status"], "missing")
        for points, hops, drained in (([final, base], 0, True), ([base, final], 3, True),
                                      ([base, final], 0, False), ([base, measured(8, 3.5)], 0, True)):
            self.assertIsNone(_queue_time(points, hops, drained=drained)["n"])

    def test_live_starts_with_prefetch_and_preserves_measured_flags(self):
        flags = ["--no-async-scheduling", "--max-num-seqs", "8"]
        command = _engine_command({"engine_args": flags}, "gate", Path("weights"), 8021)
        self.assertEqual(command[command.index(flags[0]):command.index(flags[0]) + len(flags)], flags)
        self.assertEqual(command[command.index("--safetensors-load-strategy") + 1], "prefetch")
        self.assertEqual(command[command.index("--scheduler-cls") + 1], "triage.stage1.live_observer.ObservedScheduler")
        with patch("triage.stage1.live._run") as run, patch("triage.stage1.live.os.umask"):
            main(["dual", "input", "--frozen-dir", "freeze"])
        args = run.call_args.args[0]
        self.assertEqual(args.startup_timeout, 900)
        args.startup_timeout = 901
        with self.assertRaisesRegex(ValueError, "startup timeout"):
            _run(args)

    def test_scoring_marker_preflight_needs_only_public_metadata(self):
        marker = {"schema": 1, "phase": "test", "inputs_sha256": {
            "policy_header_sha256": "freeze", "panel_manifest": "panel",
            "panel_questions": {"test": "questions"}, "wasi_inventory": "wasi",
        }}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.scoring.json"
            path.write_text(json.dumps(marker))
            self.assertEqual(_checked_score_marker(path, freeze="freeze", panel="panel", questions="questions", wasi="wasi"), marker)
            with self.assertRaisesRegex(ValueError, "scoring marker"):
                _checked_score_marker(path, freeze="wrong", panel="panel", questions="questions", wasi="wasi")

    def test_questions_only_reader_refuses_hidden_data(self):
        row = dict(id="example", split="test", domain="code", question="public problem", cases=[])
        with self.assertRaisesRegex(ValueError, "questions-only"):
            _public_questions(json.dumps(row).encode())


if __name__ == "__main__":
    unittest.main()
