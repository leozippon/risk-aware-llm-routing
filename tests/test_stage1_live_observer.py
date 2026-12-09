"""CPU invariants for the pinned scheduler hooks and event-window readout."""

import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from triage.stage1 import live_observer


class NativeScheduler:
    """Only the v0.22.0 fields used by the observer; no request/page iteration API."""

    def __init__(self):
        group = SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16, page_size_bytes=64,
                                                              real_page_size_bytes=64), layer_names=["layer"])
        self.kv_cache_manager = SimpleNamespace(
            kv_cache_config=SimpleNamespace(num_blocks=4, kv_cache_tensors=[SimpleNamespace(size=256)],
                                            kv_cache_groups=[group]),
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 3),
            allocate_slots=lambda request, *, granted: request if granted else None,
        )
        self.scheduler_config = SimpleNamespace(async_scheduling=False)
        self.use_v2_model_runner = False
        self.output = SimpleNamespace(scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()))

    def _preempt_request(self, request, timestamp):
        self.native_preemption = (request, timestamp)

    def _free_request(self, request, delay_free_blocks=False):
        return request, delay_free_blocks

    def schedule(self):
        return self.output


def _engine_module(path):
    scheduler = ModuleType("vllm.v1.core.sched.scheduler")
    scheduler.Scheduler = NativeScheduler  # type: ignore[attr-defined]
    interface = ModuleType("vllm.v1.kv_cache_interface")
    interface.get_kv_cache_spec_kind = lambda _: SimpleNamespace(value="full_attention")  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location("triage.stage1._test_live_observer", live_observer.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with (patch.dict(sys.modules, {m.__name__: m for m in (scheduler, interface)}),
          patch.dict(os.environ, {live_observer.EVENTS_ENV: str(path)})):
        spec.loader.exec_module(module)
        engine = module.ObservedScheduler()
    return module, engine


class Stage1LiveObserverTest(unittest.TestCase):
    def test_native_results_and_only_sparse_events(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            module, engine = _engine_module(path)
            self.addCleanup(engine._events_file.close)
            request = SimpleNamespace(request_id="do-not-persist-this-id")
            allocate = engine.kv_cache_manager.allocate_slots
            with patch.object(module, "monotonic", side_effect=[2.0, 3.0, 4.0, 5.0, 9.0]):
                self.assertIs(allocate(request, granted=True), request)
                self.assertIs(engine.schedule(), engine.output)
                self.assertIsNone(allocate(request, granted=False))
                self.assertIsNone(engine._preempt_request(request, 1.25))
                self.assertEqual(engine.native_preemption, (request, 1.25))
                self.assertIs(engine.schedule(), engine.output)  # Not yet resumed.
                engine.output.scheduled_cached_reqs.resumed_req_ids.add(request.request_id)
                self.assertIs(engine.schedule(), engine.output)
                engine.output.scheduled_cached_reqs.resumed_req_ids.clear()
                engine._preempt_request(request, 4.75)  # A second episode for the same request.
                engine.output.scheduled_cached_reqs.resumed_req_ids.add(request.request_id)
                self.assertIs(engine.schedule(), engine.output)  # Only after first policy's cutoff.
            header, *events = map(json.loads, path.read_text().splitlines())
            self.assertEqual(header, dict(total_blocks=4, allocatable_blocks=3, tensor_bytes=[256], bytes_per_block=64,
                                          groups=[dict(kind="full_attention", block_tokens=16, layers=1,
                                                       padded_bytes_per_layer_page=64, logical_bytes_per_layer_page=64)]))
            self.assertEqual(events, [[2.0, "deny"], [3.0, "preempt"], [4.0, "resume", 3.0],
                                      [5.0, "preempt"], [9.0, "resume", 5.0]])
            first = live_observer.summarize_events(path, 1.0, 6.0)
            self.assertEqual(first, dict(status="observed", allocation_denials=1, preemptions=2, unresumed_n=1,
                                         preemption_blocked=dict(n=1, sum_seconds=1.0, mean_seconds=1.0, max_seconds=1.0)))
            later = live_observer.summarize_events(path, 8.0, 10.0)
            self.assertEqual((later["preemptions"], later["unresumed_n"]), (0, 0))
            self.assertEqual(later["preemption_blocked"],
                             dict(n=0, sum_seconds=None, mean_seconds=None, max_seconds=None))

    def test_abort_does_not_create_a_latency_and_writer_failure_is_missing(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            module, engine = _engine_module(path)
            self.addCleanup(engine._events_file.close)
            request = SimpleNamespace(request_id="aborted")
            with patch.object(module, "monotonic", return_value=2.0):
                engine._preempt_request(request, 1.75)
                self.assertEqual(engine._free_request(request, True), (request, True))
                self.assertFalse(engine._preempted_at)
            result = live_observer.summarize_events(path, 1.0, 3.0)
            self.assertEqual((result["preemptions"], result["unresumed_n"]), (1, 1))
            self.assertIsNone(result["preemption_blocked"]["mean_seconds"])
            with patch.object(engine._events_file, "write", side_effect=OSError), self.assertLogs(module.__name__):
                self.assertIsNone(engine.kv_cache_manager.allocate_slots(request, granted=False))
            self.assertEqual(live_observer.summarize_events(path, 1.0, 3.0)["status"], "missing")
