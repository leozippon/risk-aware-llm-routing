"""Sparse scheduler observation for vLLM 0.22.0, synchronous legacy V1 only."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from time import monotonic


EVENTS_ENV = "STAGE1_LIVE_SCHEDULER_EVENTS"


def summarize_events(path: Path | None, start: float, end: float) -> dict:
    """Count events in one policy window; never time unmatched preemptions."""
    if path is None:
        return {"status": "missing", "reason": "no scheduler observer"}
    denials = preemptions = 0
    blocked = []
    try:
        with path.open(encoding="utf-8") as file:
            if not file.readline().endswith("\n"):  # Pool geometry, checked at startup.
                raise ValueError("missing pool header")
            for line in file:
                if not line.endswith("\n"):
                    raise ValueError("partial scheduler event")
                match json.loads(line):
                    case [t, "deny"] if math.isfinite(t):
                        denials += int(start <= t <= end)
                    case [t, "preempt"] if math.isfinite(t):
                        preemptions += int(start <= t <= end)
                    case [t, "resume", since] if math.isfinite(since) and math.isfinite(t) and since <= t:
                        if start <= since <= t <= end:
                            blocked.append(t - since)
                    case _:
                        raise ValueError("invalid scheduler event")
        if len(blocked) > preemptions:
            raise ValueError("more resumes than preemptions in window")
    except (OSError, ValueError, TypeError):
        return {"status": "missing", "reason": "local scheduler event stream unreadable or incomplete"}
    total = math.fsum(blocked) if blocked else None
    return {"status": "observed", "allocation_denials": denials, "preemptions": preemptions,
            "unresumed_n": preemptions - len(blocked),
            "preemption_blocked": {"n": len(blocked), "sum_seconds": total,
                                   "mean_seconds": total / len(blocked) if total is not None else None,
                                   "max_seconds": max(blocked, default=None)}}


if os.environ.get(EVENTS_ENV):  # Do not import vLLM in the controller or CPU-only readers.
    from vllm.v1.core.sched.scheduler import Scheduler  # type: ignore[import-not-found]
    from vllm.v1.kv_cache_interface import get_kv_cache_spec_kind  # type: ignore[import-not-found]

    from .physics import describe_group, pool_geometry

    class ObservedScheduler(Scheduler):
        """Wrap native actions without changing request state, plans or results."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.use_v2_model_runner or self.scheduler_config.async_scheduling:
                raise ValueError("Stage 1 live observation requires synchronous legacy V1")
            mgr = self.kv_cache_manager
            cfg = mgr.kv_cache_config
            geometry = pool_geometry(cfg.num_blocks, mgr.block_pool.get_num_free_blocks(),
                                     [t.size for t in cfg.kv_cache_tensors],
                                     [describe_group(g, get_kv_cache_spec_kind(g.kv_cache_spec).value)
                                      for g in cfg.kv_cache_groups])
            self._events_path = Path(os.environ[EVENTS_ENV])
            self._events_file = self._events_path.open("x", encoding="utf-8", buffering=1)
            self._events_file.write(json.dumps(geometry) + "\n")
            self._preempted_at: dict[str, float] = {}
            self._native_allocate = mgr.allocate_slots
            mgr.allocate_slots = self._observe_allocation

        def _event(self, *fields) -> None:
            if not self._events_file.closed:
                try:
                    self._events_file.write(json.dumps(fields) + "\n")
                except OSError:
                    # Disable observation, not scheduling. Remove the partial stream
                    # so the reader doesn't manufacture zeroes from a broken writer.
                    logging.getLogger(__name__).warning("Stage 1 scheduler event writing failed", exc_info=True)
                    try:
                        self._events_file.close()
                    except OSError:
                        pass
                    try:
                        self._events_path.unlink(missing_ok=True)
                    except OSError:
                        logging.getLogger(__name__).warning("Could not discard partial scheduler events", exc_info=True)

        def _observe_allocation(self, *args, **kwargs):
            result = self._native_allocate(*args, **kwargs)
            if result is None:
                self._event(monotonic(), "deny")
            return result

        def _preempt_request(self, request, timestamp):
            result = super()._preempt_request(request, timestamp)
            now = monotonic()
            self._preempted_at[request.request_id] = now
            self._event(now, "preempt")
            return result

        def schedule(self):
            result = super().schedule()
            # Legacy V1 exposes real admissions from PREEMPTED separately from
            # regularly scheduled decode; never traverse live requests or pages.
            if self._preempted_at and (resumed := result.scheduled_cached_reqs.resumed_req_ids):
                now = monotonic()
                for request_id in resumed:
                    if (since := self._preempted_at.pop(request_id, None)) is not None:
                        self._event(now, "resume", since)
            return result

        def _free_request(self, request, delay_free_blocks=False):
            result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
            if self._preempted_at:
                self._preempted_at.pop(request.request_id, None)
            return result
