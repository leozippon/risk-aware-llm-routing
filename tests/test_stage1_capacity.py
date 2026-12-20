"""CPU invariants of the capacity prediction, steady window, closed loop and partial runs."""

from functools import partial
import gzip
import json
from io import StringIO
from math import ceil
from pathlib import Path
from threading import Lock
from time import sleep

import pytest

from triage.stage1 import capacity, inference, live
from triage.stage1.capacity import Server, Step


GAMMA, BLOCK_MIB = .125, 2.  # 16-token blocks.


def test_prediction_is_the_smaller_limit_and_matches_the_moment_crossover():
    visits = [(40, 100), (200, 100), (40, 900)]
    tokens, area = 1100, 40 * 100 + 200 * 100 + 40 * 900 + (100**2 + 100**2 + 900**2) / 2
    for pool in (200., 800., 3200.):
        claim = capacity.predict(visits, GAMMA, 8, pool)
        assert claim["footprint_mib"] == pytest.approx(GAMMA * area / tokens)
        assert claim["n_star"] == pytest.approx(min(8, pool / claim["footprint_mib"]))
        assert claim["binding"] == ("memory" if claim["footprint_mib"] > pool / 8 else "slots")
        assert (claim["binding"] == "memory") == (claim["length_ratio"] > claim["crossover_length_ratio"])
    # Equal M/B gives the same limit per slot, whatever the number of slots.
    half, double = capacity.predict(visits, GAMMA, 8, 100.), capacity.predict(visits, GAMMA, 16, 200.)
    assert half["n_star"] / 8 == pytest.approx(double["n_star"] / 16)


def test_plan_never_starts_a_pool_below_the_longest_context():
    rows = [dict(specialist={str(cap): dict(prompt_tokens=100, tokens=200 + cap + i) for cap in inference.DEPTHS})
            for i in range(96)]
    measured = dict(pool=dict(allocatable_blocks=1156, bytes_per_block=2359296), gamma_mib_per_token=.140625, block_tokens=16)
    for context, expected in ((9248, 578), (12000, 750)):
        plan = capacity.make_plan(rows, dict(measured, max_model_len=context), {})
        half = [cell for cell in plan["cells"] if cell["pool_ratio"] < 1]
        assert len(plan["cells"]) == 16 and {cell["blocks"] for cell in half} == {expected}
        assert half[0]["pool_ratio"] == expected / 1156
        assert all(96 * cell["passes"] >= 3 * cell["slots"] + cell["needed_visits"] for cell in plan["cells"])


def test_window_excludes_ramp_and_drain_and_rejects_short_or_unsaturated_runs():
    steps = [Step(0, 1, 3, 1, 0, 0, 16, 0), Step(1, 2, 2, 2, 0, 0, 16, 1), Step(9, 0, 0, 0, 0, 0, 0, 0)]
    finished = [.5, 2, 3, 4, 5, 7, 8]
    # Two visits were running when both slots first filled, so one turnover ends at t=3.
    assert capacity.steady_window(steps, finished, 5, slots=2, needed=2) == (3, 5)
    with pytest.raises(ValueError, match="holds 2 completed visits; 3 are needed"):
        capacity.steady_window(steps, finished, 5, slots=2, needed=3)
    with pytest.raises(ValueError, match="ever filled"):
        capacity.steady_window(steps, finished, 5, slots=4, needed=1)
    memory_first = [steps[0]._replace(denials=1), *steps[1:]]
    assert capacity.steady_window(memory_first, finished, 5, slots=4, needed=2) == (.5, 5)


def _vllm(visits, slots, blocks):
    """vLLM 0.22 FCFS rules in virtual time: admit a whole current sequence, preempt the newest."""
    def pages(tokens):
        return ceil(tokens / 16)

    t, left, waiting, running, lines, rows = 0., list(visits), [], [], [], []

    def submit():
        if left:
            prompt, output = left.pop(0)
            waiting.append(dict(p=prompt, z=output, computed=0, generated=0, started=t))

    for _ in range(2 * slots):
        submit()
    while running or waiting:
        used, preempted, denials, scheduled = sum(pages(r["computed"]) for r in running), 0, 0, {}
        for request in list(running):
            while request in running and used + pages(request["computed"] + 1) - pages(request["computed"]) > blocks:
                victim = running.pop()
                used -= pages(victim["computed"])
                victim["computed"] = 0
                waiting.insert(0, victim)
                preempted, denials = preempted + 1, denials + 1
            if request in running:
                used += pages(request["computed"] + 1) - pages(request["computed"])
                request["computed"] += 1
                scheduled[id(request)] = 1
        while not preempted and waiting and len(running) < slots:
            need = waiting[0]["p"] + waiting[0]["generated"]
            if used + pages(need) > blocks:
                denials += 1
                break
            request = waiting.pop(0)
            request["computed"], scheduled[id(request)], used = need, need, used + pages(need)
            running.append(request)
        lines.append(dict(t=t, running=len(running), waiting=len(waiting), preemptions=preempted, denials=denials, used=used,
                          seq=[[r["computed"], scheduled[id(r)], [pages(r["computed"])]] for r in running]))
        t += 1.
        for request in list(running):
            request["generated"] += 1
            if request["generated"] == request["z"]:
                running.remove(request)
                rows.append(dict(prompt_tokens=request["p"], tokens=request["z"], started=request["started"], completed=t - .5))
                submit()
    lines.append(dict(t=t, running=0, waiting=0, preemptions=0, denials=0, used=0, seq=[]))
    return rows, capacity.read_steps(json.dumps(line) + "\n" for line in lines)


def _cell(visits, slots, blocks, needed=20):
    return dict(capacity.predict(visits, GAMMA, slots, blocks * BLOCK_MIB), name="cell", slots=slots, blocks=blocks, cap=0,
                needed_visits=needed)


def test_native_scheduling_rules_reproduce_the_limit_and_expose_recomputation():
    visits = [(20 + 7 * i % 60, 40 + 37 * i % 400) for i in range(160)]
    for slots, blocks, binding in ((8, 2000, "slots"), (16, 80, "memory")):
        cell = _cell(visits, slots, blocks)
        rows, steps = _vllm(visits, slots, blocks)
        summary = capacity.summarize(cell, rows, steps, GAMMA, BLOCK_MIB)
        assert (cell["binding"], summary["binding"], capacity.judge(cell, summary)) == (binding, binding, "supported")
        assert summary["n_star_realized"] == pytest.approx(cell["n_star"])
        assert all(rate["tokens_per_stream_second"] <= 1 for rate in summary["stream_rate_by_running"].values())
        recomputed = summary["whole_cell"]["recomputed_tokens"]
        assert (recomputed > 0) == (summary["whole_cell"]["preemptions"] > 0) == (binding == "memory")
    assert capacity.judge(cell, dict(summary, binding="slots")) == "refuted"
    assert capacity.judge(cell, dict(summary, ratio_to_prediction=.84)) == "refuted"
    # A trace that misses work or an undrained engine must not yield a result.
    with pytest.raises(ValueError, match="reconcile"):
        capacity.summarize(cell, rows, [step._replace(computed=0) for step in steps], GAMMA, BLOCK_MIB)
    with pytest.raises(ValueError, match="empty engine"):
        capacity.summarize(cell, rows, steps[:-1], GAMMA, BLOCK_MIB)


class Client:
    """Completes after a short delay and records how many visits were outstanding."""

    def __init__(self, fail=()):
        self.lock, self.active, self.levels, self.order, self.fail = Lock(), 0, [], [], fail

    def generate(self, question, depth=0, *, domain):
        with self.lock:
            self.active += 1
            self.levels.append(self.active)
            self.order.append(question)
        sleep(.005)
        with self.lock:
            self.active -= 1
        if question in self.fail:
            raise inference.ProtocolError("bad response")
        return dict(prompt_tokens=10, tokens=5, reasoning_tokens=0, final_tokens=5, status="valid", text="private")


def _questions(n):
    return [live.Question(f"id{i}", "math", f"q{i}") for i in range(n)]


def test_closed_loop_holds_twice_the_slots_until_questions_run_out():
    client, futures = Client(), []
    capacity.closed_loop(client, _questions(60), 0, 8, futures, lambda: None, timeout=5)
    assert len(futures) == 60 and max(client.levels) == 8
    assert min(client.levels[8:]) >= 7  # A finished visit is replaced at once; the list never waits for a batch.
    assert set(client.order[:8]) == {f"q{i}" for i in range(8)}


def _run(client, check=lambda: None, timeout=5.):
    record: dict = {}
    server = Server(client, StringIO('{"t": 1, "run'), check)  # A trace cut mid-line, as after SIGTERM.
    return record, partial(capacity.run_cell, record, _cell([(10, 5), (10, 6)], 2, 50), _questions(30), server,
                           GAMMA, BLOCK_MIB, timeout=timeout)


def test_failed_and_stopped_cells_stay_explicit_and_unjudged(monkeypatch):
    monkeypatch.setattr(live, "_metrics", lambda port: live.Metrics(0, 0, 0., 0))
    record, run = _run(Client(fail={"q3"}))
    run()
    assert (record["status"], record["verdict"], record["reason"]) == ("partial", "not tested", "1 visits failed")
    assert [v["state"] for v in record["visits"]].count("completed") == 29 and "private" not in json.dumps(record)

    def preempted():
        if len(client.order) > 4:
            raise SystemExit(143)

    client = Client()
    record, run = _run(client, preempted)
    with pytest.raises(SystemExit):
        run()
    assert record["status"] == "partial" and record["reason"] == "SystemExit: 143" and len(record["visits"]) == 30
    record, run = _run(Client(), timeout=0.)
    with pytest.raises(TimeoutError):
        run()
    result = capacity.aggregate(dict(cells=[dict(name="cell"), dict(name="other")]), dict(cell=record))
    assert (result["claim"], result["complete"]) == ("inconclusive", False)
    assert [cell["status"] for cell in result["cells"]] == ["partial", "not run"]


def test_resume_reuses_only_complete_cells_of_the_identical_plan(tmp_path):
    prior, dest = tmp_path / "prior", tmp_path / "dest"
    plan = dict(cells=[dict(name="done"), dict(name="partial"), dict(name="absent")])
    for directory in (prior, dest):
        directory.mkdir()
        (directory / "predictions.json").write_text(json.dumps(plan))
    for name, status in (("done", "complete"), ("partial", "partial")):
        capacity._save(prior / f"{name}.json.gz", dict(status=status, verdict="supported"))
    assert list(capacity.resume_cells(prior, dest, plan)) == ["done"]
    assert sorted(p.name for p in dest.iterdir()) == ["done.json.gz", "predictions.json"]
    assert json.loads(gzip.decompress((dest / "done.json.gz").read_bytes()))["status"] == "complete"
    (prior / "predictions.json").write_text("{}")
    with pytest.raises(ValueError, match="different plan"):
        capacity.resume_cells(prior, dest, plan)


def test_command_changes_only_the_limits_and_observer():
    engine = dict(engine_args=inference.engine_args("qwen3", 9248, 2729705472))
    live_command = live._engine_command(engine, "specialist", Path("weights"), capacity.PORT)
    command = capacity.serving_command(engine, Path("weights"), 16, 579 * 2359296)
    changed = {live_command[i - 1]: new for i, (old, new) in enumerate(zip(live_command, command, strict=True)) if old != new}
    assert changed == {"--max-num-seqs": "16", "--kv-cache-memory-bytes": "1366032384",
                       "--scheduler-cls": "triage.stage1.physics.ObservedScheduler"}
