"""Unit tests for triage.live: V1 capacity & T5 occupancy variance, V2 plateau invariance, and V3 open-loop runner."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import random
from time import sleep

from triage.benchmark import Question
from triage.live import (
    SchedulerStep,
    compare_live_and_simulated,
    judge_capacity_cell,
    predict_capacity,
    read_scheduler_steps,
    run_open_loop_policy,
    run_v1_occupancy_variance,
    run_v2_plateau_check,
    steady_window,
)
from triage.physics import StepLaw, TierPhysics
from triage.policy import ClusterSnapshot, Decision
from triage.serving import MetricsSample
from triage.simulation import SimulatedRequest, simulate_cluster


def test_v1_capacity_prediction_scheduler_steps_and_t5_occupancy_variance() -> None:
    visits = [(128, 400), (128, 600), (256, 800), (64, 500)]
    pred = predict_capacity(visits, gamma=0.25, slots=8, pool_mib=400.0)
    assert pred["binding"] == "memory"
    assert pred["n_star"] < 8.0
    assert judge_capacity_cell(pred, {"ratio_to_prediction": 0.96, "binding": "memory"}) == "supported"
    assert judge_capacity_cell(pred, {"ratio_to_prediction": 0.65, "binding": "memory"}) == "refuted"

    lines = [
        '{"total_blocks": 100}\n',
        '{"t": 1.0, "running": 8, "waiting": 2, "used": 80, "preemptions": 0, "denials": 1, "seq": [[40, 1, [3]]]}\n',
    ]
    steps = read_scheduler_steps(lines)
    assert len(steps) == 1 and isinstance(steps[0], SchedulerStep)
    w_lo, w_hi = steady_window(steps, [1.5 + 0.2 * i for i in range(20)], 5.0, slots=8, needed=5)
    assert 1.0 < w_lo < w_hi == 5.0

    # T5 infinite-server Poisson KV occupancy mean (lambda F) & variance (lambda F_2) verification:
    # Use high-slot, high-memory infinite-server tier with heavy-tailed bimodal lengths Z in {40, 640}
    # so E[Z^3] >> E[Z]^3 and mean-length-only severely underpredicts Var(K(t)).
    rate_r = 200.0
    tier = TierPhysics("specialist", 0.25, 50_000.0, 0.0, math.inf, 0.0, 16, 128, StepLaw(1.0 / rate_r, 0.0))
    rng = random.Random(123)
    lam = 3.0
    t = 0.0
    prompts, outputs = [], []
    # Exact event-driven infinite-server KV trajectory over 800 seconds.
    deltas: list[tuple[float, int, float]] = []
    # Discretize page growth on 16-token boundaries for exactness.
    while t < 800.0:
        t += rng.expovariate(lam)
        p = 64
        z = 40 if rng.random() < 0.75 else 640
        prompts.append(p)
        outputs.append(z)
        m_prev = tier.reserved_mib(p, 0)
        deltas.append((t, 1, m_prev))
        # Page growth jumps during decode at rate_r.
        rem = (-p) % 16
        tok = rem
        while tok < z:
            t_grow = t + tok / rate_r
            m_next = tier.reserved_mib(p, tok + 1)
            deltas.append((t_grow, 0, m_next - m_prev))
            m_prev = m_next
            tok += 16
        t_end = t + z / rate_r
        deltas.append((t_end, -1, -m_prev))

    deltas.sort(key=lambda item: item[0])
    timeline: list[tuple[float, int, float]] = [(0.0, 0, 0.0)]
    cur_n = 0
    cur_kv = 0.0
    for ts, dn, dkv in deltas:
        if ts > 800.0:
            break
        cur_n += dn
        cur_kv = max(0.0, cur_kv + dkv)
        timeline.append((ts, cur_n, cur_kv))
    timeline.append((800.0, cur_n, cur_kv))

    v1 = run_v1_occupancy_variance(
        timeline,
        arrival_rate=lam,
        tier=tier,
        prompts=prompts,
        outputs=outputs,
        observed_decode_rate=rate_r,
        warmup_seconds=40.0,
        end_seconds=760.0,
    )
    assert v1["verdict"] == "supported"
    assert v1["closer_than_mean_only"] is True
    assert v1["predicted_t5"]["var_kv_mib2"] > 2.5 * v1["predicted_mean_length_only"]["var_kv_mib2"]


def test_v2_plateau_invariance_and_zero_credit_shift() -> None:
    # Build paired SimulatedRequest lists at two plateau loads (1.5 and 2.5) across three candidate caps.
    # Notice specialist throughput is pinned at 1.0 req/s on both loads while surplus traffic takes gate credit 0.4!
    runs: dict[float, dict[str, list[SimulatedRequest]]] = {}
    for load in (1.5, 2.5):
        n_total = int(load * 100)
        plans: dict[str, list[SimulatedRequest]] = {"cap_low": [], "cap_star": [], "cap_high": []}
        for i in range(n_total):
            arr = i / load
            # Specialist serves 1.0 req/s at cap_star (100 out of n_total), 1.3 req/s at cap_low, 0.6 req/s at cap_high.
            for name, cap_rate, qual, dur in (
                ("cap_low", min(load, 1.35), 0.70, 0.7),
                ("cap_star", 1.00, 0.88, 1.0),
                ("cap_high", 0.60, 0.93, 1.6),
            ):
                served = (i % n_total) < round(cap_rate * 100)
                dec = Decision.direct_specialist(1024) if served else Decision.decline()
                plans[name].append(
                    SimulatedRequest(
                        index=i,
                        id=f"q{i}",
                        cls="math",
                        arrival=arr,
                        completed=arr + (dur if served else 0.0),
                        delay=dur if served else 0.0,
                        ttft=0.02 if served else 0.0,
                        decision=dec,
                        referred=False,
                        declined=not served,
                        quality=qual if served else 0.40,
                        net_value=(qual - 0.40) if served else 0.0,
                    )
                )
        runs[load] = plans

    v2 = run_v2_plateau_check(
        runs,
        registered_plan="cap_star",
        plateau_loads=(1.5, 2.5),
        rescorings=[
            {"delay_cost": 0.0, "gate_credit": 0.40},
            {"delay_cost": 0.02, "gate_credit": 0.40},
            {"delay_cost": 0.0, "gate_credit": 0.0},
        ],
        zero_credit_shallower_plan="cap_low",
    )
    assert v2["verdict"] == "supported"
    assert v2["relative_rate_shift"] < 0.02


def test_v3_open_loop_runner_and_live_vs_simulation_comparison(tmp_path: Path) -> None:
    gate = TierPhysics("gate", 0.10, 1000.0, 0.005, math.inf, 0.0, 16, 8, StepLaw(0.001, 0.0))
    spec = TierPhysics("specialist", 0.20, 1000.0, 0.005, math.inf, 0.0, 16, 8, StepLaw(0.001, 0.0))

    class _FakeLiveClient:
        def __init__(self, tier: str) -> None:
            self.tier = tier
            self.active = 0
            self.gen_tokens = 0.0

        def generate(self, question: str, domain: str, cap: int = 0) -> dict:
            del domain
            self.active += 1
            try:
                sleep(0.015)
                easy = "easy" in question
                toks = 12 + cap // 64
                self.gen_tokens += toks
                if self.tier == "gate":
                    return {
                        "prompt_tokens": 32,
                        "completion_tokens": toks,
                        "reasoning_tokens": 0,
                        "answer_tokens": toks,
                        "parse_status": "valid",
                        "seconds": 0.015,
                        "low_decile_confidence": 0.92 if easy else 0.20,
                        "answer": "5" if easy else "0",
                    }
                return {
                    "prompt_tokens": 32,
                    "completion_tokens": toks,
                    "reasoning_tokens": cap // 64,
                    "answer_tokens": 12,
                    "parse_status": "valid",
                    "seconds": 0.015,
                    "answer": "5",
                }
            finally:
                self.active -= 1

    g_client = _FakeLiveClient("gate")
    s_client = _FakeLiveClient("specialist")

    def fake_scrape(port: int) -> MetricsSample:
        c = g_client if port == 9001 else s_client
        return MetricsSample(
            running=c.active,
            waiting=0,
            kv_fraction=0.05 * c.active,
            preemptions=0,
            generation_tokens_total=c.gen_tokens,
        )

    class _MixedPolicy:
        name = "mixed-test"
        seen_telemetry = 0

        def observe_telemetry(self, snapshot: ClusterSnapshot) -> None:
            if snapshot.decoded_tokens_total is not None:
                self.seen_telemetry += 1

        def decide(self, question: Question, snapshot: ClusterSnapshot) -> Decision:
            del snapshot
            if question.id == "q2":
                return Decision.decline()
            return Decision.cascade(0, 512, 0.5)

    questions = [
        Question("q0", "math", "easy math", (32, 32)),
        Question("q1", "math", "hard math", (32, 32)),
        Question("q2", "math", "decline math", (32, 32)),
    ]
    live_events = [(0.01 * i, q) for i, q in enumerate(questions)]
    pol = _MixedPolicy()
    measured = asyncio.run(
        run_open_loop_policy(
            live_events,
            pol,
            (g_client, s_client),
            (9001, 9002),
            timeout=5.0,
            interval=0.01,
            scrape_fn=fake_scrape,
            healthy_fn=lambda _p: True,
        )
    )
    assert measured["termination"] == "finished"
    assert measured["safe_to_continue"] is True
    assert pol.seen_telemetry >= 1
    assert measured["requests"][0]["referred"] is False
    assert measured["requests"][1]["referred"] is True
    assert measured["requests"][2]["declined"] is True

    # Build matching paired simulation rows and run compare_live_and_simulated.
    sim_rows = []
    labels = {}
    for q in questions:
        easy = "easy" in q.question
        labels[q.id] = {"answer": "5"}
        sim_rows.append(
            {
                "id": q.id,
                "domain": "math",
                "question": q.question,
                "gate": {"0": {"prompt_tokens": 32, "completion_tokens": 12, "parse_status": "valid", "low_decile_confidence": 0.92 if easy else 0.20, "correct": easy}},
                "specialist": {"512": {"prompt_tokens": 32, "completion_tokens": 20, "parse_status": "valid", "correct": True}},
            }
        )
    sim_events = [(0.01 * i, r) for i, r in enumerate(sim_rows)]
    sim_reqs, sim_tel = simulate_cluster(sim_events, (gate, spec), _MixedPolicy(), fallback_value=0.1)
    comp = compare_live_and_simulated(
        measured,
        sim_reqs,
        sim_tel,
        labels,
        tmp_path,
        fallback_value=0.1,
        blocks=2,
    )
    assert comp["fidelity"]["matched_n"] == 3
    assert comp["fidelity"]["decision_disagreements"] == 0
    assert comp["fidelity"]["referral_disagreements"] == 0
    assert comp["fidelity"]["decline_disagreements"] == 0
    for metric in ("mean_ttft_seconds", "p95_ttft_seconds", "mean_tpot_seconds", "p95_tpot_seconds"):
        assert comp["observed"][metric] is None
        assert comp["simulated"][metric] > 0
    assert comp["observed"]["mean_delay_seconds"] > 0


def test_cli_entrypoints_end_to_end_on_synthetic_artifacts(tmp_path: Path) -> None:
    """Exercise compute-phase-map.py, verify-capacity.py, and run-routing.py end-to-end via main(argv)."""
    import importlib.util
    import json
    import os

    from triage.benchmark import Source, build_panel, write_panel
    from triage.judge import write_cell

    root = Path(__file__).resolve().parents[1]

    def load_script(script_name: str):
        path = root / "scripts" / script_name
        spec = importlib.util.spec_from_file_location(script_name.replace("-", "_").removesuffix(".py"), path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # 1. Materialize a valid 0700 synthetic panel (dev + heldout) with all 3 domains.
    panel_dir = tmp_path / "panel"
    os.mkdir(panel_dir, 0o700)
    math_src = Source("math", "repo/math", "rev", "algebra/test.parquet", 0, "0" * 64)
    mc_src = Source("mc", "repo/mc", "rev", "data/test.parquet", 0, "0" * 64)
    code_src = Source("code", "repo/code", "rev", "test.jsonl", 0, "0" * 64)
    src_rows = []
    for i in range(8):
        src_rows.append(
            (math_src, i, {"problem": f"Compute {i} + 2.", "level": "Level 4", "solution": rf"\boxed{{{i + 2}}}"})
        )
        src_rows.append(
            (
                mc_src,
                i,
                {
                    "question_id": f"mc-{i}",
                    "category": "physics",
                    "src": "stem-phys",
                    "question": f"Choose option {i}?",
                    "options": ["One", "Two", "Three", "Four"],
                    "answer_index": i % 4,
                    "answer": "ABCD"[i % 4],
                },
            )
        )
        pub = [{"input": "0\n", "output": "0\n", "testtype": "stdin"}]
        priv = [{"input": f"{k}\n", "output": f"{k + i}\n", "testtype": "stdin"} for k in range(1, 10)]
        src_rows.append(
            (
                code_src,
                i,
                {
                    "platform": "atcoder",
                    "contest_date": "2025-02-01T00:00:00",
                    "question_id": f"abc_{i}",
                    "question_content": f"Read integer from standard input and add {i}.\nSample Input:\n1",
                    "metadata": "{}",
                    "starter_code": "",
                    "difficulty": "easy",
                    "public_test_cases": json.dumps(pub),
                    "private_test_cases": json.dumps(priv),
                },
            )
        )
    panel = build_panel(src_rows, counts={"math": 3, "mc": 3, "code": 3})
    write_panel(panel_dir, panel)

    # 2. Write graded cells and physics.json.
    panel_run = tmp_path / "run"
    for tier in ("gate", "specialist"):
        for cap in (0, 512, 4096):
            for dom in ("math", "mc", "code"):
                qs = [q for q in panel.questions["dev"] if q["domain"] == dom]
                cell_rows = []
                for idx, q in enumerate(qs):
                    easy = dom == "mc" or idx == 0
                    corr = easy if (tier == "gate" or cap == 0) else (True if cap == 4096 else idx <= 1)
                    cell_rows.append(
                        {
                            "id": q["id"],
                            "domain": dom,
                            "tier": tier,
                            "cap": cap,
                            "prompt_tokens": 80 + 40 * idx,
                            "completion_tokens": (24 + cap // 8) if tier == "gate" else (48 + cap // 4),
                            "parse_status": "valid",
                            "low_decile_confidence": 0.90 if easy else 0.25,
                            "correct": corr,
                        }
                    )
                write_cell(panel_run / "graded" / f"{tier}-cap{cap}-{dom}.jsonl.gz", cell_rows)

    physics_path = tmp_path / "physics.json"
    physics_path.write_text(
        json.dumps(
            {
                "compatible": True,
                "tiers": {
                    "gate": {
                        "gamma_mib_per_token": 0.11,
                        "capacity_mib": 1600.0,
                        "setup_seconds": 0.01,
                        "fixed_mib_per_sequence": 0.0,
                        "block_tokens": 16,
                        "max_num_seqs": 8,
                        "measured_rates": {"1": 140.0, "4": 125.0, "8": 110.0},
                    },
                    "specialist": {
                        "gamma_mib_per_token": 0.14,
                        "capacity_mib": 1200.0,
                        "setup_seconds": 0.02,
                        "fixed_mib_per_sequence": 0.0,
                        "block_tokens": 16,
                        "max_num_seqs": 8,
                        "measured_rates": {"1": 60.0, "4": 52.0, "8": 44.0},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    pm_out = tmp_path / "pm.json"
    pm_md = tmp_path / "pm.md"
    load_script("compute-phase-map.py").main(
        [
            "--panel-run",
            str(panel_run),
            "--panel-dir",
            str(panel_dir),
            "--physics",
            str(physics_path),
            "--partitions",
            "blind",
            "geometry",
            "--setting",
            "8",
            "0.5",
            "--loads",
            "0.1",
            "0.4",
            "--out",
            str(pm_out),
            "--markdown-out",
            str(pm_md),
        ]
    )
    pm_data = json.loads(pm_out.read_text(encoding="utf-8"))
    assert len(pm_data["runs"]) == 2 and pm_md.is_file()

    v1_out = tmp_path / "v1.json"
    load_script("verify-capacity.py").main(
        [
            "--backend",
            "sim",
            "--mode",
            "both",
            "--panel-run",
            str(panel_run),
            "--physics",
            str(physics_path),
            "--caps",
            "0",
            "4096",
            "--loads",
            "0.1",
            "--requests",
            "80",
            "--out",
            str(v1_out),
        ]
    )
    v1_data = json.loads(v1_out.read_text(encoding="utf-8"))
    assert v1_data["closed_loop"] and v1_data["open_loop_t5"]

    v3_out = tmp_path / "v3.json"
    v3_md = tmp_path / "v3.md"
    load_script("run-routing.py").main(
        [
            "--mode",
            "sim",
            "--panel-run",
            str(panel_run),
            "--panel-dir",
            str(panel_dir),
            "--physics",
            str(physics_path),
            "--partition",
            "geometry",
            "--specialist-slots",
            "16",
            "--pool-fraction",
            "0.5",
            "--loads",
            "0.3",
            "--include-burst",
            "--requests",
            "40",
            "--policies",
            "primal-dual",
            "two-price",
            "slot-only",
            "--out",
            str(v3_out),
            "--markdown-out",
            str(v3_md),
        ]
    )
    v3_data = json.loads(v3_out.read_text(encoding="utf-8"))
    assert len(v3_data["cells"]) == 2 and v3_md.is_file()

    # Out-of-sample split support (--train-panel-run / --train-split)
    import hashlib

    heldout_dir = panel_dir / "heldout"
    heldout_dir.mkdir(exist_ok=True)
    q_bytes = (panel_dir / "dev" / "questions.jsonl").read_bytes()
    l_bytes = (panel_dir / "dev" / "labels.json").read_bytes()
    (heldout_dir / "questions.jsonl").write_bytes(q_bytes)
    (heldout_dir / "labels.json").write_bytes(l_bytes)
    manifest_p = panel_dir / "manifest.json"
    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
    mdata["files"]["heldout/questions.jsonl"] = {"bytes": len(q_bytes), "sha256": hashlib.sha256(q_bytes).hexdigest()}
    mdata["files"]["heldout/labels.json"] = {"bytes": len(l_bytes), "sha256": hashlib.sha256(l_bytes).hexdigest()}
    mdata["splits"]["heldout"] = mdata["splits"]["dev"]
    manifest_p.write_text(json.dumps(mdata), encoding="utf-8")
    v3_oos_out = tmp_path / "v3_oos.json"
    load_script("run-routing.py").main(
        [
            "--mode",
            "sim",
            "--train-panel-run",
            str(panel_run),
            "--train-split",
            "dev",
            "--panel-run",
            str(panel_run),
            "--split",
            "heldout",
            "--panel-dir",
            str(panel_dir),
            "--physics",
            str(physics_path),
            "--partitions",
            "blind",
            "geometry",
            "--replicas",
            "1,2",
            "--loads",
            "0.2",
            "--requests",
            "12",
            "--min-requests",
            "20",
            "--speed-scales",
            "1.0",
            "0.6",
            "--policies",
            "primal-dual",
            "two-price",
            "--out",
            str(v3_oos_out),
        ]
    )
    v3_oos = json.loads(v3_oos_out.read_text(encoding="utf-8"))
    assert v3_oos["train_split"] == "dev" and v3_oos["split"] == "heldout"
    assert v3_oos["partitions"] == ["blind", "geometry"] and len(v3_oos["cells"]) == 4
    assert [c["requests"] for c in v3_oos["cells"][:2]] == [20, 24]
    assert v3_oos["cells"][0]["policies"]["two-price"]["gap_to_fluid_ub"] is not None


def test_verify_capacity_live_accepts_question_dataclasses_and_zenith_job_omits_mount_flags(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    # Zenith /jobs API v4.26.1 rejects mount_personal/mount_public fields in job request.json
    zj_text = (root / "scripts" / "zenith-job.sh").read_text(encoding="utf-8")
    assert "mount_personal:" not in zj_text and "mount_public:" not in zj_text

    spec = importlib.util.spec_from_file_location("verify_capacity_script", root / "scripts" / "verify-capacity.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    @contextmanager
    def fake_managed_servers(specs, **kwargs):
        yield (object(),), (lambda: None)

    async def fake_run_open_loop_policy(events, pol, clients, ports, **kwargs):
        return {
            "metrics": [
                {"t": 0.0, "state": ((0, 0, 0.0), (0, 0, 0.0))},
                {"t": 10.0, "state": ((0, 0, 0.0), (1, 0, 0.1))},
                {"t": 20.0, "state": ((0, 0, 0.0), (0, 0, 0.0))},
            ],
            "requests": [
                {
                    "arrival": float(at),
                    "status": "completed",
                    "hops": [{"prompt_tokens": 32, "completion_tokens": 16, "seconds": 0.4}],
                }
                for at, _ in events
            ],
        }

    monkeypatch.setattr(mod.serving, "managed_servers", fake_managed_servers)
    monkeypatch.setattr(mod.live, "run_open_loop_policy", fake_run_open_loop_policy)
    monkeypatch.setattr(
        mod.live,
        "run_v1_occupancy_variance",
        lambda *a, **kw: {
            "window_seconds": 20.0,
            "predicted_t5": {"mean_kv_mib": 10.0, "var_kv_mib2": 100.0},
            "predicted_mean_length_only": {"var_kv_mib2": 50.0},
            "empirical": {"mean_kv_mib": 10.0, "var_kv_mib2": 100.0},
            "relative_error": {"mean_kv": 0.0, "var_kv": 0.0},
            "closer_than_mean_only": True,
            "verdict": "supported",
        },
    )

    q_dataclasses = [Question(id="math:1", domain="math", question="What is 2+2?")]
    spec_phys = TierPhysics("specialist", 0.140625, 2601.0, 0.02, 5000.0, 0.0, 16, 16, StepLaw(0.02, 0.0002))
    out = mod._run_live_open_loop_t5(
        questions=q_dataclasses,
        target_phys=spec_phys,
        tier_name="specialist",
        weights=tmp_path,
        port=8002,
        caps=[0],
        loads=[0.5],
        count=3,
        seed=1,
        timeout=60.0,
        out_dir=tmp_path,
    )
    assert len(out) == 1 and out[0]["verdict"] == "supported"

