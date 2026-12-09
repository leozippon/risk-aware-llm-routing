import importlib.util
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sqlite3
from threading import Thread
from types import SimpleNamespace

import pytest

from triage.stage1 import inference as inf
from triage.stage1.panel import PROMPT_MAX_TOKENS
from triage.stage1.physics import FULL_OUTPUT


class Tokenizer:
    # Intentionally use neither dense Qwen3 IDs nor production Qwen3.5 IDs.
    special = {"<think>": 2001, "</think>": 2002, "<|im_end|>": 2003, "<|endoftext|>": 2004, "<|im_start|>": 2005}
    eos_token_id = 2003
    all_special_tokens = ["<|im_end|>", "<|endoftext|>", "<|im_start|>"]
    all_special_ids = [2003, 2004, 2005]

    def __init__(self, dense=False):
        self.dense = dense

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = []
        while text:
            for marker, token in self.special.items():
                if text.startswith(marker):
                    ids.append(token)
                    text = text[len(marker):]
                    break
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return ids

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        inverse = {token: marker for marker, token in self.special.items()}
        return "".join(inverse.get(token, chr(token)) for token in ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        assert len(messages) == 2 and [m["role"] for m in messages] == ["system", "user"]
        suffix = ("" if self.dense else "<think>\n") if enable_thinking else "<think>\n\n</think>\n\n"
        return "\n".join(m["content"] for m in messages) + "<|im_start|>assistant\n" + suffix


@pytest.fixture
def prompt():
    return inf.QwenPrompt(Tokenizer(), "qwen3_5")


def request(prompt, tier, depth, domain="math", **kwargs):
    return inf._request(prompt, "question only", domain, tier, depth, max_model_len=8192, **kwargs)


def response(prompt, request, ids, lp=-0.1):
    return {
        "model": request["model"],
        "usage": {"prompt_tokens": len(request["prompt"]), "completion_tokens": len(ids)},
        "choices": [{
            "text": prompt.decode(ids), "prompt_token_ids": request["prompt"], "token_ids": ids,
            "finish_reason": "stop", "logprobs": {"tokens": [f"token_id:{i}" for i in ids], "token_logprobs": [lp] * len(ids)},
        }],
    }


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_templates_depths_and_allowances(family):
    prompt = inf.QwenPrompt(Tokenizer(dense=family == "qwen3"), family)
    for domain, allowance in (("math", 512), ("code", 1024)):
        for tier, depth in [("gate", 0), *(("specialist", depth) for depth in inf.DEPTHS)]:
            body = request(prompt, tier, depth, domain)
            assert body["max_tokens"] == allowance + depth + int(bool(depth))
            assert body["vllm_xargs"]["stage1_final"] == allowance
            assert "logprobs" in body if tier == "gate" else "logprobs" not in body
            assert body["prompt"].count(prompt.begin) == 1
            if depth:
                assert body["thinking_token_budget"] == depth
                assert body["prompt"][-1] == prompt.begin and prompt.end not in body["prompt"]
            else:
                assert "thinking_token_budget" not in body
                assert prompt.end in body["prompt"]
    with pytest.raises(ValueError, match="control"):
        prompt.render("contains </think>", "math", True)
    with pytest.raises(ValueError, match="context"):
        inf._request(prompt, "too long", "code", "specialist", 4096, max_model_len=5100)


@pytest.mark.parametrize("tier,depth", [("gate", 0), ("specialist", 0), ("specialist", 4096)])
@pytest.mark.parametrize("limit", [320, PROMPT_MAX_TOKENS])
def test_template_inclusive_prompt_limit(prompt, tier, depth, limit):
    # For this tokenizer the template adds a fixed number of IDs around one ID per character.
    overhead = len(prompt.render("x", "code", bool(depth))) - 1
    question = "x" * (limit - overhead)
    context = limit + FULL_OUTPUT
    body = inf._request(prompt, question, "code", tier, depth, max_model_len=context)
    assert len(body["prompt"]) == limit
    assert body["prompt"] == prompt.render(question, "code", bool(depth))
    # Context alone would still admit the extra token, including at greatest depth.
    assert limit + 1 + body["max_tokens"] <= context
    with pytest.raises(ValueError, match=f"templated prompt has {limit + 1} tokens; Stage 1 maximum is {limit}"):
        inf._request(prompt, question + "x", "code", tier, depth, max_model_len=context)


def test_raw_boundary_and_observable_gate_evidence(prompt):
    valid = list(map(ord, r"\boxed{\frac{3}{4}}")) + [prompt.eos]
    request_gate = request(prompt, "gate", 0)
    outcome = inf._decode(response(prompt, request_gate, valid), request_gate, prompt, "math", 0.02)
    assert outcome["correct"] is None and outcome["status"] == "valid" and not outcome["unresolved"]
    assert outcome["low_decile_confidence"] == pytest.approx(math.exp(-0.1))
    low = inf._decode(response(prompt, request_gate, valid, -2), request_gate, prompt, "math", 0.02)
    assert low["unresolved"] and low["format_valid"]
    invalid = inf._decode(response(prompt, request_gate, [ord("?"), prompt.eos]), request_gate, prompt, "math", 0.02)
    assert invalid["unresolved"] and invalid["status"] == "format_failure"
    assert not inf._parseable(r"\boxed{1/0}", "math")
    assert inf._parseable("```python\nprint(input())\n```", "code")
    assert not inf._parseable("```python\nprint(input()", "code")

    body = request(prompt, "specialist", 512)
    data = response(prompt, body, [ord("x"), prompt.end, *valid])
    checked = inf._decode(data, body, prompt, "math", 0.01)
    assert checked["text"] == r"\boxed{\frac{3}{4}}"
    assert checked["raw_text"].startswith("x</think>")
    assert checked["reasoning_tokens"] == 1 and checked["final_tokens"] == len(valid)
    data["usage"]["prompt_tokens_details"] = {"cached_tokens": 1}
    with pytest.raises(inf.ProtocolError):
        inf._decode(data, body, prompt, "math", 0.01)
    for output in ([ord("x"), prompt.eos], [prompt.end, *([ord("x")] * 512), prompt.eos]):
        with pytest.raises(inf.ProtocolError):
            inf._decode(response(prompt, body, output), body, prompt, "math", 0.01)


def test_final_logits_do_not_force_reasoning_end_and_cap_independently(prompt):
    class Logits(dict):
        def fill_(self, value):
            for key in self:
                self[key] = value

    def control(output, depth=2):
        logits = Logits({token: 1.0 for token in (ord("x"), prompt.begin, prompt.end, *prompt.stops)})
        return inf._boundary_logits(depth, 4, prompt.end, prompt.eos, prompt.stops, prompt.blocked, output, logits)

    before = control([ord("x")] * 2)
    assert before[prompt.end] == before[ord("x")] == 1  # The custom processor is not the reasoning budget.
    assert all(before[token] == -math.inf for token in (*prompt.stops, prompt.begin))
    after = control([ord("x"), prompt.end, ord("x")])
    assert after[prompt.end] == -math.inf and after[prompt.eos] == 1
    for ids, depth in (([prompt.end] + [ord("x")] * 3, 2), ([ord("x")] * 3, 0)):
        final = control(ids, depth)
        assert final[prompt.eos] == 0 and all(x == -math.inf for token, x in final.items() if token != prompt.eos)


def test_real_loopback_synthetic_probe(prompt, tmp_path):
    requests = []

    class HTTP(BaseHTTPRequestHandler):
        def send_json(self, data):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            if self.path == "/version":
                self.send_json({"version": "0.22.0"})
            elif self.path == "/v1/models":
                self.send_json({"data": [{"id": inf.served_name(t), "root": str(tmp_path), "max_model_len": 8192} for t in inf.TIERS]})
            else:
                self.send_error(404)

        def do_POST(self):
            assert self.path == "/v1/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            depth = body.get("thinking_token_budget", 0)
            final = body["vllm_xargs"]["stage1_final"]
            ids = ([ord("1")] * depth + [prompt.end] if depth else []) + [ord("1")] * (final - 1) + [prompt.eos]
            self.send_json(response(prompt, body, ids))

    with ThreadingHTTPServer(("127.0.0.1", 0), HTTP) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            for tier in inf.TIERS:
                client = inf.Generator(url, tmp_path, tier, prompt, max_model_len=8192)
                assert client.check_server() == inf.VLLM_VERSION
                evidence = client.probe()
                assert evidence["none"]["final_tokens"] == 4
                if tier == "specialist":
                    assert evidence["forced_end"]["reasoning_tokens"] == 2
                    assert evidence["forced_end"]["final_tokens"] == 6
        finally:
            server.shutdown()
            thread.join()
    assert [body.get("thinking_token_budget") for body in requests] == [None, None, 2]
    assert all(body["allowed_token_ids"] == [ord("1")] for body in requests)
    assert all("What is 2 plus 3?" in prompt.decode(body["prompt"]) for body in requests)
    assert not any({"tests", "expected", "labels"} & body.keys() for body in requests)


def collector():
    source = Path(__file__).resolve().parents[1] / "scripts" / "stage1-collect.py"
    spec = importlib.util.spec_from_file_location("stage1_collect", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phases_share_only_development_cache_and_freeze_before_test(tmp_path, monkeypatch):
    cli = collector()
    inputs, run = tmp_path / "panel", tmp_path / "run"
    for path in (inputs, run):
        path.mkdir(mode=0o700)
    for split, count in (("train", 1), ("calibration", 9), ("test", 1)):
        rows = [{"id": f"{split}-{domain}-{i}", "question": f"{split} {domain} question {i}",
                 "split": split, "domain": domain} for i in range(count) for domain in inf.FINAL_TOKENS]
        cli._atomic_lines(inputs / f"{split}.questions.jsonl", rows)
        (inputs / f"{split}.labels.json").touch()
    settings = {"protocol": inf.protocol_manifest(), "max_prompt_tokens": 1024}
    monkeypatch.setattr(cli, "_settings", lambda args: settings)
    read_bytes = Path.read_bytes
    opened = []

    def observe(path):
        assert not path.name.endswith(".labels.json")
        if path.name.endswith(".questions.jsonl"):
            opened.append(path.name)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", observe)
    args = SimpleNamespace(questions_dir=inputs, phase="test")
    with pytest.raises(ValueError, match="requires freeze"), cli._session(args, run):
        pytest.fail("test should not open")
    assert not opened

    args.phase = "pilot"
    with cli._session(args, run) as (rows, hashes, spec, db):
        assert len(rows) == 16 and not any(row["id"].endswith("-8") for row in rows)
        for tier in inf.TIERS:
            with db:
                db.executemany("INSERT INTO responses VALUES (?, ?, ?, ?)",
                               ((row["id"], tier, depth, '{"correct":null}') for row, depth in cli._pending(db, rows, tier)))
        cli._merge(args.phase, db, rows, hashes, spec, run)
    assert opened == ["calibration.questions.jsonl"]

    args.phase = "dev"
    with cli._session(args, run) as (rows, hashes, spec, db):
        for tier in inf.TIERS:
            pending = cli._pending(db, rows, tier)
            assert len(pending) == 4 * len(cli._conditions(tier))
            with db:
                db.executemany("INSERT INTO responses VALUES (?, ?, ?, ?)",
                               ((row["id"], tier, depth, '{"correct":null}') for row, depth in pending))
        cli._merge(args.phase, db, rows, hashes, spec, run)
    assert "test.questions.jsonl" not in opened
    assert json.loads((run / "dev.manifest.json").read_bytes())["settings"]["max_prompt_tokens"] == 1024
    header = tmp_path / "policy.json"
    header.write_text('{"fixed_policy":"synthetic test"}')
    cli._freeze(run, header)
    cli._freeze(run, header)
    opened.clear()
    args.phase = "test"
    with cli._session(args, run) as (rows, _, _, db):
        assert len(rows) == 2 and db.execute("SELECT count(*) FROM responses").fetchone() == (0,)
    assert opened == ["test.questions.jsonl"] and (run / "heldout.sqlite3").is_file()
    (run / "policy.header.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="mismatch"), cli._session(args, run):
        pytest.fail("test should not reopen after header changes")
    with sqlite3.connect(run / "development.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM responses").fetchone() == (100,)


def test_http_public_release_for_cuda_build():
    cli = collector()
    cli._check_http_version('0.22.0', '0.22.0+cu129')
    cli._check_http_version('0.22.0+cu129', '0.22.0+cu129')
    for reported in ('0.22.1', '0.22.0+cu130'):
        with pytest.raises(inf.ProtocolError, match='measured build'):
            cli._check_http_version(reported, '0.22.0+cu129')


def test_failed_batch_preserves_successful_conditions(tmp_path, monkeypatch, prompt):
    cli = collector()
    run, inputs = tmp_path / "run", tmp_path / "panel"
    for path in (run, inputs):
        path.mkdir(mode=0o700)
    for split in ("train", "calibration"):
        cli._atomic_lines(inputs / f"{split}.questions.jsonl", (
            {"id": f"{split}-{domain}", "domain": domain, "split": split, "question": f"{split} {domain}"}
            for domain in inf.FINAL_TOKENS
        ))
    settings = {"engines": {"gate": {"max_model_len": 8192, "vllm_version": inf.VLLM_VERSION}}}
    monkeypatch.setattr(cli, "_settings", lambda args: settings)
    monkeypatch.setattr(inf.QwenPrompt, "load", lambda weights: prompt)
    called = []

    class Fake:
        def __init__(self, *args, **kwargs):
            pass

        def check_server(self):
            return inf.VLLM_VERSION

        def probe(self):
            return {"synthetic": "fixed"}

        def generate(self, question, depth, *, domain):
            if question == "train math" and not called.count(question):
                called.append(question)
                raise inf.ProtocolError("intentional interrupted condition")
            called.append(question)
            return {"seconds": 0.01}

    monkeypatch.setattr(inf, "Generator", Fake)
    args = SimpleNamespace(phase="dev", questions_dir=inputs, tier="gate", workers=2,
                           base_url="http://127.0.0.1:9000", gate_weights=tmp_path)
    with cli._session(args, run) as (rows, _, config, db):
        with pytest.raises(inf.ProtocolError, match="interrupted"):
            cli._collect(args, db, rows, config)
        assert {key for (key,) in db.execute("SELECT id FROM responses")} == {"train-code"}
        cli._collect(args, db, rows, config)
        assert cli._pending(db, rows, "gate") == []
        assert called.count("train code") == 1 and called.count("train math") == 2
        zipped = [json.loads(result) for (result,) in db.execute("SELECT result FROM responses")]
        assert all(item["timing_mode"] == "batch" and item["submitted_batch_size"] <= 2 for item in zipped)


def test_preflight_rejects_stage_before_any_http(tmp_path, monkeypatch, prompt):
    cli = collector()
    limit = 320
    # Only the non-thinking template is too long. A preflight of merely depth 4096 would miss it.
    question = "x" * (limit - len(prompt.render("x", "code", False)) + 2)
    assert len(prompt.render(question, "code", True)) <= limit
    rows = [{"id": "first", "split": "calibration", "domain": "math", "question": "2+2?"},
            {"id": "last", "split": "calibration", "domain": "code", "question": question}]
    settings = {"engines": {"specialist": {"max_model_len": limit + FULL_OUTPUT}}}
    args = SimpleNamespace(tier="specialist", specialist_weights=tmp_path)
    monkeypatch.setattr(inf.QwenPrompt, "load", lambda weights: prompt)
    monkeypatch.setattr(inf, "Generator", lambda *a, **kw: pytest.fail("HTTP client should not be reached"))
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE responses (id, tier, depth, result)")
        with pytest.raises(ValueError, match=r"specialist calibration code row 2, depth 0: .*maximum is 320"):
            cli._collect(args, db, rows, settings)
        assert db.execute("SELECT count(*) FROM responses").fetchone() == (0,)


@pytest.mark.parametrize("limit", [859, PROMPT_MAX_TOKENS])
def test_physical_flags_match_or_fail(limit):
    model = {"path": "/fixture/snapshot", "family": "qwen3_5", "json_template_sha256": {"config.json": "abc"}}
    context, pool = limit + FULL_OUTPUT, 1000000
    args = inf.engine_args(model["family"], context, pool)
    measured = {"max_model_len": context, "kv_cache_memory_bytes": pool, "config_sha256": "abc",
                "max_num_seqs": 8, "weights": model["path"], "engine_args": args,
                "engine_env": {"VLLM_USE_V2_MODEL_RUNNER": "0"}}
    report = {"compatible": True, "vllm_version": "0.22.0", "max_model_len": context,
              "max_prompt_tokens": limit, "tiers": {"gate": measured}}
    validated = inf.physics_tier(report, model, "gate")
    assert validated["max_prompt_tokens"] == inf.prompt_limit(context) == limit
    assert validated["engine_args"] == args
    assert {"--language-model-only", "--mamba-cache-mode", "--gdn-prefill-backend"}.issubset(args)
    report["max_prompt_tokens"] -= 1
    with pytest.raises(ValueError, match="physical report"):
        inf.physics_tier(report, model, "gate")

    # A physically consistent report with a larger bound is still not admissible to Stage 1.
    too_large = PROMPT_MAX_TOKENS + 1
    context = too_large + FULL_OUTPUT
    measured.update(max_model_len=context, engine_args=inf.engine_args(model["family"], context, pool))
    report.update(max_prompt_tokens=too_large, max_model_len=context)
    assert inf.prompt_limit(context) == PROMPT_MAX_TOKENS
    with pytest.raises(ValueError, match="physical report"):
        inf.physics_tier(report, model, "gate")
