"""Unit and loopback HTTP tests for triage.serving."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest

from triage.serving import (
    END,
    END_OF_TEXT,
    EOM,
    START,
    VLLM_VERSION,
    AnswerControl,
    Client,
    Prompt,
    ProtocolError,
    decode_response,
    engine_args,
    parse_metrics,
    request_body,
)


class _ToyQwenTokenizer:
    """Deterministic word/symbol tokenizer emulating Qwen3 control tokens and chat templates."""

    def __init__(self) -> None:
        self._fixed = {
            "<|im_start|>": 1,
            EOM: 2,
            END_OF_TEXT: 3,
            START: 4,
            END: 5,
            "\n\n<answer": 10,
            "<answer": 11,
            ">5</answer>": 12,
            ">": 13,
            "5": 14,
            "</answer>": 15,
            "1": 16,
            "```python\n": 17,
            "\n\n```python\n": 18,
            "print(1)\n```": 19,
        }
        self._rev = {v: k for k, v in self._fixed.items()}
        self._next = 100
        self.eos_token_id = 2
        self.all_special_ids = [1, 2, 3]
        self.all_special_tokens = ["<|im_start|>", EOM, END_OF_TEXT]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._fixed:
            return [self._fixed[text]]
        # Greedy longest-match over control/cue tokens, else character-chunk tokens.
        out: list[int] = []
        i = 0
        keys = sorted(self._fixed, key=len, reverse=True)
        while i < len(text):
            matched = next((k for k in keys if text.startswith(k, i)), None)
            if matched is not None:
                out.append(self._fixed[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self._fixed:
                    tid = self._next
                    self._next += 1
                    self._fixed[ch] = tid
                    self._rev[tid] = ch
                out.append(self._fixed[ch])
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return "".join(self._rev[int(t)] for t in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, add_generation_prompt
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}{EOM}\n" for m in messages)
        if enable_thinking:
            return body + f"<|im_start|>assistant\n{START}\n"
        return body + f"<|im_start|>assistant\n{START}\n\n{END}\n\n"


def test_prompt_request_body_and_decode_response() -> None:
    tok = _ToyQwenTokenizer()
    prompt = Prompt(tok, family="qwen3")

    ids_fast = prompt.render("What is 2 + 3?", "math", thinking=False)
    ids_think = prompt.render("What is 2 + 3?", "math", thinking=True)
    assert prompt.end in ids_fast
    assert ids_think[-1] == prompt.begin and prompt.end not in ids_think

    body = request_body(prompt, "What is 2 + 3?", "math", "gate", cap=512)
    assert body["thinking_token_budget"] == 512
    assert body["logprobs"] == 0
    cue = prompt.cue_ids("math", 512)
    ans_tok = tok.encode(">5</answer>")[0]
    out_ids = [16, 16, prompt.end, *cue, ans_tok, prompt.eos]
    response = {
        "model": body["model"],
        "usage": {
            "prompt_tokens": len(body["prompt"]),
            "completion_tokens": len(out_ids),
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "choices": [
            {
                "prompt_token_ids": body["prompt"],
                "token_ids": out_ids,
                "finish_reason": "stop",
                "logprobs": {
                    "tokens": [f"token_id:{t}" for t in out_ids],
                    "token_logprobs": [-0.05] * len(out_ids),
                },
            }
        ],
    }
    decoded = decode_response(response, body, prompt, "math", seconds=0.42)
    assert decoded["reasoning_tokens"] == 2
    assert decoded["parse_status"] == "valid"
    assert decoded["answer"] == "5"
    assert decoded["unresolved"] is False
    assert math.isclose(decoded["low_decile_confidence"], math.exp(-0.05), rel_tol=1e-9)

    # Prefix-cache hits violate cold-visit service-time measurement and must raise ProtocolError.
    cached_resp = json.loads(json.dumps(response))
    cached_resp["usage"]["prompt_tokens_details"]["cached_tokens"] = 16
    with pytest.raises(ProtocolError):
        decode_response(cached_resp, body, prompt, "math", seconds=0.1)


def test_answer_control_forces_cue_and_eos_on_close() -> None:
    tok = _ToyQwenTokenizer()
    prompt = Prompt(tok)
    cue = prompt.cue_ids("math", 0)
    ctrl = AnswerControl(
        cap=0,
        final=16,
        end=prompt.end,
        eos=prompt.eos,
        stops=prompt.stops,
        blocked=prompt.blocked,
        cue=cue,
        close="</answer>",
        open_tail="r",
        decode_fn=prompt.decode,
    )
    logits = np.zeros(200, dtype=float)
    ctrl([], logits)
    assert logits[cue[0]] == 0.0 and math.isinf(logits[prompt.eos])

    closed_tok = tok.encode(">5</answer>")[0]
    logits2 = np.zeros(200, dtype=float)
    ctrl([*cue, closed_tok], logits2)
    assert logits2[prompt.eos] == 0.0 and math.isinf(logits2[closed_tok])


def test_parse_metrics_extracts_scheduler_and_generation_tokens() -> None:
    exposition = """
# HELP vllm:num_requests_running Number of running requests.
vllm:num_requests_running{model_name="triage-specialist"} 6.0
vllm:num_requests_waiting{model_name="triage-specialist"} 3.0
vllm:kv_cache_usage_perc{model_name="triage-specialist"} 0.875
vllm:num_preemptions_total{model_name="triage-specialist"} 4.0
vllm:generation_tokens_total{model_name="triage-specialist"} 12850.0
vllm:request_queue_time_seconds_sum{model_name="triage-specialist"} 12.5
vllm:request_queue_time_seconds_count{model_name="triage-specialist"} 25.0
"""
    sample = parse_metrics(exposition, max_num_seqs=8)
    assert sample.state == (6, 3, 0.875)
    assert sample.preemptions == 4
    assert sample.generation_tokens_total == 12850.0
    assert sample.queue_sum == 12.5 and sample.queue_count == 25

    with pytest.raises(ValueError):
        parse_metrics(exposition, max_num_seqs=4)


def test_client_loopback_validation_and_http_roundtrip(tmp_path: Path) -> None:
    tok = _ToyQwenTokenizer()
    prompt = Prompt(tok)

    with pytest.raises(ValueError, match="loopback"):
        Client("http://example.com:8000", tmp_path, "specialist", prompt)

    ans_tok = tok.encode(">5</answer>")[0]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/version":
                payload = {"version": f"{VLLM_VERSION}+cu124"}
            elif self.path == "/v1/models":
                payload = {
                    "data": [
                        {
                            "id": "triage-specialist",
                            "root": str(tmp_path.resolve()),
                            "max_model_len": 11265,
                        }
                    ]
                }
            else:
                self.send_error(404)
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            cue = [int(x) for x in body["vllm_xargs"]["triage_cue"].split(",")]
            out = [*cue, ans_tok, prompt.eos]
            resp = {
                "model": body["model"],
                "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(out)},
                "choices": [
                    {
                        "prompt_token_ids": body["prompt"],
                        "token_ids": out,
                        "finish_reason": "stop",
                    }
                ],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = Client(f"http://127.0.0.1:{port}", tmp_path, "specialist", prompt, max_model_len=11265)
        assert client.check_server().startswith(VLLM_VERSION)
        res = client.generate("What is 2 + 3?", "math", cap=0)
        assert res["answer"] == "5"
    finally:
        server.shutdown()
        server.server_close()

    args = engine_args(max_num_seqs=16, kv_cache_bytes=1024 * 1024)
    assert "--kv-cache-memory-bytes" in args and "--no-enable-prefix-caching" in args
