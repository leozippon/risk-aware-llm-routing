"""Stage 2 inference on vLLM 0.22.0: native reasoning caps and one forced final answer.

A visit at cap l > 0 starts inside an open reasoning block, and vLLM's native
thinking_token_budget closes it after at most l tokens. A visit at cap 0 uses the
official non-thinking template. Either way, AnswerControl then forces the answer
opening (answer.cue), lets the model write the answer, and forces EOS right after
the first close (answer.CLOSE) or at the end of the answer window. EOS is blocked
before that, so every visit ends with exactly one attempt at the tagged answer.
"""

from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from ..inference import Generator as Transport
from ..inference import ProtocolError, REASONING_CONFIG
from ..stage1 import inference as stage1
from . import answer

CAPS = (0, 512, 1024, 2048, 4096, 8192)
TIERS = ("gate", "specialist")
MAX_NUM_SEQS = 64
GPU_MEMORY_UTILIZATION = 0.9
PROMPT_MAX_TOKENS = 2048
MAX_MODEL_LEN = PROMPT_MAX_TOKENS + CAPS[-1] + 1 + max(answer.ANSWER_TOKENS.values())
PROCESSOR = "triage.stage2.inference:AnswerLogitsProcessor"
CLOSE_WINDOW = 16  # Last tokens decoded to find a close; no close string is longer, even one character per token.
GATE_THRESHOLD = stage1.GATE_THRESHOLD
PROBE_QUESTIONS = {
    "math": ("What is 2 plus 3?", "5"),
    "code": ("Read two integers from one line of standard input and print their sum.", None),
}


def served_name(tier: str) -> str:
    if tier not in TIERS:
        raise ValueError("tier must be gate or specialist")
    return f"stage2-{tier}"


def engine_args() -> list[str]:
    """Stage 1 serving flags with a larger batch and pool: this job measures quality and length, not delay."""
    return [
        "--dtype", "bfloat16", "--kv-cache-dtype", "auto", "--tensor-parallel-size", "1",
        "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", str(MAX_NUM_SEQS),
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--no-enable-prefix-caching", "--no-enable-log-requests", "--no-async-scheduling",
        "--enforce-eager", "--generation-config", "vllm",
        "--enable-prompt-tokens-details", "--logprobs-mode", "raw_logprobs", "--logits-processors", PROCESSOR,
        "--reasoning-parser", "qwen3", "--reasoning-config", json.dumps(REASONING_CONFIG),
    ]


def protocol_manifest() -> dict:
    return {
        "schema": 1, "vllm": stage1.VLLM_VERSION, "endpoint": "/v1/completions", "tiers": list(TIERS), "caps": list(CAPS),
        "instructions": answer.INSTRUCTIONS, "open": answer.OPEN, "close": answer.CLOSE,
        "answer_tokens_after_reasoning_end": answer.ANSWER_TOKENS, "decoding": stage1.DECODING,
        "engine_args": engine_args(), "prompt_max_tokens": PROMPT_MAX_TOKENS,
        "prompt": "official chat template; cap 0 uses the closed non-thinking block, a positive cap ends at the open reasoning token",
        "cap_enforcement": "native thinking_token_budget closes reasoning; the processor forces the answer opening, "
                           "blocks EOS until the first close, then forces EOS, or forces EOS at the end of the window",
        "gate_signal": {"unresolved": "answer not parsed OR low-decile probability mean < threshold",
                        "probability": "mean of the lowest ceil(n/10) exp(raw chosen-token logprobs) over the answer "
                                       "tokens the model wrote (not the forced opening or EOS)",
                        "threshold": GATE_THRESHOLD},
        "probes": {"forced": "allowed_token_ids limited to one filler token at caps 0 and 2", "natural": PROBE_QUESTIONS},
    }


class Prompt(stage1.QwenPrompt):
    instructions = answer.INSTRUCTIONS

    def cue_ids(self, domain: str, cap: int) -> list[int]:
        text = answer.cue(domain, cap)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or self.decode(ids) != text or not {*self.blocked, *self.stops, self.end}.isdisjoint(ids):
            raise ProtocolError("the answer opening does not round-trip as ordinary tokens")
        return ids


def _join(ids) -> str:
    return ",".join(map(str, ids))


def request(prompt: Prompt, question: str, domain: str, tier: str, cap: int, *, probe_final: int | None = None) -> dict:
    if (tier not in TIERS or domain not in answer.DOMAINS or type(cap) is not int
            or (cap not in CAPS and probe_final is None)):
        raise ValueError("unknown tier, domain or cap")
    final = answer.ANSWER_TOKENS[domain] if probe_final is None else probe_final
    ids = prompt.render(question, domain, bool(cap))
    if len(ids) > PROMPT_MAX_TOKENS:
        raise ValueError(f"templated prompt has {len(ids)} tokens; Stage 2 maximum is {PROMPT_MAX_TOKENS}")
    max_tokens = cap + bool(cap) + final
    if len(ids) + max_tokens > MAX_MODEL_LEN:
        raise ValueError("prompt plus reasoning cap and answer window exceed the served context")
    cue = prompt.cue_ids(domain, cap)
    body = {
        **stage1.DECODING, "model": served_name(tier), "prompt": ids, "max_tokens": max_tokens,
        "stop_token_ids": list(prompt.stops),
        "vllm_xargs": {
            "stage2_cap": cap, "stage2_final": final, "stage2_end": prompt.end, "stage2_eos": prompt.eos,
            "stage2_stops": _join(prompt.stops), "stage2_blocked": _join(prompt.blocked), "stage2_cue": _join(cue),
            "stage2_close": answer.CLOSE[domain], "stage2_open_tail": answer.OPEN[domain][-1],
        },
    }
    if cap:
        body["thinking_token_budget"] = cap
    if tier == "gate":
        body.update(logprobs=0, return_tokens_as_token_ids=True)
    return body


def decode(response: dict, body: dict, prompt: Prompt, domain: str, seconds: float) -> dict:
    """Validate one cold completion and split it into reasoning, forced opening and answer."""
    try:
        usage = response["usage"]
        choice, = response["choices"]
        ids, finish = choice["token_ids"], choice["finish_reason"]
        tokens, prompt_tokens = usage["completion_tokens"], usage["prompt_tokens"]
        xargs = body["vllm_xargs"]
        cap, final = xargs["stage2_cap"], xargs["stage2_final"]
        cue = [int(token) for token in xargs["stage2_cue"].split(",")]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if (response["model"] != body["model"] or type(cached) is not int or cached != 0
                or type(tokens) is not int or not 0 < tokens <= body["max_tokens"]
                or type(prompt_tokens) is not int or prompt_tokens != len(body["prompt"])
                or choice["prompt_token_ids"] != body["prompt"]
                or not isinstance(ids, list) or len(ids) != tokens or any(type(t) is not int or t < 0 for t in ids)
                or finish != "stop" or ids[-1] != prompt.eos or ids.count(prompt.end) != bool(cap)
                or not {*prompt.stops, *prompt.blocked}.isdisjoint(ids[:-1])):
            raise ValueError
        reasoning = ids.index(prompt.end) if cap else 0
        start = reasoning + bool(cap)
        tail = ids[start:]
        if reasoning > cap or tail[:len(cue)] != cue or not len(cue) < len(tail) <= final:
            raise ValueError
        content = prompt.decode(tail[len(cue):-1])
        status, parsed = answer.parse(domain, content)
        result = {
            "prompt_tokens": prompt_tokens, "completion_tokens": tokens, "reasoning_tokens": reasoning,
            "answer_tokens": len(tail), "cue_tokens": len(cue),
            "reasoning_truncated": bool(cap) and reasoning == cap, "answer_window_full": len(tail) == final,
            "parse_status": status, "answer": parsed, "content": content, "seconds": seconds, "output_token_ids": ids,
        }
        if "logprobs" in body:
            logprobs = choice["logprobs"]
            if logprobs["tokens"] != [f"token_id:{token}" for token in ids] or len(logprobs["token_logprobs"]) != tokens:
                raise ValueError
            written = logprobs["token_logprobs"][start + len(cue):-1]
            if any(type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in written):
                raise ValueError
            lowest = sorted(written)[:math.ceil(len(written) / 10)]
            confidence = math.fsum(math.exp(x) for x in lowest) / len(lowest) if lowest else None
            result.update(low_decile_confidence=confidence,
                          unresolved=status != "valid" or confidence is None or confidence < GATE_THRESHOLD)
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as err:
        raise ProtocolError("invalid Stage 2 response: check cold cache, usage, reasoning end, answer opening and EOS") from err


class Client:
    """Loopback HTTP client for one served tier. It never sees labels or tests."""

    timeout = 3600.0  # Seconds without a response byte; a long visit can queue behind a full batch.

    def __init__(self, base_url: str, weights: Path, tier: str, prompt: Prompt):
        self.model, self.tier = served_name(tier), tier
        self._transport = Transport(base_url, self.model, tier)
        self._transport.timeout = self.timeout
        url = urlsplit(self._transport.base_url)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or url.path:
            raise ValueError("Stage 2 collection requires a loopback HTTP base URL")
        self.weights, self.prompt = weights.resolve(), prompt

    def check_server(self) -> str:
        version = self._transport._json("/version").get("version")
        if not isinstance(version, str) or version.partition("+")[0] != stage1.VLLM_VERSION:
            raise ProtocolError(f"Stage 2 requires vLLM {stage1.VLLM_VERSION}")
        models = self._transport._json("/v1/models").get("data")
        if not isinstance(models, list) or not any(
            isinstance(model, dict) and model.get("id") == self.model and model.get("root") == str(self.weights)
            and model.get("max_model_len") == MAX_MODEL_LEN for model in models
        ):
            raise ProtocolError("the served alias, local snapshot or context differ from the plan")
        return version

    def complete(self, body: dict, domain: str) -> dict:
        start = perf_counter()
        response = self._transport._json("/v1/completions", body)
        return decode(response, body, self.prompt, domain, perf_counter() - start)

    def generate(self, question: str, domain: str, cap: int) -> dict:
        return self.complete(request(self.prompt, question, domain, self.tier, cap), domain)

    def probe(self) -> dict:
        """Check the native cap, the forced opening, the window and the close on synthetic questions only."""
        prompt, results = self.prompt, {}
        filler = prompt.single_token("1")
        for cap in (0, 2):
            cue = prompt.cue_ids("math", cap)
            final = len(cue) + 3
            body = request(prompt, PROBE_QUESTIONS["math"][0], "math", self.tier, cap, probe_final=final)
            # v0.22.0 applies this mask before the processors: only forced tokens can escape it.
            body["allowed_token_ids"] = [filler]
            body["max_tokens"] += 8  # The answer window, not the request length, must end the visit.
            outcome = self.complete(body, "math")
            expected = ([filler] * cap + [prompt.end] if cap else []) + cue + [filler] * 2 + [prompt.eos]
            if outcome["output_token_ids"] != expected:
                raise ProtocolError("forced probe did not verify the native cap, the answer opening and the window")
            results[f"forced_cap{cap}"] = expected
        for domain, (question, expected) in PROBE_QUESTIONS.items():
            outcome = self.generate(question, domain, 0)
            if outcome["parse_status"] != "valid" or (expected is not None and outcome["answer"] != expected):
                raise ProtocolError(f"natural {domain} probe did not close a parseable answer")
            results[f"natural_{domain}"] = {key: outcome[key] for key in ("answer_tokens", "parse_status", "answer")}
        return results


class AnswerControl:
    """Per-request logits control. vLLM passes the growing output token list at every step."""

    def __init__(self, cap, final, end, eos, stops, blocked, cue, close, open_tail, decode):
        self.final, self.end, self.eos, self.cue = final, end, eos, cue
        self.close, self.open_tail, self.decode = close, open_tail, decode
        self.reasoning_mask = [*blocked, *stops]
        self.answer_mask = [*blocked, *stops, end]
        self.start = None if cap else 0  # First answer position.
        self.seen = 0

    def __call__(self, output_ids: list[int], logits):
        if self.start is None:
            try:
                self.start = output_ids.index(self.end, self.seen) + 1
            except ValueError:
                self.seen = len(output_ids)
                logits[self.reasoning_mask] = -math.inf
                return logits  # Only the native budget, not this processor, closes reasoning.
        written = len(output_ids) - self.start
        if written < len(self.cue):
            forced = self.cue[written]
        elif written >= self.final - 1 or self._closed(output_ids, written - len(self.cue)):
            forced = self.eos
        else:
            logits[self.answer_mask] = -math.inf
            return logits
        logits.fill_(-math.inf)
        logits[forced] = 0
        return logits

    def _closed(self, output_ids: list[int], free: int) -> bool:
        if free <= 0:
            return False
        text = self.decode(output_ids[-min(free, CLOSE_WINDOW):])
        return self.close in (self.open_tail + text if free <= CLOSE_WINDOW else text)


def _processor_params(params) -> tuple | None:
    args = params.extra_args or {}
    if "stage2_cap" not in args:
        return None
    try:
        cap, final, end, eos = (args[f"stage2_{key}"] for key in ("cap", "final", "end", "eos"))
        stops, blocked, cue = (tuple(int(x) for x in args[f"stage2_{key}"].split(",")) for key in ("stops", "blocked", "cue"))
        close, open_tail = args["stage2_close"], args["stage2_open_tail"]
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError("invalid Stage 2 answer-control arguments") from exc
    if (any(type(x) is not int or x < 0 for x in (cap, final, end, eos)) or final < len(cue) + 2
            or eos not in stops or end in (*stops, *blocked) or set(stops) & set(blocked)
            or not set(cue).isdisjoint({*stops, *blocked, end}) or not isinstance(close, str) or not close
            or not isinstance(open_tail, str) or len(open_tail) != 1 or params.thinking_token_budget != (cap or None)):
        raise ValueError("invalid Stage 2 answer-control arguments")
    return cap, final, end, eos, stops, blocked, list(cue), close, open_tail


def __getattr__(name: str):
    # Clients and CPU-only tests never import vLLM or CUDA modules.
    if name != "AnswerLogitsProcessor":
        raise AttributeError(name)
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor  # type: ignore[import-not-found]

    class AnswerLogitsProcessor(AdapterLogitsProcessor):
        def __init__(self, vllm_config, device, is_pin_memory):
            super().__init__(vllm_config, device, is_pin_memory)
            tokenizer = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, local_files_only=True,
                                                      trust_remote_code=False)
            self.decode = partial(tokenizer.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        def is_argmax_invariant(self):
            return False

        @classmethod
        def validate_params(cls, sampling_params):
            _processor_params(sampling_params)

        def new_req_logits_processor(self, params):
            args = _processor_params(params)
            return AnswerControl(*args, self.decode) if args is not None else None

    AnswerLogitsProcessor.__qualname__ = name
    globals()[name] = AnswerLogitsProcessor
    return AnswerLogitsProcessor
