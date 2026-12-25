"""Loopback vLLM serving client, forced-answer logits processor, /metrics scraper, and server supervisor."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import hashlib
import http.client
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from time import monotonic, perf_counter, sleep
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import benchmark
from .physics import TIERS

VLLM_VERSION = "0.22.0"
CAPS = (0, 512, 1024, 2048, 4096, 8192)
GATE_THRESHOLD = 0.5
HOST = "127.0.0.1"
DEFAULT_PORTS = (8021, 8022)
MAX_NUM_SEQS_COLLECT = 64
GPU_MEMORY_UTILIZATION = 0.9
PROMPT_MAX_TOKENS = 2048
MAX_MODEL_LEN = PROMPT_MAX_TOKENS + CAPS[-1] + 1 + max(benchmark.ANSWER_TOKENS.values())

PROCESSOR = "triage.serving:AnswerLogitsProcessor"
REASONING_CONFIG = {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}
START, END = "<think>", "</think>"
END_OF_TEXT, EOM = "<|endoftext|>", "<|im_end|>"
CLOSE_WINDOW = 16

DECODING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "seed": 0,
    "n": 1,
    "stream": False,
    "add_special_tokens": False,
    "return_token_ids": True,
    "skip_special_tokens": False,
}

PROBE_QUESTIONS = {
    "math": ("What is 2 plus 3?", "5"),
    "code": ("Read two integers from one line of standard input and print their sum.", None),
}

REQUIRED_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
)
GENERATION_TOKENS_METRIC = "vllm:generation_tokens_total"
QUEUE_HISTOGRAM = "vllm:request_queue_time_seconds"
QUEUE_SUM, QUEUE_COUNT = QUEUE_HISTOGRAM + "_sum", QUEUE_HISTOGRAM + "_count"
_WATCHED_METRICS = frozenset((*REQUIRED_METRICS, GENERATION_TOKENS_METRIC, QUEUE_SUM, QUEUE_COUNT))


class ProtocolError(RuntimeError):
    """A vLLM HTTP response violated the decoding, cache, or token-accounting protocol."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def served_name(tier: str) -> str:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    return f"triage-{tier}"


def engine_args(
    *,
    max_model_len: int = MAX_MODEL_LEN,
    max_num_seqs: int = MAX_NUM_SEQS_COLLECT,
    kv_cache_bytes: int | None = None,
    gpu_memory_utilization: float = GPU_MEMORY_UTILIZATION,
    scheduler_cls: str | None = None,
) -> list[str]:
    args = [
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--no-enable-prefix-caching",
        "--no-enable-log-requests",
        "--no-async-scheduling",
        "--enforce-eager",
        "--generation-config",
        "vllm",
        "--enable-prompt-tokens-details",
        "--logprobs-mode",
        "raw_logprobs",
        "--logits-processors",
        PROCESSOR,
        "--reasoning-parser",
        "qwen3",
        "--reasoning-config",
        json.dumps(REASONING_CONFIG),
    ]
    if kv_cache_bytes is not None:
        if type(kv_cache_bytes) is not int or kv_cache_bytes <= 0:
            raise ValueError("kv_cache_bytes must be a positive integer")
        args += ["--kv-cache-memory-bytes", str(kv_cache_bytes)]
    else:
        args += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
    if scheduler_cls is not None:
        args += ["--scheduler-cls", scheduler_cls]
    return args


def protocol_manifest() -> dict:
    return {
        "schema": 2,
        "vllm": VLLM_VERSION,
        "endpoint": "/v1/completions",
        "tiers": list(TIERS),
        "caps": list(CAPS),
        "instructions": benchmark.INSTRUCTIONS,
        "open": benchmark.OPEN,
        "close": benchmark.CLOSE,
        "answer_tokens_after_reasoning_end": benchmark.ANSWER_TOKENS,
        "decoding": DECODING,
        "prompt_max_tokens": PROMPT_MAX_TOKENS,
        "max_model_len": MAX_MODEL_LEN,
        "processor": PROCESSOR,
        "gate_signal": {
            "unresolved": "answer not parsed OR low-decile probability mean < threshold",
            "threshold": GATE_THRESHOLD,
        },
    }


def _model_family(weights: Path) -> str:
    try:
        family = json.loads((weights / "config.json").read_bytes())["model_type"]
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"missing or invalid Qwen config.json in {weights}") from exc
    if not isinstance(family, str):
        raise ValueError("model config must declare a string model_type")
    return family


def model_manifest(weights: Path) -> dict:
    weights = weights.resolve(strict=True)
    family = _model_family(weights)
    if family not in ("qwen3", "qwen3_5", "qwen3_5_text"):
        raise ValueError(f"unsupported Qwen model family {family!r}")
    shards = {
        p.name: [p.stat().st_size, p.stat().st_mtime_ns]
        for p in sorted(weights.glob("*.safetensors"))
        if p.is_file()
    }
    if not shards:
        raise ValueError(f"model snapshot {weights} contains no safetensors weights")
    metadata = {}
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "chat_template.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors.index.json",
    ):
        path = weights / name
        if path.is_file():
            metadata[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(weights),
        "family": family,
        "json_template_sha256": metadata,
        "shards_size_mtime_ns": shards,
    }


class Prompt:
    """Official Qwen3 chat template renderer with forced-answer token boundary validation."""

    instructions = benchmark.INSTRUCTIONS

    def __init__(self, tokenizer: Any, family: str = "qwen3") -> None:
        self.tokenizer, self.family = tokenizer, family
        self.begin, self.end = self.single_token(START), self.single_token(END)
        self.eos = self.single_token(EOM)
        self.stops = tuple(sorted({self.eos, self.single_token(END_OF_TEXT)}))
        if tokenizer.eos_token_id != self.eos or len({self.begin, self.end, *self.stops}) != 4:
            raise ProtocolError("incompatible Qwen tokenizer special/control IDs")
        self.blocked = tuple(sorted((set(tokenizer.all_special_ids) | {self.begin}) - {*self.stops, self.end}))
        self.forbidden = tuple(set(tokenizer.all_special_tokens) | {START, END, EOM, END_OF_TEXT, "<|im_start|>"})
        for thinking in (False, True):
            self.render("What is 2 plus 3?", "math", thinking)

    @classmethod
    def load(cls, weights: Path) -> Prompt:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        family = _model_family(weights)
        tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True, trust_remote_code=False)
        return cls(tokenizer, family)

    def single_token(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or self.decode(ids) != text:
            raise ProtocolError(f"expected a single standalone token for {text!r}")
        return int(ids[0])

    def decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))

    def render(self, question: str, domain: str, thinking: bool) -> list[int]:
        if domain not in self.instructions:
            raise ValueError(f"unknown domain: {domain!r}")
        if not question.strip() or any(marker in question for marker in self.forbidden):
            raise ValueError("empty question or Qwen control marker in question")
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.instructions[domain]}, {"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        if thinking:
            if prompt.endswith(START + "\n"):
                prompt = prompt[:-1]
            elif self.family == "qwen3" and prompt.endswith("<|im_start|>assistant\n"):
                prompt += START
        ids = [int(t) for t in self.tokenizer.encode(prompt, add_special_tokens=False)]
        markers = [token for token in ids if token in (self.begin, self.end)]
        if thinking:
            if markers != [self.begin] or ids[-1] != self.begin:
                raise ProtocolError("thinking template did not end with one open reasoning block")
        elif markers != [self.begin, self.end] or not prompt.endswith(END + "\n\n"):
            raise ProtocolError("non-thinking template did not close its empty reasoning block")
        return ids

    def cue_ids(self, domain: str, cap: int) -> list[int]:
        text = benchmark.cue(domain, cap)
        ids = [int(t) for t in self.tokenizer.encode(text, add_special_tokens=False)]
        if not ids or self.decode(ids) != text or not {*self.blocked, *self.stops, self.end}.isdisjoint(ids):
            raise ProtocolError("forced answer opening does not round-trip as ordinary tokens")
        return ids


def _join_ids(ids: Iterable[int]) -> str:
    return ",".join(map(str, ids))


def request_body(
    prompt: Prompt,
    question: str,
    domain: str,
    tier: str,
    cap: int,
    *,
    max_model_len: int = MAX_MODEL_LEN,
    prompt_max_tokens: int = PROMPT_MAX_TOKENS,
    model_name: str | None = None,
    probe_final: int | None = None,
) -> dict:
    """Build one cold vLLM /v1/completions request body with native reasoning cap and forced answer cue."""
    if (
        tier not in TIERS
        or domain not in benchmark.DOMAINS
        or type(cap) is not int
        or cap < 0
        or (cap not in CAPS and probe_final is None)
    ):
        raise ValueError(f"invalid (tier, domain, cap): {(tier, domain, cap)!r}")
    final = benchmark.ANSWER_TOKENS[domain] if probe_final is None else probe_final
    ids = prompt.render(question, domain, bool(cap))
    if probe_final is None and len(ids) > prompt_max_tokens:
        raise ValueError(f"templated prompt has {len(ids)} tokens; limit is {prompt_max_tokens}")
    max_tokens = cap + bool(cap) + final
    if len(ids) + max_tokens > max_model_len:
        raise ValueError("prompt plus reasoning cap and answer window exceed max_model_len")
    cue = prompt.cue_ids(domain, cap)
    body: dict[str, Any] = {
        **DECODING,
        "model": served_name(tier) if model_name is None else model_name,
        "prompt": ids,
        "max_tokens": max_tokens,
        "stop_token_ids": list(prompt.stops),
        "vllm_xargs": {
            "triage_cap": cap,
            "triage_final": final,
            "triage_end": prompt.end,
            "triage_eos": prompt.eos,
            "triage_stops": _join_ids(prompt.stops),
            "triage_blocked": _join_ids(prompt.blocked),
            "triage_cue": _join_ids(cue),
            "triage_close": benchmark.CLOSE[domain],
            "triage_open_tail": benchmark.OPEN[domain][-1],
        },
    }
    if cap:
        body["thinking_token_budget"] = cap
    if tier == "gate":
        body.update(logprobs=0, return_tokens_as_token_ids=True)
    return body


# Alias matching stage2 callers.
request = request_body


def _xarg(xargs: Mapping[str, Any], suffix: str) -> Any:
    if f"triage_{suffix}" in xargs:
        return xargs[f"triage_{suffix}"]
    return xargs[f"stage2_{suffix}"]


def decode_response(response: Mapping[str, Any], body: Mapping[str, Any], prompt: Prompt, domain: str, seconds: float) -> dict:
    """Validate one cold completion and split reasoning, forced cue, parsed answer, and gate confidence."""
    try:
        usage = response["usage"]
        (choice,) = response["choices"]
        ids, finish = choice["token_ids"], choice["finish_reason"]
        tokens, prompt_tokens = usage["completion_tokens"], usage["prompt_tokens"]
        xargs = body["vllm_xargs"]
        cap, final = _xarg(xargs, "cap"), _xarg(xargs, "final")
        cue = [int(token) for token in str(_xarg(xargs, "cue")).split(",")]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if (
            response["model"] != body["model"]
            or type(cached) is not int
            or cached != 0
            or type(tokens) is not int
            or not 0 < tokens <= body["max_tokens"]
            or type(prompt_tokens) is not int
            or prompt_tokens != len(body["prompt"])
            or choice["prompt_token_ids"] != body["prompt"]
            or not isinstance(ids, list)
            or len(ids) != tokens
            or any(type(t) is not int or t < 0 for t in ids)
            or finish != "stop"
            or ids[-1] != prompt.eos
            or ids.count(prompt.end) != bool(cap)
            or not {*prompt.stops, *prompt.blocked}.isdisjoint(ids[:-1])
        ):
            raise ValueError
        reasoning = ids.index(prompt.end) if cap else 0
        start = reasoning + bool(cap)
        tail = ids[start:]
        if reasoning > cap or tail[: len(cue)] != cue or not len(cue) < len(tail) <= final:
            raise ValueError
        content = prompt.decode(tail[len(cue) : -1])
        status, parsed = benchmark.parse_answer(domain, content)
        result: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": tokens,
            "tokens": tokens,
            "reasoning_tokens": reasoning,
            "answer_tokens": len(tail),
            "cue_tokens": len(cue),
            "reasoning_truncated": bool(cap) and reasoning == cap,
            "answer_window_full": len(tail) == final,
            "parse_status": status,
            "format_valid": status == "valid",
            "answer": parsed,
            "content": content,
            "seconds": seconds,
            "output_token_ids": ids,
        }
        if "logprobs" in body:
            logprobs = choice["logprobs"]
            if logprobs["tokens"] != [f"token_id:{token}" for token in ids] or len(logprobs["token_logprobs"]) != tokens:
                raise ValueError
            written = logprobs["token_logprobs"][start + len(cue) : -1]
            if any(type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in written):
                raise ValueError
            lowest = sorted(written)[: math.ceil(len(written) / 10)]
            confidence = math.fsum(math.exp(x) for x in lowest) / len(lowest) if lowest else None
            result.update(
                low_decile_confidence=confidence,
                unresolved=status != "valid" or confidence is None or confidence < GATE_THRESHOLD,
            )
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as err:
        raise ProtocolError(
            "invalid vLLM completion response: verify cold KV cache, token accounting, forced opening, and EOS"
        ) from err


decode = decode_response


class Client:
    """Loopback HTTP vLLM client for one served tier."""

    timeout = 3600.0

    def __init__(
        self,
        base_url: str,
        weights: Path,
        tier: str,
        prompt: Prompt,
        *,
        max_model_len: int = MAX_MODEL_LEN,
        model_name: str | None = None,
    ) -> None:
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        root = base_url.rstrip("/").removesuffix("/v1")
        url = urlsplit(root)
        if (
            url.scheme != "http"
            or url.hostname not in ("127.0.0.1", "::1")
            or url.path
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("serving Client requires a clean loopback HTTP base URL")
        self.base_url = root
        self.tier = tier
        self.model = served_name(tier) if model_name is None else model_name
        self.weights = weights.resolve()
        self.prompt = prompt
        self.max_model_len = max_model_len
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._headers = {"Content-Type": "application/json"}
        if key := os.environ.get("VLLM_API_KEY"):
            self._headers["Authorization"] = f"Bearer {key}"

    def _json(self, endpoint: str, body: Mapping[str, Any] | None = None) -> dict:
        encoded = json.dumps(dict(body), allow_nan=False).encode("utf-8") if body is not None else None
        req = Request(self.base_url + endpoint, data=encoded, headers=self._headers)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.load(resp)
                if not isinstance(data, dict):
                    raise ValueError
                return data
        except HTTPError as err:
            raise ProtocolError(f"vLLM {endpoint} returned HTTP {err.code}") from None
        except (URLError, OSError, ValueError):
            raise ProtocolError(f"vLLM {endpoint} connection or JSON decoding failed") from None

    def check_server(self) -> str:
        ver = self._json("/version").get("version")
        if not isinstance(ver, str) or ver.partition("+")[0] != VLLM_VERSION:
            raise ProtocolError(f"serving requires vLLM {VLLM_VERSION}, got {ver!r}")
        models = self._json("/v1/models").get("data")
        if not isinstance(models, list) or not any(
            isinstance(m, dict)
            and m.get("id") == self.model
            and m.get("root") == str(self.weights)
            and m.get("max_model_len") == self.max_model_len
            for m in models
        ):
            raise ProtocolError("served model alias, local weights path, or max_model_len mismatch")
        return ver

    def complete(self, body: Mapping[str, Any], domain: str) -> dict:
        start = perf_counter()
        response = self._json("/v1/completions", body)
        return decode_response(response, body, self.prompt, domain, perf_counter() - start)

    def generate(self, question: str, domain: str, cap: int = 0) -> dict:
        body = request_body(
            self.prompt,
            question,
            domain,
            self.tier,
            cap,
            max_model_len=self.max_model_len,
            model_name=self.model,
        )
        return self.complete(body, domain)

    def probe(self) -> dict:
        """Verify native reasoning closure, forced cue tokens, and answer window on synthetic inputs."""
        prompt, results = self.prompt, {}
        filler = prompt.single_token("1")
        for cap in (0, 2):
            cue = prompt.cue_ids("math", cap)
            final = len(cue) + 3
            body = request_body(
                prompt,
                PROBE_QUESTIONS["math"][0],
                "math",
                self.tier,
                cap,
                max_model_len=self.max_model_len,
                model_name=self.model,
                probe_final=final,
            )
            body["allowed_token_ids"] = [filler]
            body["max_tokens"] += 8
            outcome = self.complete(body, "math")
            expected = ([filler] * cap + [prompt.end] if cap else []) + cue + [filler] * 2 + [prompt.eos]
            if outcome["output_token_ids"] != expected:
                raise ProtocolError("forced probe failed to verify native cap, forced opening, or window")
            results[f"forced_cap{cap}"] = expected
        for domain, (question, expected_ans) in PROBE_QUESTIONS.items():
            outcome = self.generate(question, domain, 0)
            if outcome["parse_status"] != "valid" or (expected_ans is not None and outcome["answer"] != expected_ans):
                raise ProtocolError(f"natural {domain} probe did not return a valid expected answer")
            results[f"natural_{domain}"] = {k: outcome[k] for k in ("answer_tokens", "parse_status", "answer")}
        return results


class AnswerControl:
    """Per-request vLLM V1 logits processor enforcing forced answer opening and immediate EOS on close."""

    def __init__(
        self,
        cap: int,
        final: int,
        end: int,
        eos: int,
        stops: Sequence[int],
        blocked: Sequence[int],
        cue: list[int],
        close: str,
        open_tail: str,
        decode_fn: Any,
    ) -> None:
        self.final, self.end, self.eos, self.cue = final, end, eos, cue
        self.close, self.open_tail, self.decode = close, open_tail, decode_fn
        self.reasoning_mask = [*blocked, *stops]
        self.answer_mask = [*blocked, *stops, end]
        self.start: int | None = None if cap else 0
        self.seen = 0

    def __call__(self, output_ids: list[int], logits: Any) -> Any:
        if self.start is None:
            try:
                self.start = output_ids.index(self.end, self.seen) + 1
            except ValueError:
                self.seen = len(output_ids)
                logits[self.reasoning_mask] = -math.inf
                return logits
        written = len(output_ids) - self.start
        if written < len(self.cue):
            forced = self.cue[written]
        elif written >= self.final - 1 or self._closed(output_ids, written - len(self.cue)):
            forced = self.eos
        else:
            logits[self.answer_mask] = -math.inf
            return logits
        if hasattr(logits, "fill_"):
            logits.fill_(-math.inf)
        else:
            logits.fill(-math.inf)
        logits[forced] = 0
        return logits

    def _closed(self, output_ids: list[int], free: int) -> bool:
        if free <= 0:
            return False
        text = self.decode(output_ids[-min(free, CLOSE_WINDOW) :])
        return self.close in (self.open_tail + text if free <= CLOSE_WINDOW else text)


def _processor_params(params: Any) -> tuple | None:
    args = params.extra_args or {}
    prefix = "triage" if "triage_cap" in args else ("stage2" if "stage2_cap" in args else None)
    if prefix is None:
        return None
    try:
        cap, final, end, eos = (args[f"{prefix}_{key}"] for key in ("cap", "final", "end", "eos"))
        stops, blocked, cue = (
            tuple(int(x) for x in args[f"{prefix}_{key}"].split(",")) for key in ("stops", "blocked", "cue")
        )
        close, open_tail = args[f"{prefix}_close"], args[f"{prefix}_open_tail"]
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError("invalid answer-control arguments") from exc
    if (
        any(type(x) is not int or x < 0 for x in (cap, final, end, eos))
        or final < len(cue) + 2
        or eos not in stops
        or end in (*stops, *blocked)
        or set(stops) & set(blocked)
        or not set(cue).isdisjoint({*stops, *blocked, end})
        or not isinstance(close, str)
        or not close
        or not isinstance(open_tail, str)
        or len(open_tail) != 1
        or params.thinking_token_budget != (cap or None)
    ):
        raise ValueError("invalid answer-control arguments")
    return cap, final, end, eos, stops, blocked, list(cue), close, open_tail


# --- Prometheus /metrics Scraping & Server Lifecycle ---


@dataclass(frozen=True)
class MetricsSample:
    running: int
    waiting: int
    kv_fraction: float
    preemptions: int
    generation_tokens_total: float | None = None
    queue_sum: float | None = None
    queue_count: int | None = None

    @property
    def state(self) -> tuple[int, int, float]:
        return self.running, self.waiting, self.kv_fraction


def parse_metrics(text: str, *, max_num_seqs: int | None = None) -> MetricsSample:
    """Parse Prometheus /metrics exposition text from a vLLM V1 server."""
    found: dict[str, float] = {}
    gen_tokens_sum = 0.0
    has_gen_tokens = False
    histogram: dict[str, tuple[str | None, float] | None] = {}
    for line in text.splitlines():
        match_name = re.match(r"^[^\s{]+", line)
        if match_name is None or (name := match_name[0]) not in _WATCHED_METRICS:
            continue
        match = re.fullmatch(r"[^\s{]+(\{[^}]*\})?\s+(\S+)(?:\s+\d+)?", line)
        if match is None:
            raise ValueError(f"malformed Prometheus metric line for {name}")
        value = float(match[2])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid metric sample value for {name}: {match[2]!r}")
        if name == GENERATION_TOKENS_METRIC:
            gen_tokens_sum += value
            has_gen_tokens = True
            continue
        if name in (QUEUE_SUM, QUEUE_COUNT):
            histogram[name] = (match[1], value) if name not in histogram else None
            continue
        if name in found:
            raise ValueError(f"duplicate scheduler metric series: {name}")
        found[name] = value

    try:
        running, waiting, kv, preemptions = (found[name] for name in REQUIRED_METRICS)
    except KeyError as exc:
        raise ValueError(f"required vLLM scheduler metric missing: {exc.args[0]}") from exc
    if (
        (max_num_seqs is not None and running > max_num_seqs)
        or kv > 1.0 + 1e-9
        or not all(v.is_integer() for v in (running, waiting, preemptions))
    ):
        raise ValueError("vLLM scheduler metrics exceed configured limits or have noninteger counts")
    q_sum_entry, q_cnt_entry = histogram.get(QUEUE_SUM), histogram.get(QUEUE_COUNT)
    q_sum: float | None = None
    q_cnt: int | None = None
    if (
        q_sum_entry is not None
        and q_cnt_entry is not None
        and q_sum_entry[0] == q_cnt_entry[0]
        and q_cnt_entry[1].is_integer()
    ):
        q_sum = q_sum_entry[1]
        q_cnt = int(q_cnt_entry[1])
    return MetricsSample(
        running=int(running),
        waiting=int(waiting),
        kv_fraction=min(1.0, float(kv)),
        preemptions=int(preemptions),
        generation_tokens_total=gen_tokens_sum if has_gen_tokens else None,
        queue_sum=q_sum,
        queue_count=q_cnt,
    )


def scrape_metrics(port: int, *, timeout: float = 2.0, max_num_seqs: int | None = None) -> MetricsSample:
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{HOST}:{port}/metrics returned HTTP {response.status}")
            body = response.read(2**21 + 1)
            if len(body) > 2**21:
                raise RuntimeError("oversized /metrics response")
            return parse_metrics(body.decode("utf-8"), max_num_seqs=max_num_seqs)
    finally:
        conn.close()


def healthy(port: int, *, timeout: float = 0.5) -> bool:
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def check_port(port: int) -> None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((HOST, port))
    except OSError as exc:
        raise RuntimeError(f"cannot bind {HOST}:{port}: {exc}") from exc


def clean_up_processes(servers: Sequence[subprocess.Popen]) -> None:
    """Terminate owned server process groups cleanly before reaping PGIDs."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in servers:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        if servers and sig == signal.SIGTERM:
            sleep(3.0)
    for process in servers:
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


@contextmanager
def managed_servers(
    specs: Sequence[Mapping[str, Any]],
    *,
    startup_timeout: float = 900.0,
):
    """Launch and supervise one or more loopback vLLM V1 servers with synthetic probes.

    Each spec dictionary requires keys: tier, weights (Path), port (int), device (str),
    log_path (Path), and optional max_model_len, max_num_seqs, kv_cache_bytes, extra_env.
    """
    installed = version("vllm")
    if installed.partition("+")[0] != VLLM_VERSION:
        raise ValueError(f"serving requires vLLM {VLLM_VERSION}, found {installed}")
    for spec in specs:
        check_port(int(spec["port"]))

    children: list[subprocess.Popen] = []
    clients: list[Client] = []
    try:
        for spec in specs:
            tier = str(spec["tier"])
            weights = Path(spec["weights"]).resolve(strict=True)
            port = int(spec["port"])
            max_len = int(spec.get("max_model_len", MAX_MODEL_LEN))
            max_seqs = int(spec.get("max_num_seqs", MAX_NUM_SEQS_COLLECT))
            kv_bytes = spec.get("kv_cache_bytes")
            sched_cls = spec.get("scheduler_cls")
            cmd = [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                str(weights),
                "--host",
                HOST,
                "--port",
                str(port),
                "--served-model-name",
                served_name(tier),
                *engine_args(
                    max_model_len=max_len,
                    max_num_seqs=max_seqs,
                    kv_cache_bytes=kv_bytes,
                    scheduler_cls=sched_cls,
                ),
                "--safetensors-load-strategy",
                "prefetch",
            ]
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(spec["device"]),
                "VLLM_USE_V2_MODEL_RUNNER": "0",
                "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(startup_timeout)),
                "VLLM_HOST_IP": HOST,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                **(spec.get("extra_env") or {}),
            }
            log_path = Path(spec["log_path"])
            with log_path.open("x", encoding="utf-8") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=log_path.parent,
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            children.append(proc)
            prompt = spec.get("prompt") or Prompt.load(weights)
            clients.append(Client(f"http://{HOST}:{port}", weights, tier, prompt, max_model_len=max_len))

        deadline = monotonic() + startup_timeout
        while not all(healthy(int(spec["port"])) for spec in specs):
            for spec, proc in zip(specs, children, strict=True):
                status = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if status is not None:
                    raise RuntimeError(f"{spec['tier']} vLLM exited ({status.si_status}); see {spec['log_path']}")
            if monotonic() >= deadline:
                raise TimeoutError(f"vLLM servers did not become healthy within {startup_timeout:g}s")
            sleep(0.5)

        for client in clients:
            client.check_server()
            client.probe()

        def check_alive() -> None:
            for spec, proc in zip(specs, children, strict=True):
                status = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if status is not None:
                    raise RuntimeError(f"{spec['tier']} vLLM exited ({status.si_status}); see {spec['log_path']}")

        yield tuple(clients), check_alive
    finally:
        clean_up_processes(children)


def __getattr__(name: str) -> Any:
    """Lazy loader for AnswerLogitsProcessor so CPU tests need neither vLLM nor torch."""
    if name != "AnswerLogitsProcessor":
        raise AttributeError(name)
    from transformers import AutoTokenizer  # type: ignore[import-not-found]
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor  # type: ignore[import-not-found]

    class AnswerLogitsProcessor(AdapterLogitsProcessor):
        def __init__(self, vllm_config: Any, device: Any, is_pin_memory: bool) -> None:
            super().__init__(vllm_config, device, is_pin_memory)
            tokenizer = AutoTokenizer.from_pretrained(
                vllm_config.model_config.tokenizer,
                local_files_only=True,
                trust_remote_code=False,
            )
            self.decode = partial(tokenizer.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        def is_argmax_invariant(self) -> bool:
            return False

        @classmethod
        def validate_params(cls, sampling_params: Any) -> None:
            _processor_params(sampling_params)

        def new_req_logits_processor(self, params: Any) -> Any:
            args = _processor_params(params)
            return AnswerControl(*args, self.decode) if args is not None else None

    AnswerLogitsProcessor.__qualname__ = name
    globals()[name] = AnswerLogitsProcessor
    return AnswerLogitsProcessor
