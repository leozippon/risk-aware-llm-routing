"""Question-only Stage 1 inference on vLLM 0.22.0 (legacy V1 model runner).

Native thinking_token_budget inserts the official Qwen reasoning end token.
The worker processor only constrains the independent final window and prevents
premature EOS/reopening; it never inserts the reasoning end token itself.
"""

import ast
import hashlib
import json
import math
import re
from functools import partial
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from ..data import NUMBER
from ..inference import Generator as Stage0Client
from ..inference import ProtocolError, REASONING_CONFIG
from .panel import PROMPT_MAX_TOKENS

VLLM_VERSION = "0.22.0"
DEPTHS = (0, 512, 2048, 4096)
FINAL_TOKENS = {"math": 512, "code": 1024}
MAX_NUM_SEQS = 8
TIERS = ("gate", "specialist")
PREFERRED_MODELS = {
    "gate": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    "specialist": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}
HYBRID_FLAGS = ("--mamba-cache-mode", "none", "--gdn-prefill-backend", "triton")
PROCESSOR = "triage.stage1.inference:BoundaryLogitsProcessor"
START, END = "<think>", "</think>"
END_OF_TEXT, EOM = "<|endoftext|>", "<|im_end|>"
INSTRUCTIONS = {
    "math": r"Solve the problem. In the final answer after any reasoning, write exactly one numerical result as \boxed{number}; use a decimal, integer or rational, with no units. Do not continue reasoning in the final answer.",
    "code": "Solve the problem. In the final answer after any reasoning, write only one complete Python 3 program in a single ```python fenced block. Read standard input and write standard output as requested. Do not continue reasoning or add explanation in the final answer.",
}
DECODING = {
    "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
    "repetition_penalty": 1.0, "seed": 0, "n": 1, "stream": False,
    "add_special_tokens": False, "return_token_ids": True, "skip_special_tokens": False,
}
GATE_THRESHOLD = 0.5
_NUMERIC = rf"(?:{NUMBER}(?:\s*/\s*(?P<slash>{NUMBER}))?|[+-]?\\(?:d?frac|tfrac)\s*\{{[+-]?\d+\}}\s*\{{(?P<tex>[+-]?\d+)\}})"
_BOX = re.compile(rf"\\boxed\s*\{{\s*{_NUMERIC}\s*\}}\s*(?:\$\$?|\\\]|\\\))?\s*\Z")
_CODE = re.compile(r"\s*```(?:python(?:3)?|py)?[ \t]*\r?\n(?P<answer>.*?)\r?\n```[ \t]*\s*\Z", re.S | re.I)


def protocol_manifest() -> dict:
    return {
        "schema": 1, "vllm": VLLM_VERSION, "model_runner": "legacy V1", "endpoint": "/v1/completions",
        "instructions": INSTRUCTIONS, "decoding": DECODING, "specialist_depths": list(DEPTHS),
        "reasoning_config": REASONING_CONFIG, "processor": PROCESSOR,
        "prompt": "official local chat template with explicit enable_thinking; end prompt at open reasoning token for positive depth (append for dense Qwen3)",
        "final_tokens_including_eos": FINAL_TOKENS, "reasoning_end_overhead": 1,
        "gate_rule": {
            "unresolved": "final not parseable OR low decile probability mean < threshold",
            "probability": "arithmetic mean of the lowest ceil(0.10*n) exp(raw chosen-token logprobs) over the final excluding EOS",
            "threshold": GATE_THRESHOLD,
            "math_format": "unique terminal numeric boxed result or bare numeric result (decimal, integer, rational)",
            "code_format": "nonempty syntactically valid Python, in a single terminal fence or bare; no execution",
        },
        "max_num_seqs": MAX_NUM_SEQS, "prefix_caching": False,
        "preferred_snapshots": {tier: {"model": model, "revision": rev} for tier, (model, rev) in PREFERRED_MODELS.items()},
        "serving_limits": "measured context and KV pool required from the frozen physical report; full templated prompt bounded by the panel and measured prompt limits without truncation",
        "timing": "HTTP-wall per request; concurrent batches not used to fit physical service rates",
    }


def served_name(tier: str) -> str:
    if tier not in TIERS:
        raise ValueError("tier must be gate or specialist")
    return f"stage1-{tier}"


def engine_args(family: str, max_model_len: int, kv_cache_bytes: int | None = None) -> list[str]:
    """Shared static serving flags for capture/live and the batch-physics setup."""
    args = [
        "--dtype", "bfloat16", "--kv-cache-dtype", "auto", "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len), "--max-num-seqs", str(MAX_NUM_SEQS),
        "--no-enable-prefix-caching", "--no-enable-log-requests", "--no-async-scheduling",
        "--enforce-eager", "--generation-config", "vllm",
    ]
    if family == "qwen3_5":
        args += ["--language-model-only", *HYBRID_FLAGS]
    elif family == "qwen3_5_text":
        args += list(HYBRID_FLAGS)
    elif family != "qwen3":
        raise ValueError("unsupported Stage 1 model family")
    if kv_cache_bytes is not None:
        if type(kv_cache_bytes) is not int or kv_cache_bytes <= 0:
            raise ValueError("KV cache bytes must be a positive integer")
        args += ["--kv-cache-memory-bytes", str(kv_cache_bytes)]
    return args


def model_manifest(weights: Path) -> dict:
    """Bind the local snapshot path, tokenizer/config bytes and shard metadata.

    Large weights are not rehashed on every restart; use immutable, verified
    local snapshots. The shard metadata here detects changes, not provenance.
    """
    weights = weights.resolve(strict=True)
    family = _model_family(weights)
    if family not in ("qwen3_5", "qwen3_5_text", "qwen3"):
        raise ValueError("use a local official Qwen3.5 or dense Qwen3 snapshot")
    shards = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(weights.glob("*.safetensors")) if p.is_file()}
    if not shards:
        raise ValueError("local model snapshot has no safetensors weights")
    metadata = {}
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "chat_template.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
                 "model.safetensors.index.json"):
        path = weights / name
        if path.is_file():
            metadata[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(weights), "family": family, "json_template_sha256": metadata, "shards_size_mtime_ns": shards}


def _model_family(weights: Path) -> str:
    try:
        family = json.loads((weights / "config.json").read_bytes())["model_type"]
    except (KeyError, OSError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("missing or invalid local Qwen config.json") from exc
    if not isinstance(family, str):
        raise ValueError("local model config must identify its architecture")
    return family


def _flag_pairs(flags: list[str]) -> dict[str, str | None]:
    pairs: dict[str, str | None] = {}
    current = None
    for flag in flags:
        if flag.startswith("--") and flag not in pairs:
            pairs[flag] = None
            current = flag
        elif not flag.startswith("--") and current is not None:
            pairs[current] = flag
            current = None
        else:
            raise ValueError("invalid or duplicate Stage 1 engine flag")
    return pairs


def prompt_limit(max_model_len: int) -> int:
    """Effective template-inclusive limit for the context used by physics."""
    from .physics import FULL_OUTPUT

    limit = min(PROMPT_MAX_TOKENS, max_model_len - FULL_OUTPUT)
    if limit <= 0:
        raise ValueError("Stage 1 context leaves no prompt allowance after the physical output reserve")
    return limit


def physics_tier(report: dict, model: dict, tier: str) -> dict:
    """Validate and return the serving settings measured for this exact snapshot."""
    from .physics import FULL_OUTPUT

    try:
        measured = report["tiers"][tier]
        context, budget = measured["max_model_len"], measured["kv_cache_memory_bytes"]
        max_prompt = report["max_prompt_tokens"]
        flags = measured["engine_args"]
        if (report["compatible"] is not True or report["vllm_version"].partition("+")[0] != VLLM_VERSION
                or measured["weights"] != model["path"] or measured["config_sha256"] != model["json_template_sha256"]["config.json"]
                or type(max_prompt) is not int or not 0 < max_prompt <= PROMPT_MAX_TOKENS
                or type(context) is not int or context != max_prompt + FULL_OUTPUT
                or report["max_model_len"] != context or type(budget) is not int or budget <= 0
                or measured["max_num_seqs"] != MAX_NUM_SEQS or measured["engine_env"] != {"VLLM_USE_V2_MODEL_RUNNER": "0"}
                or not isinstance(flags, list) or _flag_pairs(flags) != _flag_pairs(engine_args(model["family"], context, budget))):
            raise ValueError
    except (AttributeError, TypeError, KeyError, ValueError):
        raise ValueError(f"physical report is incompatible with Stage 1 {tier} snapshot or engine settings") from None
    return {"max_model_len": context, "max_prompt_tokens": max_prompt, "kv_cache_memory_bytes": budget,
            "engine_args": flags, "vllm_version": report["vllm_version"]}


class QwenPrompt:
    """Render official local templates and validate the exact token boundaries."""

    instructions = INSTRUCTIONS  # System message by domain; Stage 2 substitutes its own.

    def __init__(self, tokenizer, family: str):
        self.tokenizer, self.family = tokenizer, family
        self.begin, self.end = self.single_token(START), self.single_token(END)
        self.eos = self.single_token(EOM)
        self.stops = tuple(sorted({self.eos, self.single_token(END_OF_TEXT)}))
        if tokenizer.eos_token_id != self.eos or len({self.begin, self.end, *self.stops}) != 4:
            raise ProtocolError("incompatible Qwen tokenizer special/control IDs")
        self.blocked = tuple(sorted((set(tokenizer.all_special_ids) | {self.begin}) - {*self.stops, self.end}))
        self.forbidden = tuple(set(tokenizer.all_special_tokens) | {START, END, EOM, END_OF_TEXT, "<|im_start|>"})
        # Validate both branches before any real question is rendered.
        for thinking in (False, True):
            self.render("What is 2 plus 3?", "math", thinking)

    @classmethod
    def load(cls, weights: Path):
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        family = _model_family(weights)
        tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True, trust_remote_code=False)
        return cls(tokenizer, family)

    def single_token(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or self.decode(ids) != text:
            raise ProtocolError("expected a standalone Qwen control/probe token")
        return ids[0]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def render(self, question: str, domain: str, thinking: bool) -> list[int]:
        if not question.strip() or any(marker in question for marker in self.forbidden):
            raise ValueError("empty question or Qwen control text in question")
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.instructions[domain]}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
        if thinking:
            # v0.22.0 counts tokens already after <think> in the native budget.
            # Preserve the official template except for this trailing newline.
            if prompt.endswith(START + "\n"):
                prompt = prompt[:-1]
            elif self.family == "qwen3" and prompt.endswith("<|im_start|>assistant\n"):
                prompt += START  # Dense Qwen3 opens this block on its first generated token.
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        markers = [token for token in ids if token in (self.begin, self.end)]
        if thinking:
            if markers != [self.begin] or ids[-1] != self.begin:
                raise ProtocolError("official thinking template did not leave exactly one open reasoning block")
        elif markers != [self.begin, self.end] or not prompt.endswith(END + "\n\n"):
            raise ProtocolError("official non-thinking template did not close its empty reasoning block")
        return ids


def _request(prompt: QwenPrompt, question: str, domain: str, tier: str, depth: int, *, max_model_len: int, probe_final: int | None = None) -> dict:
    model = served_name(tier)
    if type(depth) is not int or (tier == "gate" and depth != 0) or (depth not in DEPTHS and probe_final is None):
        raise ValueError("gate must use zero reasoning; specialist depth must be 0, 512, 2048 or 4096")
    final = FINAL_TOKENS[domain] if probe_final is None else probe_final
    ids = prompt.render(question, domain, bool(depth))
    max_tokens = depth + bool(depth) + final
    if len(ids) + max_tokens > max_model_len:
        raise ValueError("question plus reserved answer exceeds Stage 1 context; no prompt truncation is permitted")
    if probe_final is None and len(ids) > (limit := prompt_limit(max_model_len)):
        raise ValueError(f"templated prompt has {len(ids)} tokens; Stage 1 maximum is {limit}")
    body = {
        **DECODING, "model": model, "prompt": ids, "max_tokens": max_tokens,
        "stop_token_ids": list(prompt.stops),
        "vllm_xargs": {
            "stage1_depth": depth, "stage1_final": final, "stage1_begin": prompt.begin,
            "stage1_end": prompt.end, "stage1_eos": prompt.eos,
            "stage1_stops": ",".join(map(str, prompt.stops)),
            "stage1_blocked": ",".join(map(str, prompt.blocked)),
        },
    }
    if depth:
        body["thinking_token_budget"] = depth
    if tier == "gate":
        body.update(logprobs=0, return_tokens_as_token_ids=True)
    return body


def _parseable(text: str, domain: str) -> bool:
    if domain == "math":
        stripped = text.strip().replace("−", "-")
        match = _BOX.search(stripped) if stripped.count(r"\boxed") == 1 else re.fullmatch(_NUMERIC, stripped)
        if match is None:
            return False
        denominator = match["slash"] or match["tex"]
        return denominator is None or any(digit in "123456789" for digit in denominator)
    match = _CODE.fullmatch(text)
    if text.count("```") != (2 if match else 0):
        return False
    try:
        return bool(ast.parse((match["answer"] if match else text).strip()).body)
    except (SyntaxError, ValueError, RecursionError):
        return False


def _decode(response: dict, request: dict, prompt: QwenPrompt, domain: str, seconds: float) -> dict:
    try:
        usage = response["usage"]
        choice, = response["choices"]
        ids, finish, raw = choice["token_ids"], choice["finish_reason"], choice["text"]
        tokens, prompt_tokens = usage["completion_tokens"], usage["prompt_tokens"]
        depth, final_cap = request["vllm_xargs"]["stage1_depth"], request["vllm_xargs"]["stage1_final"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        illegal_inside = {*prompt.stops, *prompt.blocked}
        if (
            response["model"] != request["model"] or type(cached) is not int or cached != 0
            or type(tokens) is not int or not 0 < tokens <= request["max_tokens"]
            or type(prompt_tokens) is not int or prompt_tokens != len(request["prompt"])
            or choice["prompt_token_ids"] != request["prompt"]
            or not isinstance(ids, list) or len(ids) != tokens or any(type(token) is not int or token < 0 for token in ids)
            or not isinstance(raw, str) or finish not in ("stop", "length")
            or prompt.begin in ids or ids.count(prompt.end) != bool(depth)
            or not illegal_inside.isdisjoint(ids[:-1])
            or ids[-1] not in prompt.stops
        ):
            raise ValueError
        reasoning = ids.index(prompt.end) if depth else 0
        final_ids = ids[reasoning + bool(depth):]
        if reasoning > depth or not 1 <= len(final_ids) <= final_cap:
            raise ValueError
        if len(final_ids) == final_cap and final_ids[-1] != prompt.eos:
            raise ValueError
        if finish == "length" and len(final_ids) != final_cap:
            raise ValueError
        text = prompt.decode(final_ids[:-1])
        if depth and END not in raw:
            raise ValueError
        parseable = _parseable(text, domain)
        at_limit = len(final_ids) == final_cap
        result = {
            "correct": None, "raw_text": raw, "text": text, "output_token_ids": ids,
            "format_valid": parseable, "status": "valid" if parseable else ("budget_failure" if at_limit else "format_failure"),
            "tokens": tokens, "prompt_tokens": prompt_tokens, "cached_prompt_tokens": cached, "seconds": seconds,
            "reasoning_tokens": reasoning, "final_tokens": len(final_ids), "finish_reason": finish,
            "reasoning_closed": bool(depth), "reasoning_budget_reached": bool(depth and reasoning == depth),
            "final_budget_reached": at_limit, "reasoning_budget": depth, "final_budget": final_cap,
        }
        if "logprobs" in request:
            logprobs = choice["logprobs"]["token_logprobs"]
            if (choice["logprobs"]["tokens"] != [f"token_id:{token}" for token in ids]
                    or not isinstance(logprobs, list) or len(logprobs) != tokens or any(
                        type(x) not in (int, float) or not math.isfinite(x) or x > 0 for x in logprobs[:-1]
                    )):
                raise ValueError
            tail = sorted(logprobs[:-1])[:math.ceil((tokens - 1) / 10)]
            confidence = math.fsum(math.exp(x) for x in tail) / len(tail) if tail else None
            result.update(chosen_logprobs=logprobs[:-1], low_decile_confidence=confidence,
                          unresolved=not parseable or confidence is None or confidence < GATE_THRESHOLD)
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as err:
        raise ProtocolError("invalid Stage 1 response: check cold cache, usage, boundary, EOS and chosen-token evidence") from err


class Generator:
    """Loopback-only Stage 1 HTTP client. Never accepts labels, tests or gold."""

    def __init__(self, base_url: str, weights: Path, tier: str, prompt: QwenPrompt, *, max_model_len: int):
        if type(max_model_len) is not int or max_model_len <= 0:
            raise ValueError("the actual vLLM max model length is required")
        self.max_model_len = max_model_len
        self.model, self.tier = served_name(tier), tier
        self._transport = Stage0Client(base_url, self.model, tier)
        url = urlsplit(self._transport.base_url)
        if url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1") or url.path:
            raise ValueError("Stage 1 question collection requires a loopback HTTP base URL")
        self.weights, self.prompt = weights.resolve(), prompt

    def _json(self, endpoint: str, body: dict | None = None) -> dict:
        return self._transport._json(endpoint, body)

    def check_server(self) -> str:
        version = self._json("/version").get("version")
        if not isinstance(version, str) or version.partition("+")[0] != VLLM_VERSION:
            raise ProtocolError(f"Stage 1 requires vLLM {VLLM_VERSION}")
        models = self._json("/v1/models").get("data")
        if not isinstance(models, list) or not any(
            isinstance(model, dict) and model.get("id") == self.model and model.get("root") == str(self.weights)
            and model.get("max_model_len") == self.max_model_len for model in models
        ):
            raise ProtocolError("requested model alias and local snapshot were not advertised by vLLM")
        return version

    def _generate(self, body: dict, domain: str) -> dict:
        start = perf_counter()
        response = self._json("/v1/completions", body)
        return _decode(response, body, self.prompt, domain, perf_counter() - start)

    def generate(self, question: str, depth: int = 0, *, domain: str) -> dict:
        return self._generate(_request(self.prompt, question, domain, self.tier, depth, max_model_len=self.max_model_len), domain)

    def probe(self) -> dict:
        """Constrain synthetic decoding to prove that both boundaries override logits."""
        prompt = self.prompt
        filler = prompt.single_token("1")
        cases = (("none", 0, 4),) if self.tier == "gate" else (("none", 0, 4), ("forced_end", 2, 6))
        results = {}
        for name, depth, final in cases:
            body = _request(prompt, "What is 2 plus 3?", "math", self.tier, depth,
                            max_model_len=self.max_model_len, probe_final=final)
            # v0.22.0 applies this mask before both processors. Neither EOS nor END
            # can occur naturally; only the respective boundary may unmask it.
            body["allowed_token_ids"] = [filler]
            body["max_tokens"] += 8  # Prove the final window is independent of request length.
            outcome = self._generate(body, "math")
            expected = ([filler] * depth + [prompt.end] if depth else []) + [filler] * (final - 1) + [prompt.eos]
            if (outcome["reasoning_tokens"] != depth or outcome["final_tokens"] != final
                    or outcome["output_token_ids"] != expected):
                raise ProtocolError("synthetic probe did not verify cold no-thinking/native closure and independent final boundaries")
            results[name] = {
                "allowed_token_ids": [filler], "max_tokens": body["max_tokens"],
                **{key: outcome[key] for key in ("tokens", "prompt_tokens", "cached_prompt_tokens", "reasoning_tokens",
                                                "final_tokens", "finish_reason", "output_token_ids")},
            }
        return results


def _boundary_logits(depth, final, end, eos, stops, blocked, output_ids, logits):
    for token in blocked:
        logits[token] = -math.inf
    if depth and end not in output_ids:
        for token in stops:
            logits[token] = -math.inf
        return logits  # The native budget, not this processor, can force END.
    logits[end] = -math.inf
    final_so_far = len(output_ids) - (output_ids.index(end) + 1 if depth else 0)
    if final_so_far >= final - 1:
        logits.fill_(-math.inf)
        logits[eos] = 0
    return logits


def _processor_params(params) -> tuple | None:
    args = params.extra_args or {}
    if "stage1_depth" not in args:
        return None
    depth, final, begin, end, eos = (args[f"stage1_{key}"] for key in ("depth", "final", "begin", "end", "eos"))
    try:
        stops, blocked = (tuple(int(x) for x in args[f"stage1_{key}"].split(",")) for key in ("stops", "blocked"))
    except (AttributeError, KeyError, ValueError) as exc:
        raise ValueError("invalid Stage 1 special-token lists") from exc
    if (any(type(x) is not int or x < 0 for x in (depth, final, begin, end, eos)) or final < 1
            or begin not in blocked or end in (*stops, *blocked) or eos not in stops
            or set(stops) & set(blocked) or params.thinking_token_budget != (depth or None)):
        raise ValueError("invalid Stage 1 phase boundary parameters")
    return depth, final, end, eos, stops, blocked


def __getattr__(name: str):
    # Lazy like Stage 0: clients and CPU-only tests do not import CUDA modules.
    if name != "BoundaryLogitsProcessor":
        raise AttributeError(name)
    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor  # type: ignore[import-not-found]

    class BoundaryLogitsProcessor(AdapterLogitsProcessor):
        def is_argmax_invariant(self):
            return False

        @classmethod
        def validate_params(cls, sampling_params):
            _processor_params(sampling_params)

        def new_req_logits_processor(self, params):
            args = _processor_params(params)
            return partial(_boundary_logits, *args) if args is not None else None

    BoundaryLogitsProcessor.__qualname__ = name
    globals()[name] = BoundaryLogitsProcessor
    return BoundaryLogitsProcessor
