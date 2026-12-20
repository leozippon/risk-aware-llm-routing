"""One cold vLLM completion per tier/depth, shared by collection and live routing.

vLLM 0.22.0 and 0.32.0 implement thinking_token_budget in the CompletionRequest
and track an open reasoning block in the actual prompt token IDs. The legacy
V1 runner's AdapterLogitsProcessor caps the final allowance after </think>.
Reference: https://docs.vllm.ai/en/v0.22.0/features/reasoning_outputs/
"""

import json
import math
import os
import re
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .data import NUMBER

VLLM_VERSION = "0.32.0"  # Local live-serving pin.
VLLM_VERSIONS = ("0.22.0", VLLM_VERSION)  # Source-checked collection backends.
MODEL_REVISIONS = {
    "gate": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "specialist": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
GATE_TOKENS = 128
CAPS = (64, 256, 768)
FINAL_TOKENS = 32  # Includes an EOS if generated, but not the reasoning delimiter.
GATE_MIN_LOGPROB = -math.log(2)  # A chosen digit token with P < 0.5 triggers referral.
THINK_START, THINK_END = 151667, 151668
EOS = 151645
END_TOKENS = {EOS, 151643}
TIER_ARG = "triage_tier"
PROCESSOR = "triage.inference:BoundaryLogitsProcessor"
REASONING_CONFIG = {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}
INSTRUCTION = "Solve the math problem and end your response with <final>NUMBER</final>. Put only the numerical answer, without units, inside the tags."
CHAT = "<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
PREFILLS = {"gate": "<think>\n\n</think>\n\n", "specialist": "<think>"}
FINAL = re.compile(rf"<final>\s*(?P<number>{NUMBER})\s*</final>\s*\Z")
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
    "return_tokens_as_token_ids": False,
}


class ProtocolError(RuntimeError):
    """A server response does not satisfy the fixed collection protocol."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def protocol_manifest() -> dict:
    return {
        "version": 1,
        "vllm_versions": list(VLLM_VERSIONS),
        "models": {tier: {"id": model, "revision": rev} for tier, (model, rev) in MODEL_REVISIONS.items()},
        "endpoint": "/v1/completions",
        "chat": CHAT,
        "instruction": INSTRUCTION,
        "prefills": PREFILLS,
        "decoding": DECODING,
        "gate_max_tokens": GATE_TOKENS,
        "gate_min_digit_logprob": GATE_MIN_LOGPROB,
        "specialist_reasoning_caps": list(CAPS),
        "specialist_reasoning_end_overhead": 1,
        "specialist_final_tokens_including_eos": FINAL_TOKENS,
        "processor": PROCESSOR,
        "reasoning_config": REASONING_CONFIG,
        "prefix_caching": False,
        "timing": "HTTP client wall seconds, including queue and serialization",
    }


def _request(question: str, model: str, tier: str, cap: int | None) -> dict:
    forbidden = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    if not question.strip() or any(marker in question for marker in forbidden):
        raise ValueError("question is empty or contains a Qwen control marker")
    request = {
        **DECODING,
        "model": model,
        "prompt": CHAT.format(instruction=INSTRUCTION, question=question) + PREFILLS[tier],
        "vllm_xargs": {TIER_ARG: tier},
    }
    if tier == "gate":
        if cap is not None:
            raise ValueError("gate cap is fixed at 128 output tokens; omit cap")
        request.update(max_tokens=GATE_TOKENS, logprobs=0)
    else:
        if type(cap) is not int or cap not in CAPS:
            raise ValueError(f"specialist cap must be one of {CAPS}")
        request.update(max_tokens=cap + 1 + FINAL_TOKENS, thinking_token_budget=cap)
    return request


def _gate_logprob(choice: dict, text: str, match: re.Match, tokens: int) -> float | None:
    try:
        pieces = choice["logprobs"]["tokens"]
        logprobs = choice["logprobs"]["token_logprobs"]
        if len(pieces) != len(logprobs) or len(pieces) != tokens:
            raise ValueError
        # A vLLM logprob entry for the final EOS may have text absent from choice.text.
        if not "".join(pieces).startswith(text):
            return None  # Chosen-token text cannot be aligned to the numerical final.
        digits = {i for i in range(*match.span("number")) if "0" <= text[i] <= "9"}
        scores = []
        start = 0
        for piece, lp in zip(pieces, logprobs, strict=True):
            end = start + len(piece)
            if digits.intersection(range(start, end)):
                if type(lp) not in (int, float) or not math.isfinite(lp) or lp > 0:
                    raise ValueError
                scores.append(lp)
            start = end
        return float(min(scores)) if scores else None
    except (KeyError, TypeError, ValueError) as err:
        raise ProtocolError("invalid chosen-token log probabilities from gate") from err


def _checked_choice(response: dict, request: dict) -> tuple[dict, int, int]:
    try:
        usage = response["usage"]
        choice, = response["choices"]
        token_ids = choice["token_ids"]
        prompt_ids = choice["prompt_token_ids"]
        text = choice["text"]
        finish = choice["finish_reason"]
        tokens = usage["completion_tokens"]
        prompt_tokens = usage["prompt_tokens"]
        # v0.22.0 omits the details when the count is zero; v0.32.0 includes zero.
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if (
            response["model"] != request["model"]
            or type(cached) is not int or cached != 0
            or type(tokens) is not int or not 0 <= tokens <= request["max_tokens"]
            or type(prompt_tokens) is not int or prompt_tokens <= 0
            or not isinstance(token_ids, list) or len(token_ids) != tokens
            or not isinstance(prompt_ids, list) or len(prompt_ids) != prompt_tokens
            or not isinstance(text, str) or finish not in ("stop", "length")
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError) as err:
        raise ProtocolError("invalid vLLM response, token accounting, or prefix cache details") from err

    return choice, tokens, prompt_tokens


def _specialist_final(choice: dict, cap: int) -> tuple[str, dict]:
    ids = choice["token_ids"]
    if choice["prompt_token_ids"][-1] != THINK_START or THINK_START in ids or ids.count(THINK_END) > 1:
        raise ProtocolError("unexpected specialist reasoning markers")
    closed = THINK_END in ids
    early_eos = 1 if ids and ids[-1] in END_TOKENS else 0
    reasoning = ids.index(THINK_END) if closed else len(ids) - early_eos
    final = len(ids) - reasoning - 1 if closed else 0
    if reasoning > cap or final > FINAL_TOKENS:
        raise ProtocolError("specialist reasoning or final token budget exceeded")
    if closed:
        _, marker, text = choice["text"].partition("</think>")
        if not marker:
            raise ProtocolError("specialist reasoning boundary missing from decoded text")
    else:
        text = ""  # Even a numerical marker inside unterminated reasoning is not a final.
    return text, {"reasoning_tokens": reasoning, "final_tokens": final, "reasoning_closed": closed}


def _decode(response: dict, request: dict, tier: str, seconds: float) -> dict:
    choice, tokens, prompt_tokens = _checked_choice(response, request)
    text = choice["text"]
    result = {"tokens": tokens, "prompt_tokens": prompt_tokens, "seconds": seconds, "finish_reason": choice["finish_reason"]}
    if tier == "specialist":
        text, diagnostics = _specialist_final(choice, request["thinking_token_budget"])
        result.update(diagnostics)
    elif THINK_START in choice["token_ids"] or THINK_END in choice["token_ids"]:
        raise ProtocolError("gate unexpectedly generated a reasoning marker")

    match = FINAL.search(text) if text.count("<final>") == text.count("</final>") == 1 else None
    result["answer"] = match.group("number") if match else ""
    if tier == "gate":
        minimum = _gate_logprob(choice, text, match, tokens) if match else None
        result.update(answer_min_logprob=minimum, unresolved=minimum is None or minimum < GATE_MIN_LOGPROB)
    return result


def supported_vllm(version: str) -> bool:
    # CUDA-specific wheels can carry a PEP 440 local build suffix.
    return version.partition("+")[0] in VLLM_VERSIONS


class Generator:
    """Synchronous question-only vLLM client. base_url can end in /v1 or omit it."""

    timeout = 300.0  # Seconds without a response byte. A completion is silent while it queues.

    def __init__(self, base_url: str, model: str, tier: str):
        if tier not in MODEL_REVISIONS or not model:
            raise ValueError("a model name and tier gate or specialist are required")
        root = base_url.rstrip("/").removesuffix("/v1")
        url = urlsplit(root)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("base URL must be a trusted http(s) endpoint without credentials, query, or fragment")
        self.base_url, self.model, self.tier = root, model, tier
        self._opener = build_opener(ProxyHandler({}), _NoRedirect())
        self._headers = {"Content-Type": "application/json"}
        if key := os.environ.get("VLLM_API_KEY"):
            self._headers["Authorization"] = f"Bearer {key}"

    def _json(self, endpoint: str, body: dict | None = None) -> dict:
        encoded = json.dumps(body, allow_nan=False).encode() if body is not None else None
        request = Request(self.base_url + endpoint, data=encoded, headers=self._headers)
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                data = json.load(response)
                if not isinstance(data, dict):
                    raise ValueError
                return data
        except HTTPError as err:
            raise ProtocolError(f"vLLM {endpoint} returned HTTP {err.code}") from None
        except (URLError, OSError, ValueError):
            raise ProtocolError(f"vLLM {endpoint} connection or JSON response failed") from None

    def check_server(self) -> str:
        # Checking readiness never sends benchmark questions.
        version = self._json("/version").get("version")
        if not isinstance(version, str) or not supported_vllm(version):
            raise ProtocolError(f"collection supports vLLM releases {', '.join(VLLM_VERSIONS)}")
        models = self._json("/v1/models").get("data", [])
        if not isinstance(models, list) or not any(isinstance(model, dict) and model.get("id") == self.model for model in models):
            raise ProtocolError("requested served model name was not advertised")
        return version

    def probe(self) -> None:
        """Check default decoding and force both boundaries on synthetic input only."""
        cap = CAPS[0] if self.tier == "specialist" else None
        question = "What is 2 plus 3?"
        outcome = self.generate(question, cap)
        if outcome["answer"] != "5":
            raise ProtocolError("default decoding did not return the expected synthetic numerical final")
        if self.tier == "specialist":
            # A strong bias towards Qwen's digit '1' prevents natural termination.
            # The total cap is deliberately loose to exercise the independent limits.
            body = _request(question, self.model, self.tier, cap)
            body.update(thinking_token_budget=1, max_tokens=128, logit_bias={"16": 100, str(THINK_END): -100, str(EOS): -100})
            response = self._json("/v1/completions", body)
            limits = _decode(response, body, self.tier, 0.0)
            if (not limits["reasoning_closed"] or limits["reasoning_tokens"] != 1
                    or limits["final_tokens"] != FINAL_TOKENS or response["choices"][0]["token_ids"][-1] != EOS):
                raise ProtocolError("synthetic probe did not verify both independent token budgets")

    def generate(self, question: str, cap: int | None = None) -> dict:
        body = _request(question, self.model, self.tier, cap)
        start = perf_counter()
        response = self._json("/v1/completions", body)
        return _decode(response, body, self.tier, perf_counter() - start)


def _boundary_logits(tier: str, output_ids: list[int], logits):
    """Prevent a second reasoning block and leave at most 32 final tokens incl. EOS."""
    logits[THINK_START] = -math.inf
    end = output_ids.index(THINK_END) if THINK_END in output_ids else -1
    if tier == "gate" or end >= 0:
        logits[THINK_END] = -math.inf
    if tier == "specialist" and end >= 0 and len(output_ids) - end >= FINAL_TOKENS:
        logits.fill_(-math.inf)
        logits[EOS] = 0
    return logits


def __getattr__(name: str):
    # vLLM loads this class by FQCN in its worker; regular clients need no torch/vLLM.
    if name != "BoundaryLogitsProcessor":
        raise AttributeError(name)
    from functools import partial

    from vllm.v1.sample.logits_processor import AdapterLogitsProcessor  # type: ignore[import-not-found]

    class BoundaryLogitsProcessor(AdapterLogitsProcessor):
        def is_argmax_invariant(self):
            return False

        @classmethod
        def validate_params(cls, sampling_params):
            tier = (sampling_params.extra_args or {}).get(TIER_ARG)
            if tier is not None and tier not in MODEL_REVISIONS:
                raise ValueError("triage_tier must be gate or specialist")

        def new_req_logits_processor(self, params):
            tier = (params.extra_args or {}).get(TIER_ARG)
            return partial(_boundary_logits, tier) if tier is not None else None

    BoundaryLogitsProcessor.__qualname__ = name
    globals()[name] = BoundaryLogitsProcessor
    return BoundaryLogitsProcessor
