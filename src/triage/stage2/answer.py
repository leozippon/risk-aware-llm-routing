"""Stage 2 answer format: a forced opening tag, a strict parser and exact grading.

Every visit ends with a final answer that the engine opens itself. Right after the
reasoning block closes (or at once at cap 0) the logits processor forces OPEN, the
model writes the answer, and the first CLOSE makes the processor force EOS. The
parser reads only the text between OPEN and the first CLOSE.

The forced tag opening stops before its final ">". The Qwen3 tokenizer merges ">"
with the next character (">A" for every option letter, ">-", ">\\", ">$"), so a
forced lone ">" would leave the model no natural token for the answer's first
character. The model writes the merged token itself, and the parser requires the ">".
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
import re

from ..stage1.judge import score_code
from ..stage1.panel import parse_math_answer

DOMAINS = ("math", "mc", "code")
INSTRUCTIONS = {
    "math": "Solve the problem. End your response with the final answer alone on the last line as <answer>N</answer>, "
            "where N is one number: an integer, a decimal or a fraction such as 3/4, with no units or words.",
    "mc": "Answer the multiple-choice question. End your response with the letter of the correct option alone "
          "on the last line as <answer>X</answer>.",
    "code": "Solve the programming problem with a Python 3 program that reads standard input and writes standard "
            "output. End your response with the complete program in one ```python fenced block and write nothing after it.",
}
OPEN = {"math": "<answer", "mc": "<answer", "code": "```python\n"}
CLOSE = {"math": "</answer>", "mc": "</answer>", "code": "\n```"}
# Tokens after the reasoning end, counting the forced opening, the answer, its close and EOS.
ANSWER_TOKENS = {"math": 64, "mc": 64, "code": 1024}
PARSE_STATUSES = ("valid", "invalid", "unclosed")

_BOXED = re.compile(r"\\boxed\s*\{(.*)\}", re.S)
_LETTER = re.compile(r"\(?([A-J])\)?\.?")


def cue(domain: str, cap: int) -> str:
    """The forced text: after a closed reasoning block Qwen3 writes a blank line first."""
    return OPEN[domain] if cap == 0 else "\n\n" + OPEN[domain]


def closed(domain: str, content: str) -> bool:
    """Whether the answer written after the forced opening already holds its close."""
    return CLOSE[domain] in OPEN[domain][-1] + content


def parse(domain: str, content: str) -> tuple[str, str | None]:
    """Return (status, answer) for the text written after the forced opening.

    The answer is the text before the first CLOSE. Only whitespace may follow it.
    Math and multiple choice answers start with the ">" that ends the opening tag.
    Math accepts one rational literal, optionally inside one \\boxed{}. Multiple
    choice accepts one letter A to J. Code accepts any nonempty program text.
    """
    text = OPEN[domain][-1] + content
    end = text.find(CLOSE[domain])
    if end < 0:
        return "unclosed", None
    body, rest = text[1:end], text[end + len(CLOSE[domain]):]
    if rest.strip():
        return "invalid", None
    if domain == "code":
        return ("valid", body) if body.strip() else ("invalid", None)
    if not body.startswith(">"):
        return "invalid", None
    body = body[1:].strip()
    if domain == "mc":
        letter = _LETTER.fullmatch(body)
        return ("valid", letter[1]) if letter else ("invalid", None)
    if (boxed := _BOXED.fullmatch(body)) is not None:
        body = boxed[1]
    value = parse_math_answer(body)
    return ("valid", str(value)) if value is not None else ("invalid", None)


def grade(domain: str, status: str, answer: str | None, label: Mapping, judge_dir: Path | str) -> dict:
    """Grade one parsed answer. Unparsed answers are wrong and code is never run for them."""
    if status != "valid":
        return {"correct": False, "grade": "unparsed"}
    if domain == "math":
        correct = Fraction(answer) == Fraction(label["answer"])
    elif domain == "mc":
        correct = answer == label["answer"]
    else:
        result = score_code(answer, label["cases"], judge_dir)
        if not result.scored:
            raise RuntimeError(f"code judge could not score a program: {result.diagnostic}: {result.detail}")
        return {"correct": result.correct, "grade": result.diagnostic, "passed_tests": result.passed_tests}
    return {"correct": correct, "grade": "exact"}
