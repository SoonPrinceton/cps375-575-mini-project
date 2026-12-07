"""Course-aligned, verifiable mathematical rewards for GRPO.

Only the final ANSWER field is graded after the course's thinking removal.
The course scorer supplies mathematical equivalence; a small additional guard
rejects explicit alternative scalar answers rather than matching one candidate.
No model or network calls are made by these reward functions.
"""

from fractions import Fraction
from functools import lru_cache
import re
from types import SimpleNamespace

from inspect_ai.scorer import CORRECT, Target
from inspect_evals.math.utils import extract_answer
from evaluation.math_scorer import math_answer_match
from evaluation.renderer_utils import strip_thinking

_COURSE_SCORER = math_answer_match()
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _unwrap(text: str) -> str:
    value = text.strip()
    for opening, closing in [(r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")]:
        if value.startswith(opening) and value.endswith(closing):
            value = value[len(opening): -len(closing)].strip()
    if value.startswith(r"\boxed{") and value.endswith("}"):
        value = value[7:-1].strip()
    return value


def _fraction(text: str) -> Fraction:
    value = _unwrap(text).replace(r"\,", "")
    # Accept thousands separators, but do not turn a list such as '1,2' into12.
    if "," in value:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
            raise ValueError("Not a single comma-formatted number")
        value = value.replace(",", "")
    value = re.sub(r"\\(?:d?frac|tfrac)\{(-?[\d.]+)\}\{(-?[\d.]+)\}", r"\1/\2", value)
    if not re.fullmatch(_NUMBER + r"(?:/" + _NUMBER + r")?", value):
        raise ValueError("Not an exact scalar literal")
    return Fraction(value)


@lru_cache(maxsize=8192)
def _scalar_gold(gold: str) -> bool:
    try:
        _fraction(gold)
        return True
    except (ValueError, ZeroDivisionError):
        pass
    # A symbolic numerical constant is scalar, while a tuple, interval or set
    # remains exempt from the alternatives guard.
    try:
        from math_verify import parse
        parsed = parse(f"${gold}$", parsing_timeout=1, fallback_mode="no_fallback")
        return len(parsed) == 1 and getattr(parsed[0], "is_number", False) is True
    except Exception:
        return False


def _ambiguous_scalar(answer: str, gold: str) -> bool:
    if not _scalar_gold(gold):
        return False
    value = _unwrap(answer)
    if re.search(r"\b(?:or|either|alternatively)(?=\W|\d|$)|\\(?:lor|vee)\b", value, re.I):
        return True
    if re.search(r"\band(?=\W|\d|$)[\s{}$]*[+-]?(?:\d|\\(?:frac|sqrt|boxed))", value, re.I):
        return True
    if re.search(r";\s*[+-]?(?:\d|\\(?:frac|sqrt|boxed))|\bANSWER\s*:", value, re.I):
        return True
    # Remove genuine thousands grouping before checking list-like answers.
    value = re.sub(r"(?<!\d)[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)", lambda m: m.group(0).replace(",", ""), value)
    # Scalar targets cannot be answered by a comma-separated tuple or set.
    if "," in value:
        depth = 0
        for ch in value:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                return True
    return False


async def course_correctness(text: str, gold: str) -> float:
    """Return0/1 using course equivalence and a scalar-alternative guard.

This uses precisely the course final-answer extraction, so 'Final Answer:'
and harmless units/LaTeX forms are accepted when the official scorer accepts
them. It never searches the reasoning for a matching number. The additional
guard deliberately rejects explicitly conflicting candidate scalar answers.
    """
    clean = strip_thinking(text)
    answer = extract_answer(clean)
    if not answer or _ambiguous_scalar(answer, gold):
        return 0.0
    try:
        if _fraction(answer) == _fraction(gold):
            return 1.0
    except (ValueError, ZeroDivisionError):
        pass
    state = SimpleNamespace(output=SimpleNamespace(completion=clean))
    score = await _COURSE_SCORER(state, Target(gold))
    return float(score.value == CORRECT)
