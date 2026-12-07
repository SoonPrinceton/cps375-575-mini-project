"""
Renderer check and answer-only grading shared by all evaluation scripts.

All evaluations use the role_colon renderer. Only the final answer is graded: <think>...</think> blocks are
removed before scoring, and a response whose thinking never closes (for example, cut off by the token limit)
is graded as an empty answer. Responses without think tags are graded exactly as generated.
"""

import re

from tinker_cookbook import renderers
from tinker_cookbook.eval.inspect_utils import InspectAPIFromTinkerSampling

ALLOWED_RENDERERS = ("role_colon",)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def resolve_renderer_name(renderer_name: str | None) -> str:
    """Return the renderer to use (default role_colon), rejecting anything outside the allowlist."""
    name = renderer_name or "role_colon"
    if name not in ALLOWED_RENDERERS:
        raise ValueError(f"Renderer {name!r} is not allowed. Only role_colon is allowed for this project.")
    return name


def strip_thinking(text: str) -> str:
    """Return only the answer part of a response.

    "<think>plan</think>\\n\\nHI"  -> "HI"
    "plan</think>\\n\\nHI"         -> "HI"   (thinking without an opening tag)
    "<think>plan, cut off..."      -> ""     (thinking never closed: no answer)
    "HI"                           -> "HI"   (no tags: unchanged)
    """
    if "<think>" not in text and "</think>" not in text:
        return text
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


class AnswerOnlyTinkerAPI(InspectAPIFromTinkerSampling):
    """Tinker-backed Inspect model that returns only the answer, with any thinking removed, for scoring."""

    def __init__(self, renderer_name: str, **kwargs):
        super().__init__(renderer_name=renderer_name, **kwargs)
        parse = self.renderer.parse_response

        # The parent's generate() turns sampled tokens into the graded text via renderer.parse_response,
        # so wrapping that one call applies the rule without copying generate().
        def parse_answer_only(tokens: list[int]):
            message, termination = parse(tokens)
            answer = strip_thinking(renderers.get_text_content(message))
            return renderers.Message(role="assistant", content=answer), termination

        self.renderer.parse_response = parse_answer_only
