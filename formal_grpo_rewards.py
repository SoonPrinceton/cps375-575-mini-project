"""Binary mathematical and instruction-following rewards for formal GRPO.

IF labels come from the training split of allenai/RLVR-IFeval. Its single
constraint is checked by the pinned, locally vendored Ai2 implementation.
No model, network, subprocess, or generated-code execution is performed.
"""

from collections.abc import Callable, Mapping
import copy
import hashlib
import inspect
import json
from pathlib import Path
import re
from types import ModuleType

from langdetect.lang_detect_exception import LangDetectException

from evaluation.renderer_utils import strip_thinking
from grpo_rewards import course_correctness


IF_REVISION = "aac3b8f19a81fe95aada455d9c01145bf709cd39"
IF_SHA256 = "9a0912f3475ce3b48b82b017bebb6f31bad443a2699e4277d7739bffe1f16f19"
DEFAULT_IF_FUNCTIONS = Path("vendor/ai2_if_functions.py")
_OPTIONS_SEPARATOR = re.compile(r"\s*(?:/|,|\bor\b)\s*")
_STRING_PARAMETERS = {
    "word", "letter", "language", "quantifier", "first_word",
    "postscript_marker", "section_splitter", "original_prompt", "end_phrase",
}
_STRING_LIST_PARAMETERS = {"keyword_list", "forbidden_words", "options"}


def load_if_functions(path: Path = DEFAULT_IF_FUNCTIONS) -> Mapping[str, Callable]:
    """Load only the reviewed official source after checking its exact digest.

    The pinned source contains json/regex/langdetect checks and a function
    registry. Recheck the bytes on every call; never download or fall back to
    an unverified import when the file is missing or different.
    """
    path = Path(path)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != IF_SHA256:
        raise ValueError("Ai2 IF verifier failed its pinned SHA-256 check")
    module = ModuleType("formal_grpo_ai2_if_functions")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    functions = module.__dict__.get("IF_FUNCTIONS_MAP")
    if (not isinstance(functions, dict) or not functions
            or any(not isinstance(name, str) or not callable(fn)
                   for name, fn in functions.items())):
        raise ValueError("Pinned IF verifier does not expose a valid function registry")
    return dict(functions)


def _validate_parameters(parameters: dict) -> None:
    """Validate the parameter vocabulary used by the pinned 25 verifiers."""
    for key, value in parameters.items():
        if key in _STRING_PARAMETERS:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"IF parameter {key!r} must be a nonempty string")
        elif key in _STRING_LIST_PARAMETERS:
            if (not isinstance(value, list) or not value
                    or any(not isinstance(item, str) or not item.strip() for item in value)):
                raise ValueError(f"IF parameter {key!r} must be a nonempty list of strings")
        elif key in {"N", "i"}:
            if type(value) is not int or value < (1 if key == "i" else 0):
                raise ValueError(f"IF parameter {key!r} must be a valid nonnegative count/index")
    if "letter" in parameters and len(parameters["letter"]) != 1:
        raise ValueError("IF letter must contain exactly one character")
    if ("quantifier" in parameters
            and parameters["quantifier"] not in {"at least", "around", "at most"}):
        raise ValueError("IF quantifier must be 'at least', 'around', or 'at most'")
    if "i" in parameters and "N" in parameters and parameters["i"] > parameters["N"]:
        raise ValueError("IF paragraph index must be between one and N")


def prepare_if_label(label, functions: Mapping[str, Callable]) -> tuple[Callable, dict]:
    """Validate a single-function label before any rollout is requested.

    Accept the raw JSON object or its JSON serialization. Drop optional null
    fields and normalize string choices exactly as the teammate RL verifier:
    split on slash, comma, or the lowercase word ``or``. Never mutate a source
    label, and never convert a malformed label into an ordinary zero reward.
    """
    if isinstance(label, str):
        try:
            label = json.loads(label)
        except (ValueError, TypeError) as exc:
            raise ValueError("IF label must be a JSON object") from exc
    if not isinstance(label, Mapping):
        raise ValueError("IF label must be a single-function object")
    name = label.get("func_name")
    if not isinstance(name, str) or not name or name not in functions:
        raise ValueError(f"Unknown or missing IF verifier: {name!r}")
    function = functions[name]
    if not callable(function):
        raise ValueError(f"IF verifier is not callable: {name!r}")
    parameters = copy.deepcopy({key: value for key, value in label.items()
                                if key != "func_name" and value is not None})
    if any(not isinstance(key, str) for key in parameters):
        raise ValueError("IF parameter names must be strings")
    if isinstance(parameters.get("options"), str):
        parameters["options"] = _OPTIONS_SEPARATOR.split(parameters["options"])
    try:
        inspect.signature(function).bind("", **parameters)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid arguments for IF verifier {name!r}: {exc}") from exc
    _validate_parameters(parameters)
    if name in {"verify_paragraph_count", "validate_paragraphs"} and parameters.get("N", 1) < 1:
        raise ValueError("IF paragraph count must be positive")
    return function, parameters


async def score_response(row: Mapping, text: str,
                         if_functions: Mapping[str, Callable]) -> float:
    """Score correctness, preserving raw IF prompts and excluding thinking.

    Math uses the existing course-equivalence reward. IF returns one only when
    its exact pinned checker passes on the answer outside thinking tags.
    Undetectable language earns zero; configuration/programming errors surface.
    """
    if not isinstance(text, str):
        raise ValueError("Completion must be text")
    task = row.get("task")
    if task in {"gsm", "math"}:
        gold = row.get("answer")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError("Mathematical rows need a nonempty string answer")
        return await course_correctness(text, gold)
    if task == "if":
        function, parameters = prepare_if_label(row.get("if_label"), if_functions)
        clean = strip_thinking(text)
        if not clean.strip():
            return 0.0
        try:
            return float(bool(function(clean, **parameters)))
        except LangDetectException:
            return 0.0
    raise ValueError(f"Unknown reward task: {task!r}")
