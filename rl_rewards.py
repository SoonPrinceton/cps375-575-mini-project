"""Rewards for the three task formats written by prepare_rl_data.py."""

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
from functools import cache, partial
from pathlib import Path
from types import ModuleType
from urllib.request import urlopen

from inspect_evals.math.utils import extract_answer
from langdetect.lang_detect_exception import LangDetectException
from math_verify import parse, verify

from prepare_data import extract_python_code


LOGGER = logging.getLogger(__name__)
IF_REVISION = "aac3b8f19a81fe95aada455d9c01145bf709cd39"
IF_SHA256 = "9a0912f3475ce3b48b82b017bebb6f31bad443a2699e4277d7739bffe1f16f19"
IF_URL = (
    f"https://raw.githubusercontent.com/allenai/open-instruct/{IF_REVISION}"
    "/open_instruct/if_functions.py"
)

CODE_RUNNER = """\
import contextlib
import json
import sys

source, tests, marker = json.load(sys.stdin)
with open("/dev/null", "w") as sink:
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        namespace = {"__name__": "__candidate__"}
        try:
            exec(compile(source, "<candidate>", "exec"), namespace)
            for test in tests:
                exec(compile(test, "<test>", "exec"), namespace)
        except BaseException:
            raise SystemExit(1)
print(marker)
"""


def load_if_verifiers(path=None):
    """Load the pinned, standalone Ai2 IF verifier without the training stack."""
    if path is None:
        with urlopen(IF_URL, timeout=20) as response:
            source = response.read(100_000)
    else:
        source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != IF_SHA256:
        raise ValueError("Ai2 IF verifier failed its SHA-256 check")
    module = ModuleType("ai2_if_functions")
    exec(compile(source, IF_URL, "exec"), module.__dict__)
    return module.IF_FUNCTIONS_MAP


def score_if(verifier, parameters, answer):
    if not answer:
        return 0.0
    try:
        return float(verifier(answer, **parameters))
    except LangDetectException:
        # Empty or very short completions can have no detectable language.
        return 0.0


@cache
def parse_math(expression):
    return parse(f"${expression.strip().strip('$')}$", fallback_mode="no_fallback")


def score_math(gold, answer):
    extracted = extract_answer(answer)
    if not extracted:
        return 0.0
    # The gold expression is cached, but completions need not accumulate in the cache.
    predicted = parse(f"${extracted.strip().strip('$')}$", fallback_mode="no_fallback")
    return float(bool(predicted) and verify(gold, predicted))


@cache
def docker_executable():
    executable = shutil.which("docker")
    if executable:
        return executable

    for candidate in (
        Path.home() / ".docker/bin/docker",
        Path("/Applications/Docker.app/Contents/Resources/bin/docker"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError("Docker CLI was not found. Install and start Docker Desktop.")


def run_docker(*args, **kwargs):
    docker = Path(docker_executable())
    # Docker launches credential helpers by name, even when its own path is absolute.
    env = os.environ.copy()
    cli_dirs = dict.fromkeys((str(docker.parent), str(docker.resolve().parent)))
    env["PATH"] = os.pathsep.join((*cli_dirs, env.get("PATH", os.defpath)))
    return subprocess.run([str(docker), *args], env=env, **kwargs)


def check_code_image(image):
    result = run_docker(
        "image", "inspect", image,
        capture_output=True, text=True, timeout=20, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Docker cannot use image {image!r}: {result.stderr.strip()}")


def score_code(tests, image, answer):
    if not answer:
        return 0.0
    code = max(extract_python_code(answer), key=len)
    for attempt in range(2):
        marker = secrets.token_hex(16)
        name = f"cps575-rl-{marker}"
        try:
            result = run_docker(
                "run", "--rm", "--init", "--interactive", "--pull=never", "--name", name,
                "--network=none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m",
                "--memory=256m", "--cpus=1", "--pids-limit=32", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "--user=65534:65534", "--log-driver=none",
                image, "timeout", "--signal=KILL", "10s", "python", "-IBc", CODE_RUNNER,
                input=json.dumps((code, tests, marker)), capture_output=True, text=True,
                timeout=25, check=False,
            )
        except subprocess.TimeoutExpired as error:
            try:
                run_docker("rm", "--force", name, capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                LOGGER.warning("Docker cleanup failed for container %s: %s", name, cleanup_error)
            if attempt == 1:
                raise RuntimeError(
                    "Docker stopped responding during code grading after a retry. "
                    "Check Docker Desktop and resume from the latest RL checkpoint."
                ) from error
            LOGGER.warning("Docker did not return a result for %s; retrying code grading", name)
            continue

        if result.returncode in (125, 126, 127):
            raise RuntimeError(f"Docker could not run the code verifier: {result.stderr.strip()}")
        return float(result.returncode == 0 and marker in result.stdout.splitlines())


def make_reward(row, if_verifiers, code_image):
    """Validate the training label once and return a scorer for its completions."""
    category = row["category"]
    truth = row["ground_truth"]
    if category == "math":
        parsed = parse_math(truth)
        if not parsed:
            raise ValueError("Unparseable Math-Verify ground truth")
        return partial(score_math, parsed)
    if category == "if":
        label = json.loads(truth)
        verifier = if_verifiers[label.pop("func_name")]
        parameters = {key: value for key, value in label.items() if value is not None}
        options = parameters.get("options")
        if isinstance(options, str):
            parameters["options"] = re.split(r"\s*(?:/|,|\bor\b)\s*", options)
        return partial(score_if, verifier, parameters)
    if category == "coding":
        tests = truth["unit_tests"]
        if not isinstance(tests, list) or not tests or not all(
            isinstance(test, str) and test.strip() for test in tests
        ):
            raise ValueError("Expected a nonempty list of Python unit tests")
        return partial(score_code, tests, code_image)
    raise ValueError(f"Unknown task category: {category}")
