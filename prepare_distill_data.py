r"""Generate verified, train_sft.py-compatible distillation targets on Tinker.

    python prepare_distill_data.py \
        --checkpoint-path tinker://.../sampler_weights/... --output-dir data/distill

Ai2 IFEvalG setup from the repository root:

    git clone --depth 1 --filter=blob:none --sparse https://github.com/allenai/open-instruct.git data/distill_dependencies/open-instruct
    git -C data/distill_dependencies/open-instruct sparse-checkout set open_instruct/IFEvalG
    python -m pip install --target data/distill_dependencies/python absl-py immutabledict nltk
    PYTHONPATH=data/distill_dependencies/python python -m nltk.downloader -d data/distill_dependencies/nltk_data punkt_tab

An existing checkout on PYTHONPATH and installed dependencies also work.
Coding needs a local Docker image with Python and timeout (python:3.11-slim
by default). Pull the image before running. Use --limit 5 for a small run.
With the same arguments, rerun to continue from the locally recorded attempts.
Use --math-limit, --if-limit, and --coding-limit to set the initial prompt
pool sizes individually. Each uses --limit when omitted.
Use --coding-total 15000 with an existing output directory to increase its
coding prompt pool to 15,000 and verify the newly added prompts.

    python prepare_distill_data.py --coding-reasoning-from data/distill \
        --output-dir data/distill_coding_reasoning

This rewrites verified coding targets with teacher reasoning in a separate
output directory and copies the source run's math and IF targets into the export.
"""

import argparse
import ast
import asyncio
import builtins
import fcntl
import hashlib
import json
import logging
import random
import re
import sqlite3
import subprocess
import sys
import unicodedata
from collections import Counter
from contextlib import closing
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import tinker
from datasets import load_dataset
from dotenv import load_dotenv
from langdetect import LangDetectException
from math_verify import parse, verify
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tqdm import tqdm

from evaluation.eval_all import MAX_TOKENS
from evaluation.renderer_utils import strip_thinking
from prepare_data import extract_python_code, write_json

BASE_MODEL = "Qwen/Qwen3.5-9B-Base"
TEACHER = "Qwen/Qwen3.5-9B"
CHECKPOINT_RENDERER = "role_colon"
TEACHER_RENDERER = "qwen3_5_disable_thinking"
TEACHER_ATTEMPTS = 4
CODING_REASONING_PROMPT = """You are an expert Python programmer. Solve the given programming problem accurately.

Before writing the code, provide a concise reasoning paragraph of approximately 50–150 words. Focus on:

- The exact task requirements and important constraints.
- The key algorithm or implementation strategy.
- Potential edge cases and common implementation mistakes.
- A brief verification of the logic.

Avoid lengthy explanations, unnecessary background, and alternative solutions.

Then provide the complete, executable Python solution in a single fenced Python code block. Preserve the required function signature and return type."""
LOGGER = logging.getLogger(__name__)
VERIFIER_DEPENDENCIES = Path(__file__).resolve().parent / "data" / "distill_dependencies"
SOURCES = {
    "math": ("jeggers/competition_math", "original"),
    "if": ("allenai/IF_multi_constraints_upto5", None),
    "coding": ("nvidia/OpenCodeInstruct", "train"),
}
LIMITS = {"math": MAX_TOKENS["math500"], "if": MAX_TOKENS["ifeval"], "coding": MAX_TOKENS["mbpp"]}
MATH_SUFFIX = "\n\nEnd your response with a line of the form ANSWER: <final answer>."
# These source solutions conclude that all the numbers are composite, but
# the box in each source solution is empty. Match the full problem by hash.
MISSING_MATH_ANSWERS = {
    "6bf518e40168794fbba95ee91ea9d554d1df9d1e01976b708d82702736b488c7": "0",
    "debc1683173552965f459a0842c34b946893bc89d68e686bc97eca8e04a94c2a": "0",
}
FUNCTION_DEFINITION = re.compile(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(")
FUNCTION_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
CODE_RUNNER = """
import contextlib
import json
import sys

source, tests, marker = json.load(sys.stdin)
namespace = {"__name__": "__candidate__"}
with open("/dev/null", "w") as sink:
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        try:
            exec(compile(source, "<candidate>", "exec", optimize=0), namespace)
            for test in tests:
                exec(compile(test, "<test>", "exec", optimize=0), namespace)
        except BaseException:
            raise SystemExit(1)
print(marker)
"""


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def benchmark_exclusions():
    """Load public benchmarks solely for excluding their prompts and MBPP functions."""
    if_prompts = [normalized(row["prompt"]) for row in load_dataset("google/IFEval", split="train")]
    math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    prompts = set(if_prompts)
    prompts.update(normalized(row["problem"]) for row in math)
    mbpp_functions = set()
    for config, field in (("full", "text"), ("sanitized", "prompt")):
        for split in load_dataset("google-research-datasets/mbpp", config).values():
            for row in split:
                prompts.add(normalized(row[field]))
                mbpp_functions.update(FUNCTION_DEFINITION.findall(row["code"]))
    mbpp_functions.difference_update(dir(builtins))
    return prompts, re.compile("|".join(map(re.escape, if_prompts))), mbpp_functions


def load_if_registry():
    """Load the checkout and dependencies from the project or Python environment."""
    for name in ("open-instruct", "python"):
        path = str(VERIFIER_DEPENDENCIES / name)
        if path not in sys.path and Path(path).is_dir():
            sys.path.append(path)

    import nltk
    from open_instruct.IFEvalG.instructions_registry import INSTRUCTION_DICT

    nltk_path = str(VERIFIER_DEPENDENCIES / "nltk_data")
    if nltk_path not in nltk.data.path and Path(nltk_path).is_dir():
        nltk.data.path.insert(0, nltk_path)
    nltk.word_tokenize("Check the sentence tokenizer.")
    return INSTRUCTION_DICT


def if_checkers(ground_truth, registry):
    """Construct the checkers used by Ai2's multi-constraint IFEvalVerifier."""
    label, = ast.literal_eval(ground_truth)
    if isinstance(label, str):
        label = json.loads(label)
    ids, kwargs = label["instruction_id"], label["kwargs"]
    if not 1 <= len(ids) <= 5:
        raise ValueError("Expected one to five IF constraints")
    checkers = []
    for key, arguments in zip(ids, kwargs, strict=True):
        checker = registry[key](key)
        checker.build_description(**{k: v for k, v in (arguments or {}).items() if v is not None})
        checkers.append(checker)
    return checkers


def math_reference(row):
    if row["extracted_solution"]:
        return row["extracted_solution"]
    bare_box = re.search(r"\\boxed\s+([^$\n]+)\$\.?\s*$", row["solution"])
    if bare_box:
        return bare_box[1].strip()
    return MISSING_MATH_ANSWERS.get(hashlib.sha256(row["problem"].encode()).hexdigest())


def training_rows(category, dataset, exclusions, registry, counts):
    prompts, if_prompts, mbpp_functions = exclusions
    for index, row in enumerate(dataset):
        counts["source_rows"] += 1
        if category == "math":
            identifier, prompt, truth = index, row["problem"], math_reference(row)
            if truth and not row["extracted_solution"]:
                counts["recovered_reference"] += 1
        elif category == "if":
            messages = row["messages"]
            if len(messages) != 1 or messages[0]["role"] != "user":
                counts["invalid_prompt"] += 1
                continue
            identifier, prompt, truth = row["key"], messages[0]["content"], row["ground_truth"]
        else:
            identifier, prompt, truth = row["id"], row["input"], row["unit_tests"]
            # The Hugging Face schema stores this fraction as a string.
            try:
                reference_score = float(row["average_test_score"])
            except (TypeError, ValueError):
                counts["invalid_reference_score"] += 1
                continue
            if reference_score != 1.0:
                counts["reference_failed_tests"] += 1
                continue

        if not prompt or not prompt.strip() or not truth or not truth.strip():
            counts["missing_prompt_or_label"] += 1
            continue
        clean = normalized(prompt)
        if (clean in prompts or (category == "if" and if_prompts.search(clean))
                or (category == "coding" and mbpp_functions.intersection(FUNCTION_CALL.findall(truth)))):
            counts["benchmark_overlap"] += 1
            continue

        try:
            if category == "math":
                prompt += MATH_SUFFIX
            elif category == "if":
                if_checkers(truth, registry)
            else:
                truth = json.loads(truth)
                if not isinstance(truth, list) or not truth or not all(
                    isinstance(test, str) and test.strip() for test in truth
                ):
                    raise ValueError("Expected a nonempty list of test strings")
        except (AttributeError, KeyError, SyntaxError, TypeError, ValueError):
            counts["invalid_label"] += 1
            continue

        counts["eligible"] += 1
        yield {"id": identifier, "category": category, "prompt": prompt, "truth": truth}


def reservoir_sample(rows, size, seed):
    """Sample without replacement from the supplied stream using bounded memory."""
    rng = random.Random(seed)
    sample = []
    for index, row in enumerate(rows):
        if index < size:
            sample.append(row)
        else:
            slot = rng.randrange(index + 1)
            if slot < size:
                sample[slot] = row
    rng.shuffle(sample)
    return sample


def unique_coding_rows(rows, existing, counts):
    ids = {row["id"] for row in existing}
    prompts = {normalized(row["prompt"]) for row in existing}
    for row in rows:
        prompt = normalized(row["prompt"])
        if row["id"] in ids or prompt in prompts:
            counts["duplicate_coding_prompt"] += 1
            continue
        ids.add(row["id"])
        prompts.add(prompt)
        yield row


def sample_task(category, args, limit, exclusions, registry, existing=None):
    repo, config = SOURCES[category]
    print(f"Reading {repo} train split", flush=True)
    kwargs = {}
    if category == "coding":
        kwargs["columns"] = ["id", "input", "unit_tests", "average_test_score"]
    dataset = load_dataset(repo, config, split="train", streaming=True, **kwargs)
    counts = Counter()
    rows = training_rows(category, islice(dataset, args.scan_limit), exclusions, registry, counts)
    if existing is not None:
        rows = unique_coding_rows(rows, existing, counts)
    sample = reservoir_sample(rows, limit, args.seed)
    reached_scan_limit = counts["source_rows"] == args.scan_limit
    if len(sample) < limit and (category != "math" or reached_scan_limit or not sample):
        eligible = counts["eligible"] - counts["duplicate_coding_prompt"]
        message = (f"{repo}: found {eligible:,} eligible rows after scanning "
                   f"{counts['source_rows']:,} for {limit:,} requested")
        if reached_scan_limit:
            message += ". Increase --scan-limit or lower the requested number of prompts"
        rejected = ", ".join(
            f"{reason}={count:,}" for reason, count in counts.items()
            if reason not in {"source_rows", "eligible"}
        )
        raise ValueError(f"{message}. Filter counts: {rejected or 'none'}")
    print(f"{category}: selected {len(sample):,} from {counts['source_rows']:,}", flush=True)
    return sample, {"source": repo, "config": config, "split": "train",
                    "selected": len(sample), "filter_counts": dict(counts)}


def prepare_rows(args, registry):
    exclusions = benchmark_exclusions()
    selected, summary = [], {}
    for category in SOURCES:
        sample, summary[category] = sample_task(category, args, args.task_limits[category], exclusions, registry)
        selected.extend(sample)
    return selected, summary


def extend_coding(db, args, registry, summary):
    query = "SELECT row FROM examples WHERE json_extract(row, '$.category') = 'coding'"
    existing = [json.loads(raw) for (raw,) in db.execute(query)]
    additional = args.coding_total - len(existing)
    if additional <= 0:
        print(f"Existing coding pool of {len(existing):,} already meets --coding-total", flush=True)
        return
    check_code_image(args.code_image)
    rows, batch = sample_task("coding", args, additional, benchmark_exclusions(), registry, existing)
    coding = summary["coding"]
    coding["selected"] = len(existing) + len(rows)
    coding.setdefault("extensions", []).append({
        "added": len(rows), "scan_limit": args.scan_limit, "filter_counts": batch["filter_counts"],
    })
    with db:
        db.executemany("INSERT INTO examples (row) VALUES (?)",
                       ((json.dumps(row, ensure_ascii=False),) for row in rows))
        db.execute("UPDATE run SET summary = ?", (json.dumps(summary),))
    print(f"Added {len(rows):,} coding prompts to the saved pool ({coding['selected']:,} total)", flush=True)


def load_reasoning_rows(source_dir):
    database = source_dir / "progress.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as source:
        settings, = source.execute("SELECT settings FROM run").fetchone()
        query = ("SELECT row FROM examples "
                 "WHERE json_extract(row, '$.category') = 'coding' AND target IS NOT NULL ORDER BY id")
        rows = [json.loads(raw) for (raw,) in source.execute(query)]
    if not rows:
        raise ValueError(f"No previously verified coding targets in {database}")
    summary = {"coding": {"selected": len(rows), "source_checkpoint": json.loads(settings)["checkpoint_path"]}}
    print(f"Loaded {len(rows):,} previously verified coding prompts", flush=True)
    return rows, summary


def math_checker(truth):
    gold_text = truth.strip().strip("$").strip()
    gold = parse(f"${gold_text}$", fallback_mode="no_fallback")

    def check(answer):
        match = re.fullmatch(r"ANSWER:\s*(.+)", answer.splitlines()[-1].strip(), re.IGNORECASE)
        if not match:
            return False
        predicted_text = match[1].strip().strip("$").strip()
        if predicted_text == gold_text:
            return True
        predicted = parse(f"${predicted_text}$", fallback_mode="no_fallback")
        return bool(gold and predicted and verify(gold, predicted))

    return check


def check_if(checkers, answer):
    try:
        return all(checker.check_following(answer) for checker in checkers)
    except LangDetectException:
        return False


def check_code_image(image):
    try:
        subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL,
                       timeout=20, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Start Docker and make the code-verifier image {image!r} available") from exc


class DockerVerificationTimeout(RuntimeError):
    """Docker failed to return a verdict after retrying the same answer."""


def check_code(tests, image, answer):
    code = max(extract_python_code(answer), key=len)
    for docker_timeout in (30, 60):
        marker = uuid4().hex
        name = f"cps575-distill-{marker}"
        try:
            result = subprocess.run(
                ["docker", "run", "--rm", "--init", "-i", "--pull=never", "--name", name,
                 "--network=none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m",
                 "--memory=256m", "--cpus=1", "--pids-limit=32", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--user=65534:65534", "--log-driver=none",
                 image, "timeout", "--signal=KILL", "10s", "python", "-IBc", CODE_RUNNER],
                input=json.dumps((code, tests, marker)), text=True, capture_output=True,
                timeout=docker_timeout, check=False,
            )
            break
        except subprocess.TimeoutExpired as exc:
            try:
                subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired) as cleanup_error:
                LOGGER.warning("Could not clean up timed-out Docker container %s: %s", name, cleanup_error)
            if docker_timeout == 60:
                raise DockerVerificationTimeout(f"Docker timed out twice while grading {name}") from exc
            LOGGER.warning("Docker timed out while grading %s. Retrying the same answer.", name)
    if result.returncode in (125, 126, 127):
        raise RuntimeError(f"Docker verifier failed: {result.stderr.strip()}")
    return result.returncode == 0 and marker in result.stdout.splitlines()


def has_reasoned_code(answer):
    parts = answer.split("```")
    if len(parts) != 3 or not parts[0].endswith("\n") or parts[2].strip():
        return False
    paragraph = parts[0].strip()
    language, _, code = parts[1].partition("\n")
    return (
        50 <= len(paragraph.split()) <= 150
        and not re.search(r"\n\s*\n", paragraph)
        and language.rstrip() == "python"
        and bool(code.strip())
        and code.endswith("\n")
    )


async def sample_answer(client, renderer, messages, limit, temperature):
    sample = (await client.sample(
        prompt=renderer.build_generation_prompt(messages),
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=limit, temperature=temperature, top_p=1.0,
            stop=renderer.get_stop_sequences(),
        ),
    )).sequences[0]
    if sample.stop_reason == "length" or len(sample.tokens) > limit:
        return ""
    message, _ = renderer.parse_response(sample.tokens)
    return strip_thinking(renderers.get_text_content(message)).strip()


async def solve(row, attempts, pending_answer, models, registry, code_image, code_slots, db, row_id,
                teacher_instruction=None):
    category, truth = row["category"], row["truth"]
    messages = [{"role": "user", "content": row["prompt"]}]
    limit = LIMITS[category]
    checkpoint_tokenizer = models[0][1].tokenizer
    if category == "math":
        check = math_checker(truth)
    elif category == "if":
        check = partial(check_if, if_checkers(truth, registry))
    else:
        check = partial(check_code, truth, code_image)

    for attempt in range(attempts, 1 + TEACHER_ATTEMPTS):
        if pending_answer is None:
            client, renderer, temperature = models[int(attempt > 0)]
            sample_messages = messages
            if attempt > 0 and teacher_instruction:
                sample_messages = [{"role": "user", "content": f"{teacher_instruction}\n\n{row['prompt']}"}]
            answer = await sample_answer(client, renderer, sample_messages, limit, temperature)
            with db:
                db.execute("UPDATE examples SET pending_answer = ? WHERE id = ?", (answer, row_id))
        else:
            answer = pending_answer
        correct = False
        within_limit = answer and len(checkpoint_tokenizer.encode(answer, add_special_tokens=False)) <= limit
        if within_limit and (not teacher_instruction or attempt == 0 or has_reasoned_code(answer)):
            if category == "coding":
                async with code_slots:
                    correct = await asyncio.to_thread(check, answer)
            else:
                correct = check(answer)
        target = None
        if correct and attempt > 0:
            target = json.dumps({"messages": messages + [{"role": "assistant", "content": answer}],
                                 "id": row["id"], "category": category, "answer_source": TEACHER,
                                 "teacher_attempt": attempt}, ensure_ascii=False)
        with db:
            db.execute("UPDATE examples SET attempts = ?, checkpoint_passed = ?, target = ?, "
                       "pending_answer = NULL WHERE id = ?",
                       (attempt + 1, int(attempt == 0 and correct), target, row_id))
        pending_answer = None
        if correct:
            return


async def generate(db, args, registry):
    query = ("SELECT id, row, attempts, pending_answer FROM examples "
             "WHERE checkpoint_passed = 0 AND target IS NULL AND attempts < ? ORDER BY id")
    pending = db.execute(query, (1 + TEACHER_ATTEMPTS,)).fetchall()
    if not pending:
        return
    using_code = any(json.loads(row)["category"] == "coding" for _, row, _, _ in pending)
    if using_code:
        check_code_image(args.code_image)

    service = tinker.ServiceClient()
    checkpoint = None
    teacher_instruction = None
    if args.coding_reasoning_from:
        teacher_instruction = CODING_REASONING_PROMPT
    else:
        checkpoint = await service.create_sampling_client(model_path=args.checkpoint_path)
    teacher = await service.create_sampling_client(base_model=TEACHER)
    models = (
        (checkpoint, renderers.get_renderer(CHECKPOINT_RENDERER, get_tokenizer(BASE_MODEL)), 0.0),
        (teacher, renderers.get_renderer(TEACHER_RENDERER, get_tokenizer(TEACHER)), args.teacher_temperature),
    )
    code_slots = asyncio.Semaphore(min(4, args.concurrency))
    total, = db.execute("SELECT count(*) FROM examples").fetchone()
    with tqdm(total=total, initial=total - len(pending), desc="Verify distillation targets", unit="prompt") as progress:
        async def verify_one(entry):
            row_id, raw, attempts, pending_answer = entry
            row = json.loads(raw)
            try:
                await solve(row, attempts, pending_answer, models, registry, args.code_image, code_slots, db, row_id,
                            teacher_instruction=teacher_instruction)
            except DockerVerificationTimeout as exc:
                LOGGER.warning("Saved answer for coding prompt %s for later verification. %s", row["id"], exc)
                return row_id
            progress.update()
            return None

        async def verify_batch(entries):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(verify_one(entry)) for entry in entries]
            return [task.result() for task in tasks if task.result() is not None]

        deferred = []
        for start in range(0, len(pending), args.concurrency):
            batch = pending[start:start + args.concurrency]
            timed_out = await verify_batch(batch)
            deferred.extend(timed_out)
            if len(batch) > 1 and len(timed_out) == len(batch):
                raise RuntimeError(
                    "Docker timed out for every prompt in a batch. Check Docker and rerun to resume saved work."
                )

        if deferred:
            LOGGER.info("Rechecking %s deferred coding prompts", len(deferred))
            # Read the latest attempt and answer, since either may have changed in the first pass.
            retry_entry = "SELECT id, row, attempts, pending_answer FROM examples WHERE id = ?"
            unresolved = 0
            for start in range(0, len(deferred), args.concurrency):
                entries = [db.execute(retry_entry, (row_id,)).fetchone()
                           for row_id in deferred[start:start + args.concurrency]]
                unresolved += len(await verify_batch(entries))
            if unresolved:
                raise RuntimeError(
                    f"{unresolved:,} coding prompts still await Docker verification. "
                    "Their answers are saved. Check Docker and rerun to resume."
                )


def run(args, registry):
    settings = {
        "checkpoint_path": args.checkpoint_path, "seed": args.seed, "requested_per_task": args.task_limits,
        "scan_limit": args.scan_limit,
        "checkpoint_renderer": CHECKPOINT_RENDERER, "teacher": TEACHER, "teacher_renderer": TEACHER_RENDERER,
        "checkpoint_attempts": 1, "checkpoint_temperature": 0.0, "teacher_attempts": TEACHER_ATTEMPTS,
        "teacher_temperature": args.teacher_temperature, "max_output_tokens": LIMITS, "code_image": args.code_image,
    }
    if args.coding_reasoning_from:
        settings.update({
            "coding_reasoning_from": str(args.coding_reasoning_from),
            "teacher_instruction": CODING_REASONING_PROMPT,
            "checkpoint_attempts": 0,
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(args.output_dir / "progress.sqlite3")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS run (settings TEXT, summary TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS examples ("
                       "id INTEGER PRIMARY KEY, row TEXT, attempts INTEGER DEFAULT 0, "
                       "checkpoint_passed INTEGER DEFAULT 0, target TEXT, pending_answer TEXT)")
            if not any(column[1] == "pending_answer" for column in db.execute("PRAGMA table_info(examples)")):
                db.execute("ALTER TABLE examples ADD COLUMN pending_answer TEXT")
            previous = db.execute("SELECT settings, summary FROM run").fetchone()
            if previous:
                saved_settings = json.loads(previous[0])
                # Older runs already recorded their prompt pool with the earlier scanning behavior.
                resume_settings = {"scan_limit": args.scan_limit, **saved_settings}
                resume_settings.pop("coding_scan_limit", None)
                saved_limits = resume_settings.get("requested_per_task")
                if isinstance(saved_limits, int):
                    resume_settings["requested_per_task"] = dict.fromkeys(SOURCES, saved_limits)
                if args.coding_total is not None:
                    # The requested scan limit applies to the new coding batch.
                    resume_settings["scan_limit"] = args.scan_limit
                if resume_settings != settings:
                    raise ValueError("Run settings differ from the existing output directory")
                settings = saved_settings
                summary = json.loads(previous[1])
                if args.coding_total is not None:
                    extend_coding(db, args, registry, summary)
            else:
                if args.coding_total is not None:
                    raise ValueError("--coding-total requires an existing saved run in --output-dir")
                check_code_image(args.code_image)
                if args.coding_reasoning_from:
                    rows, summary = load_reasoning_rows(args.coding_reasoning_from)
                    initial_attempts = 1  # The source run already established the checkpoint failure.
                else:
                    rows, summary = prepare_rows(args, registry)
                    initial_attempts = 0
                with db:
                    db.execute("INSERT INTO run VALUES (?, ?)", (json.dumps(settings), json.dumps(summary)))
                    db.executemany("INSERT INTO examples (row, attempts) VALUES (?, ?)",
                                   ((json.dumps(row, ensure_ascii=False), initial_attempts) for row in rows))

            asyncio.run(generate(db, args, registry))
            results = {category: Counter() for category in SOURCES}
            with TemporaryDirectory(dir=args.output_dir) as temp:
                output = Path(temp) / "distill.jsonl"
                with output.open("w", encoding="utf-8") as handle:
                    if args.coding_reasoning_from:
                        source_jsonl = args.coding_reasoning_from / "distill.jsonl"
                        with source_jsonl.open(encoding="utf-8") as source:
                            for line in source:
                                if not line.strip():
                                    continue
                                category = json.loads(line)["category"]
                                if category in ("math", "if"):
                                    handle.write(line.rstrip("\r\n") + "\n")
                                    results[category]["copied_from_source"] += 1
                    query = "SELECT row, attempts, checkpoint_passed, target FROM examples ORDER BY id"
                    for row, attempts, checkpoint_passed, raw_target in db.execute(query):
                        counts = results[json.loads(row)["category"]]
                        if args.coding_reasoning_from:
                            counts["reused_checkpoint_failures"] += 1
                        else:
                            counts["checkpoint_samples"] += int(attempts > 0)
                        counts["teacher_samples"] += max(0, attempts - 1)
                        if checkpoint_passed:
                            counts["checkpoint_passed"] += 1
                        elif raw_target is not None:
                            counts["accepted_teacher"] += 1
                            handle.write(raw_target + "\n")
                        else:
                            counts["no_verified_answer"] += 1
                manifest = Path(temp) / "manifest.json"
                write_json(manifest, {"settings": settings, "data": summary, "results": results})
                output.replace(args.output_dir / output.name)
                manifest.replace(args.output_dir / manifest.name)
    print(f"Wrote {args.output_dir / 'distill.jsonl'} and manifest.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-path", help="Tinker sampler checkpoint path for a regular distillation run")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coding-reasoning-from", type=Path, metavar="SOURCE_DIR",
                        help="Regenerate verified coding targets from an existing distillation run")
    parser.add_argument("--limit", type=int, default=7500,
                        help="Default prompt count for each task (default: %(default)s)")
    for category in SOURCES:
        parser.add_argument(f"--{category}-limit", type=int,
                            help=f"Initial {category} prompt count (defaults to --limit)")
    parser.add_argument("--scan-limit", type=int, default=50_000,
                        help="Maximum source rows to scan per task before filtering (default: %(default)s)")
    parser.add_argument("--coding-total", type=int,
                        help="Increase an existing run's coding prompt pool to this total, continuing saved work")
    parser.add_argument("--seed", type=int, default=42, help="Seed for dataset sampling")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--teacher-temperature", type=float, default=0.7)
    parser.add_argument("--code-image", default="python:3.11-slim")
    args = parser.parse_args()
    if args.coding_reasoning_from:
        if args.checkpoint_path or args.coding_total is not None:
            parser.error("--coding-reasoning-from uses the source run's checkpoint decisions and prompt pool")
        args.coding_reasoning_from = args.coding_reasoning_from.resolve()
        if args.output_dir.resolve() == args.coding_reasoning_from:
            parser.error("Choose a separate --output-dir for coding targets with reasoning")
        if not (args.coding_reasoning_from / "progress.sqlite3").is_file():
            parser.error("--coding-reasoning-from must contain a saved progress.sqlite3")
        if not (args.coding_reasoning_from / "distill.jsonl").is_file():
            parser.error("--coding-reasoning-from must contain an exported distill.jsonl")
    elif (not args.checkpoint_path or not args.checkpoint_path.startswith("tinker://")
          or "/sampler_weights/" not in args.checkpoint_path):
        parser.error("--checkpoint-path must point to Tinker sampler weights")
    if args.limit <= 0 or args.concurrency <= 0:
        parser.error("--limit and --concurrency must be positive")
    args.task_limits = {}
    for category in SOURCES:
        override = getattr(args, f"{category}_limit")
        task_limit = args.limit if override is None else override
        if task_limit <= 0:
            parser.error(f"--{category}-limit must be positive")
        args.task_limits[category] = task_limit
    if args.scan_limit < max(args.task_limits.values()):
        parser.error("--scan-limit must be at least the largest requested task limit")
    if args.coding_total is not None and args.coding_total <= 0:
        parser.error("--coding-total must be positive")
    if not 0 < args.teacher_temperature <= 2:
        parser.error("--teacher-temperature must be in (0, 2]")
    try:
        registry = {} if args.coding_reasoning_from else load_if_registry()
    except (ImportError, LookupError) as exc:
        detail = str(exc).strip() if isinstance(exc, ImportError) else "NLTK punkt_tab data are missing"
        parser.error(f"Could not load Ai2 IFEvalG ({detail}). See the Ai2 IFEvalG setup in --help.")
    load_dotenv()
    run(args, registry)


if __name__ == "__main__":
    main()
