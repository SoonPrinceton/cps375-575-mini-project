"""Write cleaned RL data with ground truth for scoring rollouts.

Math ground truth is a Math-Verify-compatible answer. Coding ground truth
contains NVIDIA's unit-test assertions. IF ground truth retains the JSON
string expected by Ai2 Open Instruct's IFEvalVerifierOld (ifeval_old).
"""

import argparse
import builtins
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.dataset as pads
from huggingface_hub import snapshot_download
from math_verify import parse

from prepare_data import CATEGORIES, dump_line, get_user_prompt, write_json


MATH_SOURCE = "jeggers/competition_math"
CODING_SOURCE = "nvidia/OpenCodeInstruct"
CODING_SAMPLE_SIZE = 50_000
CODING_SAMPLE_SEED = 42
CODING_TEST_SCORE = 1.0
IF_SOURCE = "allenai/RLVR-IFeval"
IFEVAL_BENCHMARK = "google/IFEval"
MATH_BENCHMARK = "HuggingFaceH4/MATH-500"
MBPP_BENCHMARK = "google-research-datasets/mbpp"
MATH_ANSWER_INSTRUCTION = "\n\nEnd your response with a line of the form ANSWER: <final answer>."
FUNCTION_DEFINITION = re.compile(r"(?m)^\s*def\s+([A-Za-z_]\w*)\s*\(")
FUNCTION_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
SHARD_NAME = re.compile(r"train-(\d+)-of-(\d+)\.parquet")


def download_files(source, pattern, revision=None):
    snapshot = Path(snapshot_download(
        repo_id=source, repo_type="dataset", allow_patterns=pattern,
        revision=revision,
    ))
    files = sorted(snapshot.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} files in {source}")
    print(f"{source}: {snapshot.name} ({len(files):,} files)", flush=True)
    return files


def train_parquet(source, pattern, revision):
    paths = download_files(source, pattern, revision)
    shards = [SHARD_NAME.fullmatch(path.name) for path in paths]
    if any(shard is None for shard in shards) or any(
        (int(shard[1]), int(shard[2])) != (index, len(paths))
        for index, shard in enumerate(shards)
    ):
        raise ValueError(f"Incomplete training shards for {source}")
    return pads.dataset(paths, format="parquet"), paths[0].parent.parent.name


def normalized_prompt(prompt):
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def benchmark_exclusions():
    """Use benchmarks only to identify examples to exclude from training."""
    if_prompts = set()
    prompts = set()
    for source, filename, field in (
        (IFEVAL_BENCHMARK, "ifeval_input_data.jsonl", "prompt"),
        (MATH_BENCHMARK, "test.jsonl", "problem"),
    ):
        path, = download_files(source, filename)
        with path.open(encoding="utf-8") as handle:
            examples = {normalized_prompt(json.loads(line)[field]) for line in handle if line.strip()}
        prompts.update(examples)
        if field == "prompt":
            if_prompts = examples

    # The project excludes MBPP examples. Match its reference function names
    # in addition to prompts, since coding instructions can be paraphrased.
    functions = set()
    for config, field in (("full", "text"), ("sanitized", "prompt")):
        paths = download_files(MBPP_BENCHMARK, f"{config}/*.parquet")
        mbpp = pads.dataset(paths, format="parquet")
        for batch in mbpp.to_batches(columns=[field, "code"]):
            for row in batch.to_pylist():
                prompts.add(normalized_prompt(row[field]))
                functions.update(FUNCTION_DEFINITION.findall(row["code"]))
    functions.difference_update(dir(builtins))
    return prompts, if_prompts, functions


def task_record(category, source, identifier, messages, ground_truth, **metadata):
    return {
        "id": identifier,
        "source": source,
        "category": category,
        "messages": messages,
        "ground_truth": ground_truth,
        **metadata,
    }


def prompt_messages(prompt):
    return [{"role": "user", "content": prompt}]


@cache
def verifiable_math_answer(answer):
    return bool(parse(f"${answer}$", fallback_mode="no_fallback"))


def prepare_math(dataset, output, excluded_prompts):
    counts = Counter()
    for batch in dataset.to_batches(columns=["problem", "extracted_solution", "level", "type"]):
        for row in batch.to_pylist():
            problem = row["problem"]
            answer = (row["extracted_solution"] or "").strip()
            if answer.startswith("$") and answer.endswith("$"):
                answer = answer.strip("$").strip()
            if normalized_prompt(problem) in excluded_prompts:
                counts["benchmark_overlap"] += 1
                continue
            if not answer or not verifiable_math_answer(answer):
                counts["unverifiable_answer"] += 1
                continue
            identifier = hashlib.sha256(problem.encode("utf-8")).hexdigest()
            dump_line(output, task_record(
                "math", MATH_SOURCE, identifier, prompt_messages(problem + MATH_ANSWER_INSTRUCTION),
                answer, level=row["level"], type=row["type"],
            ))
            counts["kept"] += 1
    return counts


def prepare_if(dataset, output, excluded_prompts, if_prompts):
    counts = Counter()
    seen = set()
    for batch in dataset.to_batches(columns=["messages", "ground_truth", "constraint_type", "constraint"]):
        for row in batch.to_pylist():
            messages = row["messages"]
            prompt = get_user_prompt(messages)
            normalized = normalized_prompt(prompt)
            if normalized in excluded_prompts or any(benchmark in normalized for benchmark in if_prompts):
                counts["benchmark_overlap"] += 1
                continue
            ground_truth = row["ground_truth"]
            constraint = json.loads(ground_truth)
            if not prompt.strip() or not isinstance(constraint.get("func_name"), str):
                counts["invalid_constraint"] += 1
                continue
            identifier = hashlib.sha256(f"{prompt}\0{ground_truth}".encode("utf-8")).hexdigest()
            if identifier in seen:
                counts["duplicate"] += 1
                continue
            seen.add(identifier)
            dump_line(output, task_record(
                "if", IF_SOURCE, identifier, messages, ground_truth,
                constraint_type=row["constraint_type"], constraint=row["constraint"],
            ))
            counts["kept"] += 1
    return counts


def sample_coding(records):
    """Uniformly sample a fixed number of eligible records without replacement."""
    rng = random.Random(CODING_SAMPLE_SEED)
    sample = []
    for index, record in enumerate(records):
        if len(sample) < CODING_SAMPLE_SIZE:
            sample.append(record)
        else:
            slot = rng.randrange(index + 1)
            if slot < CODING_SAMPLE_SIZE:
                sample[slot] = record
    if len(sample) != CODING_SAMPLE_SIZE:
        raise ValueError(f"Expected at least {CODING_SAMPLE_SIZE:,} coding records, found {len(sample):,}")
    return sample


def coding_records(dataset, excluded_prompts, mbpp_functions, counts):
    batches = dataset.to_batches(
        columns=["id", "input", "unit_tests"],
        filter=pads.field("average_test_score") == CODING_TEST_SCORE,
    )
    processed = 0
    for batch in batches:
        for row in batch.to_pylist():
            prompt, raw_tests = row["input"], row["unit_tests"]
            if not prompt or not prompt.strip() or not raw_tests:
                counts["missing_prompt_or_tests"] += 1
                continue
            if normalized_prompt(prompt) in excluded_prompts or any(
                call[1] in mbpp_functions for call in FUNCTION_CALL.finditer(raw_tests)
            ):
                counts["benchmark_overlap"] += 1
                continue
            try:
                tests = json.loads(raw_tests)
            except json.JSONDecodeError:
                counts["invalid_tests"] += 1
                continue
            if not isinstance(tests, list) or not tests or not all(
                isinstance(test, str) and test.strip() for test in tests
            ):
                counts["invalid_tests"] += 1
                continue
            counts["eligible"] += 1
            yield task_record(
                "coding", CODING_SOURCE, row["id"], prompt_messages(prompt),
                {"unit_tests": tests}, average_test_score=CODING_TEST_SCORE,
            )
        processed += batch.num_rows
        if processed // 250_000 > (processed - batch.num_rows) // 250_000:
            print(f"Coding: checked {processed:,} score-1 rows, found {counts['eligible']:,} eligible", flush=True)


def prepare_coding(dataset, output, excluded_prompts, mbpp_functions):
    counts = Counter()
    samples = sample_coding(coding_records(dataset, excluded_prompts, mbpp_functions, counts))
    for row in samples:
        dump_line(output, row)
    counts["kept"] = len(samples)
    return counts


def main():
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--revision", default=None,
        help="Hugging Face ref shared by the training repositories; defaults to their current revisions",
    )
    parser.add_argument(
        "--force", action="store_true", help="Allow replacing existing generated data",
    )
    args = parser.parse_args()

    full = args.output_dir / "rl_full"
    targets = {cat: full / f"{cat}.jsonl" for cat in CATEGORIES}
    manifest_path = full / "manifest.json"
    outputs = (*targets.values(), manifest_path)
    if full.exists() and any(full.iterdir()) and not args.force:
        parser.error("Output already exists; use --force to regenerate or choose another --output-dir")

    excluded_prompts, if_prompts, mbpp_functions = benchmark_exclusions()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as staging:
        temporary = Path(staging)
        categories = {}
        revisions = {}
        for cat, source, pattern, prepare, extra in (
            ("math", MATH_SOURCE, "original/train-*.parquet", prepare_math, ()),
            ("if", IF_SOURCE, "data/train-*.parquet", prepare_if, (if_prompts,)),
            ("coding", CODING_SOURCE, "data/train-*.parquet", prepare_coding, (mbpp_functions,)),
        ):
            dataset, revision = train_parquet(source, pattern, args.revision)
            revisions[source] = revision
            filename = targets[cat].name
            with (temporary / filename).open("w", encoding="utf-8", newline="\n") as handle:
                counts = prepare(dataset, handle, excluded_prompts, *extra)
            if not counts["kept"]:
                raise ValueError(f"No usable training rows from {source}")
            categories[cat] = {
                "source": source,
                "file": filename,
                "original_size": dataset.count_rows(),
                "counts": dict(counts),
            }
            print(f"{cat}: {dict(counts)}", flush=True)

        write_json(temporary / manifest_path.name, {
            "categories": categories,
            "revision": revisions,
            "benchmark_exclusions": [IFEVAL_BENCHMARK, MATH_BENCHMARK, MBPP_BENCHMARK],
            "coding_filter": {"average_test_score": CODING_TEST_SCORE},
            "coding_sampling": {"size": CODING_SAMPLE_SIZE, "seed": CODING_SAMPLE_SEED},
        })

        full.mkdir(exist_ok=True)
        for path in outputs:
            staged = temporary / path.name
            if args.force:
                staged.replace(path)
            else:
                path.hardlink_to(staged)
            print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
