"""Prepare independent mathematical and raw single-constraint IF GRPO pools.

Only source training splits contribute examples. Cached public benchmarks are
read solely to exclude overlap. No teacher targets, generation, or Tinker API
calls are used here.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re

from prepare_grpo_data import BenchmarkBlocklist, normalized, prompt_hash

IF_DATASET = "allenai/RLVR-IFeval"
IF_REVISION = "47c03c73621c4aab2b824b7818681117d662770e"
VERIFIER_SHA256 = "9a0912f3475ce3b48b82b017bebb6f31bad443a2699e4277d7739bffe1f16f19"
VERIFIER_COMMIT = "aac3b8f19a81fe95aada455d9c01145bf709cd39"
VERIFIER_URL = (
    f"https://raw.githubusercontent.com/allenai/open-instruct/{VERIFIER_COMMIT}/"
    "open_instruct/if_functions.py"
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def write_rows(path, rows):
    payload = "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload)
    temporary.replace(path)
    return {
        "path": str(path), "rows": len(rows), "sha256": digest(path),
        "task_counts": dict(Counter(r["task"] for r in rows)),
        "ids": [r["id"] for r in rows],
        "prompt_sha256": [r["prompt_sha256"] for r in rows],
    }


def word_grams(text, regex_words):
    words = re.findall(r"\w+", normalized(text)) if regex_words else normalized(text).split()
    return {tuple(words[i:i + 13]) for i in range(max(0, len(words) - 12))}


def cached_tokenizer():
    from transformers import AutoTokenizer

    roots = [Path("data/.cache/huggingface/hub"), Path.home() / ".cache/huggingface/hub"]
    for root in roots:
        snapshots = root / "models--Qwen--Qwen3.5-9B-Base" / "snapshots"
        if snapshots.is_dir():
            for snapshot in sorted(snapshots.iterdir()):
                if (snapshot / "tokenizer.json").is_file():
                    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
                    return tokenizer, {
                        "model": "Qwen/Qwen3.5-9B-Base", "revision": snapshot.name,
                        "tokenizer_json_sha256": digest(snapshot / "tokenizer.json"),
                    }
    raise FileNotFoundError("The locally cached Qwen3.5-9B-Base tokenizer is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/grpo_math_round2"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/grpo_formal_20261206"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/.cache/huggingface"))
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--if-train-size", type=int, default=5000)
    parser.add_argument("--if-dev-size", type=int, default=200)
    parser.add_argument("--math-dev-per-source", type=int, default=100)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if min(args.if_train_size, args.if_dev_size, args.math_dev_per_source, args.max_prompt_tokens) <= 0:
        parser.error("Pool sizes and prompt token limit must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    from datasets import load_dataset
    from formal_grpo_rewards import load_if_functions, prepare_if_label

    vendor = Path("vendor/ai2_if_functions.py")
    if digest(vendor) != VERIFIER_SHA256:
        raise ValueError("Pinned Ai2 verifier SHA-256 mismatch")
    verifier_provenance = {
        "repository": "https://github.com/allenai/open-instruct",
        "commit": VERIFIER_COMMIT, "source_path": "open_instruct/if_functions.py",
        "download_url": VERIFIER_URL, "local_path": str(vendor),
        "sha256": VERIFIER_SHA256,
        "normalization_adapter": "formal_grpo_rewards.prepare_if_label",
    }
    write_json(Path("vendor/ai2_if_functions.provenance.json"), verifier_provenance)
    functions = load_if_functions(vendor)
    tokenizer, tokenizer_metadata = cached_tokenizer()

    parent_manifest_path = args.source_dir / "manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    benchmark_metadata = parent_manifest["benchmark_sources_for_dedup_only"]
    benchmarks, loaded_benchmarks = [], []
    for spec in benchmark_metadata:
        dataset = load_dataset(
            spec["dataset"], name=spec["config"], split=spec["split"],
            revision=spec["revision"], token=False,
            cache_dir=str(args.cache_dir / "datasets"),
        )
        if len(dataset) != spec["count"] or dataset._fingerprint != spec["fingerprint"]:
            raise ValueError(f"Pinned benchmark cache mismatch: {spec['dataset']}")
        benchmarks.append((spec["dataset"], dataset, spec["question_field"]))
        loaded_benchmarks.append({**spec, "purpose": "deduplication_only"})
    blocklist = BenchmarkBlocklist(benchmarks, 0.7)
    if_substrings = [normalized(r[field]) for name, ds, field in benchmarks
                     if name == "google/IFEval" for r in ds]
    math_questions = [r[field] for name, ds, field in benchmarks
                      if name == "HuggingFaceH4/MATH-500" for r in ds]
    math_grams = set().union(*(word_grams(q, False) | word_grams(q, True)
                               for q in math_questions))
    exclusions, filter_counts, holdout_moves = [], Counter(), []

    def eligible(question, task, identifier):
        clean_question = normalized(question)
        match = blocklist.match(question)
        if match:
            reason = match["reason"]
        elif task in {"gsm", "math"} and ((word_grams(question, False) | word_grams(question, True)) & math_grams):
            reason = "math500_shared13gram_union"
        elif task == "if" and any(needle in clean_question for needle in if_substrings):
            reason = "contains_public_ifeval_prompt"
        elif len(tokenizer.encode(question, add_special_tokens=False)) > args.max_prompt_tokens:
            reason = "prompt_token_limit"
        else:
            return True
        filter_counts[f"{task}:{reason}"] += 1
        exclusions.append({"task": task, "id": identifier, "reason": reason,
                           "prompt_sha256": prompt_hash(question), "benchmark_match": match})
        return False

    train, dev, source_files = [], [], []
    globally_seen = set()
    for task, train_name, dev_name, offset in [
        ("gsm", "train.jsonl", "dev.jsonl", 0),
        ("math", "math_train.jsonl", "math_dev.jsonl", 1),
    ]:
        def convert(source_row):
            question = source_row["question"]
            return {
                "id": source_row["id"], "task": task, "question": question,
                "answer": source_row["answer"], "source": source_row["source"],
                "config": source_row.get("config"), "split": "train",
                "source_id": source_row.get("source_index", source_row["id"]),
                "prompt_sha256": prompt_hash(question),
            }
        source_paths = [args.source_dir / train_name, args.source_dir / dev_name]
        old_train, old_dev = [read_rows(p) for p in source_paths]
        source_files.extend({"path": str(p), "sha256": digest(p), "rows": len(rows)}
                            for p, rows in zip(source_paths, [old_train, old_dev]))
        clean_train, clean_dev = [], []
        # Preserve already held-out rows first; duplicates never enter training.
        for destination, rows in [(clean_dev, old_dev), (clean_train, old_train)]:
            for old in rows:
                if old.get("split") != "train":
                    raise ValueError("A mathematical source row is not from a training split")
                row = convert(old)
                if not eligible(row["question"], task, row["id"]):
                    continue
                if row["prompt_sha256"] in globally_seen:
                    filter_counts[f"{task}:duplicate_prompt"] += 1
                    continue
                globally_seen.add(row["prompt_sha256"])
                destination.append(row)
        if len(clean_dev) > args.math_dev_per_source:
            raise ValueError("Refusing to reintroduce old held-out examples into training")
        missing = args.math_dev_per_source - len(clean_dev)
        candidates = clean_train.copy()
        random.Random(args.seed + offset).shuffle(candidates)
        moved = candidates[:missing]
        if len(moved) != missing:
            raise ValueError(f"Not enough {task} rows to restore the fixed holdout size")
        moved_hashes = {r["prompt_sha256"] for r in moved}
        clean_train = [r for r in clean_train if r["prompt_sha256"] not in moved_hashes]
        clean_dev.extend(moved)
        holdout_moves.extend({"task": task, "id": r["id"], "prompt_sha256": r["prompt_sha256"]}
                             for r in moved)
        train.extend(clean_train)
        dev.extend(clean_dev)
        print(f"Prepared {task}: train={len(clean_train)}, dev={len(clean_dev)}", flush=True)

    if_dataset = load_dataset(IF_DATASET, split="train", revision=IF_REVISION,
                              token=False, cache_dir=str(args.cache_dir / "datasets"))
    if_candidates, rejected_labels, languages = [], [], Counter()
    for index, source_row in enumerate(if_dataset):
        identifier = f"rlvr_if_train:{index}"
        messages = source_row["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            filter_counts["if:non_single_user_message"] += 1
            continue
        question = messages[0]["content"]
        try:
            raw_label = json.loads(source_row["ground_truth"])
            _, parameters = prepare_if_label(raw_label, functions)
            label = {"func_name": raw_label["func_name"], **parameters}
        except (TypeError, ValueError, KeyError) as exc:
            filter_counts["if:invalid_label"] += 1
            if len(rejected_labels) < 20:
                rejected_labels.append({"source_id": index, "label": source_row["ground_truth"],
                                        "error": str(exc)})
            continue
        if "language" in parameters:
            languages[parameters["language"]] += 1
        if not question or not eligible(question, "if", identifier):
            continue
        ph = prompt_hash(question)
        if ph in globally_seen:
            filter_counts["if:duplicate_prompt"] += 1
            continue
        globally_seen.add(ph)
        if_candidates.append({
            "id": identifier, "task": "if", "question": question, "if_label": label,
            "source": IF_DATASET, "config": "default", "split": "train",
            "source_id": index, "constraint_type": source_row["constraint_type"],
            "prompt_sha256": ph,
        })
    random.Random(args.seed + 2).shuffle(if_candidates)
    needed = args.if_train_size + args.if_dev_size
    if len(if_candidates) < needed:
        raise ValueError(f"Only {len(if_candidates)} eligible IF prompts for {needed} requested")
    if_dev = if_candidates[:args.if_dev_size]
    if_train = if_candidates[args.if_dev_size:needed]
    train.extend(if_train)
    dev.extend(if_dev)
    random.Random(args.seed + 3).shuffle(train)
    random.Random(args.seed + 4).shuffle(dev)
    train_hashes = {r["prompt_sha256"] for r in train}
    dev_hashes = {r["prompt_sha256"] for r in dev}
    assert not train_hashes & dev_hashes
    assert len(train_hashes) == len(train) and len(dev_hashes) == len(dev)
    assert Counter(r["task"] for r in dev) == {
        "gsm": args.math_dev_per_source, "math": args.math_dev_per_source, "if": args.if_dev_size,
    }
    assert all(r["split"] == "train" for r in train + dev)
    manifest = {
        "seed": args.seed, "max_raw_prompt_tokens": args.max_prompt_tokens,
        "tokenizer": tokenizer_metadata,
        "source_math_manifest": {"path": str(parent_manifest_path), "sha256": digest(parent_manifest_path)},
        "source_math_files": source_files,
        "math_source_provenance": parent_manifest["optimization_sources"],
        "if_source": {"dataset": IF_DATASET, "revision": IF_REVISION, "split": "train",
                      "count": len(if_dataset), "fingerprint": if_dataset._fingerprint,
                      "source_id_definition": "Row index within the pinned TRAIN split",
                      "eligible_unique_prompts": len(if_candidates)},
        "if_verifier": verifier_provenance,
        "if_label_normalization": "Drop unused null fields; validate reviewed function signatures/types; normalize choice strings",
        "if_language_values": dict(languages), "invalid_if_label_examples": rejected_labels,
        "benchmarks_for_dedup_only": loaded_benchmarks,
        "decontamination": {"exact": "NFKC+casefold+collapsed whitespace",
                            "near_duplicate": "word 5gram Jaccard >=0.7 against all benchmarks",
                            "math_extra": "ANY shared13gram; UNION of whitespace and regex-word tokenization",
                            "if_extra": "Contains any full normalized public IFEval prompt"},
        "filter_counts": dict(filter_counts), "exclusions": exclusions,
        "math_train_to_dev_moves": holdout_moves,
        "assertions": {"source_splits_train_only": True, "teacher_text_as_gold": False,
                       "benchmark_examples_used_for_optimization": 0,
                       "train_dev_prompt_intersection": 0, "all_prompts_unique": True},
        "pools": {"train": write_rows(args.output_dir / "train.jsonl", train),
                  "dev": write_rows(args.output_dir / "dev.jsonl", dev)},
        "preparation_source_sha256": digest(Path(__file__)),
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"output_dir": str(args.output_dir), "counts": {
        name: manifest["pools"][name]["task_counts"] for name in ["train", "dev"]},
        "filter_counts": dict(filter_counts), "if_language_values": dict(languages),
        "invalid_if_label_examples": rejected_labels}, indent=2), flush=True)


if __name__ == "__main__":
    main()
