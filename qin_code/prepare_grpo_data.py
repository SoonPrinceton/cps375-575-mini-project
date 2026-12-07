"""Prepare train-only mathematical GRPO pools and audit benchmark overlap.

Public benchmark prompts are loaded exclusively as a deduplication blocklist.
They never contribute questions or answers to training or development files.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import unicodedata


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def prompt_hash(text):
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def grams(text):
    words = re.findall(r"\w+", normalized(text))
    if len(words) < 5:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_pool(path, rows):
    # Escape Unicode separators so both file iteration and str.splitlines()
    # treat every encoded record as exactly one line.
    payload = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload)
    temporary.replace(path)
    return {
        "path": str(path), "count": len(rows),
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "ids": [r["id"] for r in rows],
        "prompt_sha256": [r["prompt_sha256"] for r in rows],
    }


class BenchmarkBlocklist:
    def __init__(self, benchmarks, threshold):
        self.threshold = threshold
        self.entries = []
        self.exact = {}
        self.inverted = defaultdict(list)
        for benchmark, dataset, field in benchmarks:
            for index, row in enumerate(dataset):
                question = row[field]
                entry = {
                    "benchmark": benchmark,
                    "benchmark_id": str(row.get("id", row.get("key", index))),
                    "prompt_sha256": prompt_hash(question),
                    "grams": grams(question),
                }
                n = len(self.entries)
                self.entries.append(entry)
                self.exact[normalized(question)] = n
                for gram in entry["grams"]:
                    self.inverted[gram].append(n)

    def match(self, question):
        key = normalized(question)
        if key in self.exact:
            index = self.exact[key]
            reason, score = "exact_benchmark_prompt", 1.0
        else:
            source_grams = grams(question)
            candidates = Counter()
            for gram in source_grams:
                candidates.update(self.inverted.get(gram, ()))
            index, score = None, 0.0
            for candidate, intersection in candidates.items():
                target_grams = self.entries[candidate]["grams"]
                similarity = intersection / (len(source_grams) + len(target_grams) - intersection)
                if similarity >= self.threshold and similarity > score:
                    index, score = candidate, similarity
            if index is None:
                return None
            reason = "near_duplicate_benchmark_prompt"
        entry = self.entries[index]
        return {
            "reason": reason, "benchmark": entry["benchmark"],
            "benchmark_id": entry["benchmark_id"],
            "benchmark_prompt_sha256": entry["prompt_sha256"],
            "jaccard_5gram": score,
        }


def audit_rows(rows, blocklist):
    kept, excluded, seen = [], [], set()
    for row in rows:
        digest = prompt_hash(row["question"])
        if digest in seen:
            excluded.append({"id": row["id"], "reason": "duplicate_source_prompt"})
            continue
        seen.add(digest)
        match = blocklist.match(row["question"])
        if match:
            excluded.append({"id": row["id"], "prompt_sha256": digest, **match})
            continue
        kept.append({**row, "prompt_sha256": digest})
    return kept, excluded


def prepare_hard_pool(args, api, blocklist, manifest):
    from datasets import get_dataset_config_names, load_dataset
    from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed

    identifier = "EleutherAI/hendrycks_math"
    revision = api.dataset_info(identifier).sha
    configs = get_dataset_config_names(identifier, revision=revision, token=False)
    pieces, fingerprints, counts = [], {}, {}
    for config in configs:
        dataset = load_dataset(identifier, name=config, split="train", revision=revision,
                               cache_dir=str(args.cache_dir / "datasets"), token=False)
        fingerprints[config] = dataset._fingerprint
        counts[config] = len(dataset)
        for i, row in enumerate(dataset):
            level = str(row.get("level", ""))
            if not re.search(r"\b[345]\b", level):
                continue
            try:
                answer = extract_boxed(row["solution"])
            except Exception:
                continue
            pieces.append({"id": f"hendrycks_math:{config}:train:{i}",
                           "question": row["problem"].strip(), "answer": answer,
                           "source": identifier, "config": config,
                           "split": "train", "source_index": i, "level": level})
        print(f"Loaded hard train subject {config}: {len(dataset)} rows", flush=True)
    clean, excluded = audit_rows(pieces, blocklist)
    reserved_gsm = set(manifest["pools"]["train"]["prompt_sha256"])
    reserved_gsm.update(manifest["pools"]["dev"]["prompt_sha256"])
    math_clean = []
    for row in clean:
        if row["prompt_sha256"] in reserved_gsm:
            excluded.append({"id": row["id"], "reason": "overlap_with_existing_gsm_pool"})
        else:
            math_clean.append(row)
    random.Random(args.seed).shuffle(math_clean)
    math_dev = math_clean[:args.dev_size]
    math_train = math_clean[args.dev_size:args.dev_size + args.train_size]
    if not math_train:
        raise ValueError("No eligible harder math training rows")
    assert not {r["prompt_sha256"] for r in math_train} & {r["prompt_sha256"] for r in math_dev}
    manifest["optimization_sources"] = [m for m in manifest["optimization_sources"]
                                        if m["dataset"] != identifier]
    manifest["optimization_sources"].append({
        "dataset": identifier, "revision": revision, "split": "train",
        "configs": configs, "fingerprints": fingerprints, "source_counts": counts,
        "level_filter": [3, 4, 5], "candidate_count": len(pieces),
        "answer_extraction": "Last boxed answer in reference solution",
    })
    manifest["audit"]["hard_math_exclusions"] = excluded
    manifest["audit"]["eligible_hard_math_count"] = len(math_clean)
    manifest["audit"]["hard_math_train_dev_prompt_intersection"] = 0
    manifest["pools"]["math_train"] = write_pool(args.output_dir / "math_train.jsonl", math_train)
    manifest["pools"]["math_dev"] = write_pool(args.output_dir / "math_dev.jsonl", math_dev)
    write_json(args.output_dir / "manifest.json", manifest)
    print(f"Harder MATH train-only pools ready: train={len(math_train)} dev={len(math_dev)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/grpo_math"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/.cache/huggingface"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=1500)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--pilot-size", type=int, default=50)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.7)
    parser.add_argument("--include-math-train", action="store_true")
    parser.add_argument("--hard-only", action="store_true",
                        help="Append hard pools without rewriting existing GSM files")
    args = parser.parse_args()
    if min(args.train_size, args.dev_size, args.pilot_size) <= 0:
        parser.error("Pool sizes must be positive")
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("The duplicate threshold must be in (0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    from datasets import load_dataset
    from huggingface_hub import HfApi
    api = HfApi(token=False)

    def load_source(spec):
        identifier, config, split, field = spec
        revision = api.dataset_info(identifier).sha
        dataset = load_dataset(identifier, name=config, split=split, revision=revision,
                               cache_dir=str(args.cache_dir / "datasets"), token=False)
        metadata = {
            "dataset": identifier, "config": config, "split": split,
            "revision": revision, "fingerprint": dataset._fingerprint,
            "count": len(dataset), "question_field": field,
        }
        print(f"Loaded {identifier}/{config}/{split}: {len(dataset)} rows", flush=True)
        return dataset, metadata

    specs = [
        ("openai/gsm8k", "main", "train", "question"),
        ("google/IFEval", "default", "train", "prompt"),
        ("HuggingFaceH4/MATH-500", "default", "test", "problem"),
        ("google-research-datasets/mbpp", "sanitized", "test", "prompt"),
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        loaded = list(executor.map(load_source, specs))
    benchmarks = [(spec[0], item[0], spec[3]) for spec, item in zip(specs[1:], loaded[1:])]
    blocklist = BenchmarkBlocklist(benchmarks, args.near_duplicate_threshold)
    if args.hard_only:
        if not args.include_math_train:
            parser.error("--hard-only requires --include-math-train")
        manifest = json.loads((args.output_dir / "manifest.json").read_text())
        prepare_hard_pool(args, api, blocklist, manifest)
        return
    rows, invalid = [], []
    for i, row in enumerate(loaded[0][0]):
        answer = row["answer"].rsplit("####", 1)[-1].strip().replace(",", "")
        if "####" not in row["answer"] or not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)", answer):
            invalid.append({"id": f"gsm8k:train:{i}", "reason": "invalid_numeric_gold"})
            continue
        rows.append({"id": f"gsm8k:train:{i}", "question": row["question"].strip(),
                     "answer": answer, "source": "openai/gsm8k", "config": "main",
                     "split": "train", "source_index": i})
    clean, excluded = audit_rows(rows, blocklist)
    excluded.extend(invalid)
    random.Random(args.seed).shuffle(clean)
    if len(clean) < args.train_size + args.dev_size:
        raise ValueError("Not enough eligible training-split rows after audit")
    dev = clean[:args.dev_size]
    train = clean[args.dev_size:args.dev_size + args.train_size]
    pilot = train[:min(args.pilot_size, len(train))]
    train_hashes = {r["prompt_sha256"] for r in train}
    dev_hashes = {r["prompt_sha256"] for r in dev}
    assert not train_hashes & dev_hashes
    assert all(r["split"] == "train" for r in train + dev + pilot)
    manifest = {
        "seed": args.seed,
        "optimization_sources": [loaded[0][1]],
        "benchmark_sources_for_dedup_only": [item[1] for item in loaded[1:]],
        "audit": {
            "normalization": "Unicode NFKC, casefold, whitespace collapse",
            "near_duplicate_metric": "word 5-gram Jaccard",
            "near_duplicate_threshold": args.near_duplicate_threshold,
            "excluded_count": len(excluded), "exclusions": excluded,
            "eligible_gsm8k_count": len(clean),
            "train_dev_prompt_intersection": 0,
            "benchmark_examples_used_for_optimization": 0,
        },
        "pools": {
            "train": write_pool(args.output_dir / "train.jsonl", train),
            "dev": write_pool(args.output_dir / "dev.jsonl", dev),
            "pilot": write_pool(args.output_dir / "pilot.jsonl", pilot),
        },
    }
    manifest_path = args.output_dir / "manifest.json"
    write_json(manifest_path, manifest)
    print(f"GSM8K pools ready: train={len(train)} dev={len(dev)} pilot={len(pilot)} excluded={len(excluded)}", flush=True)

    if args.include_math_train:
        prepare_hard_pool(args, api, blocklist, manifest)


if __name__ == "__main__":
    main()
