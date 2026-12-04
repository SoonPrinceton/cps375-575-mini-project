"""Prepare Hendrycks MATH train problems for the CPS 575 extension.

Steps:
  1. Load jeggers/competition_math, `original` subset, TRAIN split only (7,500 problems).
  2. Extract the final answer from the last \\boxed{...} in each human-written solution.
  3. Decontaminate against MATH-500: drop any train problem that matches a MATH-500
     problem exactly (after whitespace/case normalization) or shares a 13-word n-gram.
     MATH-500 is loaded ONLY to remove overlap; it is never written to the output.
  4. Save data/math_train/math_train.jsonl and a manifest with counts.

Usage (from the project root, venv active):
    python extension/prepare_math_train.py
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

TRAIN_DATASET = "jeggers/competition_math"
TRAIN_CONFIG = "original"
EVAL_DATASET = "HuggingFaceH4/MATH-500"
NGRAM = 13


def last_boxed(text):
    """Return the content of the last \\boxed{...} (or \\fbox{...}), handling nested braces."""
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    i = starts[-1]
    depth = 1
    j = i
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    if depth:
        return None
    return text[i:j - 1].strip()


def normalize(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def ngrams(text, n=NGRAM):
    words = normalize(text).split()
    return {" ".join(words[k:k + n]) for k in range(len(words) - n + 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("data/math_train"))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = load_dataset(TRAIN_DATASET, TRAIN_CONFIG, split="train")
    evalset = load_dataset(EVAL_DATASET, split="test")
    print(f"Loaded {len(train):,} train problems from {TRAIN_DATASET} ({TRAIN_CONFIG}, train)")
    print(f"Loaded {len(evalset):,} MATH-500 problems (for decontamination only)")

    eval_exact = {normalize(x) for x in evalset["problem"]}
    eval_ngrams = set()
    for x in evalset["problem"]:
        eval_ngrams |= ngrams(x)

    reasons = Counter()
    kept = []
    for idx, row in enumerate(train):
        problem, solution = row["problem"], row["solution"]
        if normalize(problem) in eval_exact:
            reasons["exact_match_math500"] += 1
            continue
        if ngrams(problem) & eval_ngrams:
            reasons["ngram13_overlap_math500"] += 1
            continue
        answer = last_boxed(solution)
        if not answer:
            reasons["no_boxed_answer"] += 1
            continue
        kept.append({
            "id": f"math_train_{idx}",
            "problem": problem,
            "answer": answer,
            "level": row["level"],
            "type": row["type"],
            "solution": solution,
        })

    out = args.output_dir / "math_train.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "source": f"{TRAIN_DATASET} ({TRAIN_CONFIG}, split=train)",
        "decontaminated_against": f"{EVAL_DATASET} (test), exact match + {NGRAM}-gram overlap",
        "input_rows": len(train),
        "kept_rows": len(kept),
        "dropped": dict(reasons),
        "kept_by_level": dict(sorted(Counter(r["level"] for r in kept).items())),
        "kept_by_type": dict(sorted(Counter(r["type"] for r in kept).items())),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
