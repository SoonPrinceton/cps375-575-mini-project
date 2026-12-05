"""Self-distillation, step 1: sample solutions on MATH train and keep only correct ones.

For each MATH train problem (from extension/prepare_math_train.py) we sample
`--samples_per_problem` solutions from a checkpoint at `--temperature`, grade each
one with the SAME rules as the official MATH-500 scorer (last "ANSWER:" line,
checked with math_verify / is_equiv / sympy), and keep correct, cleanly terminated
solutions as SFT data in {"messages": [...]} format (same format as train_sft.py).

Only MATH *train* problems are used. No benchmark data is used as prompts.

Usage (from the project root, venv active):
    # quick test on 20 problems with your own checkpoint
    python extension/generate_distill.py --checkpoint_path "tinker://..." \
        --num_problems 20 --output_dir outputs/distill_test

    # full run
    python extension/generate_distill.py --checkpoint_path "tinker://..." \
        --output_dir outputs/distill_full

    # teacher distillation: a larger/instruct model generates the solutions instead
    # (thinking disabled), graded the same way; training still uses role_colon.
    python extension/generate_distill.py --teacher_model Qwen/Qwen3.5-9B \
        --output_dir outputs/distill_teacher
"""

import argparse
import asyncio
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import tinker
from dotenv import load_dotenv
from inspect_evals.math.math import USER_PROMPT_TEMPLATE
from inspect_evals.math.utils import (
    extract_answer,
    is_equiv,
    is_equiv_sympy,
    normalize_final_answer,
)
from math_verify import parse, verify
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.renderers import get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tqdm.auto import tqdm

MODEL = "Qwen/Qwen3.5-9B-Base"


async def grade(completion, target):
    """Same logic as evaluation/math_scorer.py: returns (correct, extracted_answer)."""
    answer = extract_answer(completion)
    if not answer:
        return False, ""
    try:
        mv = bool(verify(parse(f"${target}$"), parse(f"${answer}$")))
    except Exception:
        mv = False
    if mv:
        return True, answer
    try:
        if await is_equiv(answer, target):
            return True, answer
        if await is_equiv_sympy(await normalize_final_answer(answer),
                                await normalize_final_answer(target)):
            return True, answer
    except Exception:
        pass
    return False, answer


async def solve(problem, sampling_client, renderer, params, n, sem):
    user_text = USER_PROMPT_TEMPLATE.format(prompt=problem["problem"])
    prompt = renderer.build_generation_prompt([{"role": "user", "content": user_text}])
    async with sem:
        result = await sampling_client.sample(prompt=prompt, num_samples=n, sampling_params=params)
    samples = []
    for k, seq in enumerate(result.sequences):
        message, termination = renderer.parse_response(seq.tokens)
        text = get_text_content(message)
        correct, extracted = await grade(text, problem["answer"])
        samples.append({
            "id": problem["id"], "level": problem["level"], "type": problem["type"],
            "sample_idx": k, "target": problem["answer"], "extracted": extracted,
            "correct": correct, "termination": str(termination),
            "clean": termination.is_clean, "has_think": "<think>" in text,
            "num_tokens": len(seq.tokens), "user": user_text, "completion": text,
        })
    return samples


async def main_async(args):
    problems = [json.loads(l) for l in args.input.open(encoding="utf-8")]
    random.Random(args.seed).shuffle(problems)
    if args.num_problems:
        problems = problems[:args.num_problems]
    print(f"Problems: {len(problems):,} | samples/problem: {args.samples_per_problem} "
          f"| temperature: {args.temperature} | max_tokens: {args.max_tokens}")

    sc = tinker.ServiceClient()
    if args.teacher_model:
        # Teacher distillation: sample from another model in its own chat format.
        gen_model = args.teacher_model
        renderer_name = args.teacher_renderer
        renderer = renderers.get_renderer(renderer_name, get_tokenizer(gen_model))
        sampling_client = await sc.create_sampling_client(base_model=gen_model)
        source_desc = f"teacher:{gen_model}"
    else:
        # Self-distillation: sample from our own checkpoint in the eval format.
        renderer_name = model_info.get_recommended_renderer_name(MODEL)  # role_colon, same as eval
        renderer = renderers.get_renderer(renderer_name, get_tokenizer(MODEL))
        if args.checkpoint_path:
            sampling_client = await sc.create_sampling_client(model_path=args.checkpoint_path)
            source_desc = args.checkpoint_path
        else:
            sampling_client = await sc.create_sampling_client(base_model=MODEL)
            source_desc = f"base:{MODEL}"
    print(f"Generator: {source_desc} | renderer: {renderer_name}")
    params = types.SamplingParams(
        max_tokens=args.max_tokens, temperature=args.temperature,
        stop=renderer.get_stop_sequences(),
    )

    # Write each problem's samples as soon as it finishes, so an interrupted run can resume.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_path = args.output_dir / "samples_all.jsonl"
    done = set()
    if samples_path.exists():
        for line in samples_path.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["id"])
        print(f"Resuming: {len(done):,} problems already sampled, skipping them")
    todo = [p for p in problems if p["id"] not in done]

    sem = asyncio.Semaphore(args.concurrency)
    tasks = [solve(p, sampling_client, renderer, params, args.samples_per_problem, sem) for p in todo]
    failed = 0
    with samples_path.open("a", encoding="utf-8") as f:
        for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Sampling", unit="problem"):
            try:
                for s in await fut:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
                f.flush()
            except Exception as exc:  # keep going; rerun with --resume to retry failed problems
                failed += 1
                tqdm.write(f"  request failed: {exc}")
    if failed:
        print(f"WARNING: {failed} problems failed. Rerun the same command with --resume to retry them.")

    wanted = {p["id"] for p in problems}
    all_samples = [json.loads(l) for l in samples_path.open(encoding="utf-8") if l.strip()]
    all_samples = [s for s in all_samples if s["id"] in wanted]

    # Keep correct, cleanly terminated, no <think>; at most N distinct solutions per problem.
    by_problem = defaultdict(list)
    for s in all_samples:
        if s["correct"] and s["clean"] and not s["has_think"]:
            texts = {x["completion"] for x in by_problem[s["id"]]}
            if s["completion"] not in texts and len(by_problem[s["id"]]) < args.max_keep_per_problem:
                by_problem[s["id"]].append(s)
    kept = [s for v in by_problem.values() for s in v]
    with (args.output_dir / "distill_math.jsonl").open("w", encoding="utf-8") as f:
        for s in kept:
            f.write(json.dumps({"messages": [
                {"role": "user", "content": s["user"]},
                {"role": "assistant", "content": s["completion"]},
            ], "source": ("teacher_distill_math_train" if args.teacher_model else "self_distill_math_train"), "id": s["id"], "level": s["level"]},
                ensure_ascii=False) + "\n")

    # Statistics for the report.
    n = len(all_samples)
    per_level = defaultdict(lambda: [0, 0])
    solved = defaultdict(lambda: [0, 0])
    seen = defaultdict(bool)
    for s in all_samples:
        per_level[s["level"]][0] += s["correct"]
        per_level[s["level"]][1] += 1
        seen[s["id"]] = seen[s["id"]] or s["correct"]
    level_of = {s["id"]: s["level"] for s in all_samples}
    for pid, ok in seen.items():
        solved[level_of[pid]][0] += ok
        solved[level_of[pid]][1] += 1
    stats = {
        "generator": source_desc,
        "renderer": renderer_name,
        "problems": len(problems), "samples": n,
        "samples_per_problem": args.samples_per_problem,
        "temperature": args.temperature, "max_tokens": args.max_tokens,
        "sample_accuracy": round(sum(s["correct"] for s in all_samples) / max(n, 1), 4),
        "termination": dict(Counter(s["termination"] for s in all_samples)),
        "has_think": sum(s["has_think"] for s in all_samples),
        "sample_accuracy_by_level": {k: f"{c}/{t} ({c/t:.0%})" for k, (c, t) in sorted(per_level.items())},
        "problems_with_any_correct_by_level": {k: f"{c}/{t} ({c/t:.0%})" for k, (c, t) in sorted(solved.items())},
        "kept_solutions": len(kept), "kept_problems": len(by_problem),
        "max_keep_per_problem": args.max_keep_per_problem,
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Saved: {args.output_dir}/distill_math.jsonl, samples_all.jsonl, stats.json")


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint_path", type=str, default=None, help="tinker:// sampler path; omit for base model")
    p.add_argument("--teacher_model", type=str, default=None,
                   help="Generate with this Tinker base model instead (e.g. Qwen/Qwen3.5-9B)")
    p.add_argument("--teacher_renderer", type=str, default="qwen3_5_disable_thinking",
                   help="Chat format for the teacher; default disables thinking")
    p.add_argument("--input", type=Path, default=Path("data/math_train/math_train.jsonl"))
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--num_problems", type=int, default=None, help="Use only the first N (shuffled) problems")
    p.add_argument("--samples_per_problem", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max_tokens", type=int, default=4096, help="Same budget as MATH-500 eval")
    p.add_argument("--max_keep_per_problem", type=int, default=2)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Continue an interrupted run in the same output_dir")
    args = p.parse_args()
    if args.teacher_model and args.checkpoint_path:
        p.error("Use either --checkpoint_path (self-distillation) or --teacher_model, not both")
    if args.output_dir.exists() and not args.resume:
        p.error(f"Output directory already exists: {args.output_dir}. Use --resume to continue it.")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
