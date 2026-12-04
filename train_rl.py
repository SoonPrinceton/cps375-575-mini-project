"""Train a Tinker SFT checkpoint on an RL mixture using group-relative rewards."""

import argparse
import asyncio
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import tinker
from dotenv import load_dotenv
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from build_mixture import file_sha256, read_jsonl
from evaluation.eval_all import MAX_TOKENS
from evaluation.renderer_utils import resolve_renderer_name, strip_thinking
from prepare_data import EVAL_TASKS, dump_line, write_json
from rl_rewards import IF_REVISION, check_code_image, load_if_verifiers, make_reward
from train_sft import MODEL


TOKEN_LIMITS = {category: MAX_TOKENS[task] for category, task in EVAL_TASKS.items()}


@dataclass(frozen=True)
class Problem:
    category: str
    prompt: types.ModelInput
    reward: Callable[[str], float]


def load_checkpoint(value):
    if value.startswith("tinker://"):
        return value
    path = Path(value)
    info = json.loads(path.read_text(encoding="utf-8"))
    # Older periodic SFT checkpoints only recorded the sampler and training-state URIs.
    if info.get("base_model", MODEL) != MODEL:
        raise ValueError(f"Checkpoint must use {MODEL}")
    state = info.get("training_state_path")
    if not isinstance(state, str) or not state.startswith("tinker://"):
        raise ValueError(f"{path} must contain a Tinker training_state_path")
    return state


def load_resume_checkpoint(args):
    info = json.loads(args.resume_from.read_text(encoding="utf-8"))
    training = info["training"]
    if info["base_model"] != MODEL or info["max_tokens"] != TOKEN_LIMITS:
        raise ValueError("The RL checkpoint uses a different model or generation budget")
    if info["if_verifier_revision"] != IF_REVISION:
        raise ValueError("The RL checkpoint uses a different IF verifier revision")
    if not info["training_state_path"].startswith("tinker://"):
        raise ValueError("The RL checkpoint must contain a Tinker training_state_path")
    expected_hash = info.get("train_data_sha256")
    if expected_hash is not None:
        same_data = expected_hash == args.train_data_sha256
    else:
        same_data = Path(info["train_data"]).resolve() == args.train_data.resolve()
    if not same_data:
        raise ValueError("Resume with the same training mixture as the RL checkpoint")

    for setting, value in {
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "seed": args.seed,
        "learning_rate": args.lr,
        "temperature": args.temperature,
        "code_image": args.code_image,
    }.items():
        if training[setting] != value:
            raise ValueError(f"Resume requires the same {setting}: {training[setting]}")
    step = training["num_steps"]
    updates = training["optimizer_steps"]
    if not isinstance(step, int) or not isinstance(updates, int) or not 0 <= updates <= step:
        raise ValueError("Invalid step counters in the RL checkpoint")
    return info


def prepare_problems(rows, renderer, if_verifiers, code_image):
    problems = []
    for row in rows:
        try:
            messages = row["messages"]
            if (
                not messages
                or messages[-1]["role"] != "user"
                or any(m["role"] not in ("system", "user") for m in messages)
            ):
                raise ValueError("Expected prompt-only messages ending in a user turn")
            reward = make_reward(row, if_verifiers, code_image)
            prompt = renderer.build_generation_prompt(messages)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid RL sample {row.get('id')!r}: {error}") from error
        problems.append(Problem(row["category"], prompt, reward))
    return problems


def make_datum(prompt, sequence, advantage):
    """Align sampled-token advantages and logprobs with next-token targets."""
    logprobs = sequence.logprobs
    if logprobs is None or len(logprobs) != len(sequence.tokens):
        raise ValueError("Sampler did not return one logprob per generated token")
    prefix = prompt.to_ints()
    tokens = prefix + list(sequence.tokens)
    offset = len(prefix) - 1
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
            "logprobs": types.TensorData.from_numpy(np.asarray([0.0] * offset + list(logprobs), dtype=np.float32)),
            "advantages": types.TensorData.from_numpy(np.asarray(
                [0.0] * offset + [advantage] * len(sequence.tokens), dtype=np.float32,
            )),
        },
    )


async def rollout_group(sampler, renderer, problem, args, seeds, code_slots):
    limit = TOKEN_LIMITS[problem.category]
    stops = renderer.get_stop_sequences()

    async def sample_one(seed):
        result = await sampler.sample(
            prompt=problem.prompt,
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=limit,
                stop=stops,
                temperature=args.temperature,
                seed=seed,
            ),
        )
        if len(result.sequences) != 1:
            raise ValueError(f"Expected one completion, received {len(result.sequences)}")
        return result.sequences[0]

    # Give every rollout its own request seed so the group can explore different answers.
    sequences = await asyncio.gather(*(sample_one(seed) for seed in seeds))
    distinct_completions = len({tuple(sequence.tokens) for sequence in sequences})

    async def grade(sequence):
        if len(sequence.tokens) > limit:
            raise ValueError(f"Sampler exceeded the {problem.category} limit of {limit} tokens")
        if not sequence.tokens:
            return 0.0
        message, _ = renderer.parse_response(sequence.tokens)
        answer = strip_thinking(renderers.get_text_content(message))
        if problem.category == "coding":
            async with code_slots:
                return await asyncio.to_thread(problem.reward, answer)
        return problem.reward(answer)

    rewards = await asyncio.gather(*(grade(sequence) for sequence in sequences))
    mean_reward = sum(rewards) / len(rewards)
    datums = [
        make_datum(problem.prompt, sequence, reward - mean_reward)
        for sequence, reward in zip(sequences, rewards, strict=True)
        if sequence.tokens and reward != mean_reward
    ]
    stats = Counter(
        groups=1,
        completions=len(sequences),
        reward=sum(rewards),
        generated_tokens=sum(len(sequence.tokens) for sequence in sequences),
        hit_token_limit=sum(sequence.stop_reason == "length" for sequence in sequences),
        groups_with_distinct_completions=int(distinct_completions > 1),
        groups_with_signal=int(bool(datums)),
    )
    return datums, stats


async def save_checkpoint(client, args, source_checkpoint, step, updates, final=False):
    name = args.checkpoint_name if final else f"{args.checkpoint_name}_step_{step}"
    sampler = await client.save_weights_for_sampler(name=name)
    state = await client.save_state(name=name)
    info = {
        "checkpoint_path": sampler.path,
        "training_state_path": state.path,
        "checkpoint_name": name,
        "base_model": MODEL,
        "renderer_name": resolve_renderer_name(None),
        "sft_checkpoint": source_checkpoint,
        "train_data": str(args.train_data),
        "train_data_sha256": args.train_data_sha256,
        "max_tokens": TOKEN_LIMITS,
        "if_verifier_revision": IF_REVISION,
        "training": {
            "num_steps": step,
            "optimizer_steps": updates,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "save_every": args.save_every,
            "num_epochs": args.num_epochs,
            "temperature": args.temperature,
            "code_image": args.code_image,
            "seed": args.seed,
        },
        "published": False,
    }
    if args.resume_from is not None:
        info["resumed_from"] = str(args.resume_from)
    path = args.output_dir / ("checkpoint_info.json" if final else f"checkpoint_info_step_{step}.json")
    write_json(path, info)
    return info


async def train(args, source_checkpoint, problems, renderer, resume=None):
    data_rng = random.Random(args.seed)
    sample_rng = random.Random(args.seed)
    code_slots = asyncio.Semaphore(args.code_workers)
    order = list(range(len(problems)))
    planned_steps = args.num_epochs * math.ceil(len(order) / args.batch_size)
    total_steps = min(planned_steps, args.max_steps or planned_steps)
    step = 0
    resume_step = resume["training"]["num_steps"] if resume else 0
    updates = resume["training"]["optimizer_steps"] if resume else 0
    total_stats = Counter()

    service = tinker.ServiceClient()
    if resume:
        client = await service.create_training_client_from_state_with_optimizer(
            resume["training_state_path"],
        )
        print(f"Resuming after step {resume_step}/{total_steps} ({updates} optimizer updates)", flush=True)
    else:
        client = await service.create_training_client_from_state(source_checkpoint)
    sampler = await client.save_weights_and_get_sampling_client()

    with (args.output_dir / "rl_history.jsonl").open("w", encoding="utf-8", newline="\n") as history:
        for epoch in range(1, args.num_epochs + 1):
            data_rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                batch = [problems[index] for index in order[start:start + args.batch_size]]
                seeds = [sample_rng.sample(range(2**31), args.group_size) for _ in batch]
                if step < resume_step:
                    # Replay the data shuffle and seed stream without redoing saved rollouts.
                    step += 1
                    continue
                groups = await asyncio.gather(*(
                    rollout_group(sampler, renderer, problem, args, group_seeds, code_slots)
                    for problem, group_seeds in zip(batch, seeds, strict=True)
                ))

                datums = [datum for group, _ in groups for datum in group]
                if datums:
                    await client.forward_backward(datums, loss_fn="importance_sampling")
                    await client.optim_step(types.AdamParams(learning_rate=args.lr))
                    updates += 1

                by_category = defaultdict(Counter)
                for problem, (_, stats) in zip(batch, groups, strict=True):
                    by_category[problem.category].update(stats)
                    total_stats.update(stats)
                by_category = {
                    cat: {**stats, "mean_reward": stats["reward"] / stats["completions"]}
                    for cat, stats in by_category.items()
                }
                step += 1
                dump_line(history, {
                    "step": step, "epoch": epoch, "optimizer_steps": updates, "tasks": by_category,
                })
                history.flush()
                rewards = ", ".join(f"{cat}={stats['mean_reward']:.2f}" for cat, stats in by_category.items())
                diverse = sum(stats["groups_with_distinct_completions"] for stats in by_category.values())
                signal = sum(stats["groups_with_signal"] for stats in by_category.values())
                print(
                    f"Step {step}/{total_steps} | reward {rewards} | "
                    f"{diverse}/{len(batch)} groups with distinct completions | "
                    f"{signal} groups with signal | {len(datums)} training sequences",
                    flush=True,
                )

                if step == total_steps:
                    break
                if args.save_every and step % args.save_every == 0:
                    await save_checkpoint(client, args, source_checkpoint, step, updates)
                    print(f"Checkpoint saved at step {step}: checkpoint_info_step_{step}.json", flush=True)
                if datums:
                    sampler = await client.save_weights_and_get_sampling_client()
            if step == total_steps:
                break

    if not updates:
        raise RuntimeError(
            f"No optimizer updates after {step} rollout batches. "
            f"{total_stats['groups_with_distinct_completions']}/{total_stats['groups']} "
            "groups produced distinct completions, and none provided a usable reward difference. "
            "See rl_history.jsonl for per-task statistics."
        )
    info = await save_checkpoint(client, args, source_checkpoint, step, updates, final=True)
    if args.publish:
        tinker.RestClient().publish_checkpoint_from_tinker_path(info["checkpoint_path"]).result()
        info["published"] = True
        write_json(args.output_dir / "checkpoint_info.json", info)
    print(f"Sampler checkpoint: {info['checkpoint_path']}")
    print(f"Training state: {info['training_state_path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_data", type=Path, required=True, help="RL mixture JSONL")
    starting_point = parser.add_mutually_exclusive_group(required=True)
    starting_point.add_argument("--sft_checkpoint", help="SFT training state Tinker URI or checkpoint_info.json")
    starting_point.add_argument(
        "--resume_from", type=Path, help="RL checkpoint_info JSON to resume with optimizer state",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_name", default="rl")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8, help="Prompts per optimizer step")
    parser.add_argument("--group_size", type=int, default=4, help="Rollouts per prompt")
    parser.add_argument("--max_steps", type=int, help="Optional total limit on rollout batches, including saved steps")
    parser.add_argument(
        "--save_every", type=int, default=0,
        help="Save sampler weights and training state every N rollout batches (0 saves only at the end)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--if_verifier", type=Path, help="Local copy of the pinned Ai2 IF verifier")
    parser.add_argument("--code_image", default="python:3.11-slim", help="Local Docker image containing Python and timeout")
    parser.add_argument("--code_workers", type=int, default=4, help="Maximum concurrent coding sandboxes")
    parser.add_argument("--publish", action="store_true", help="Publish the final sampler checkpoint")
    args = parser.parse_args()

    for name in ("num_epochs", "batch_size", "code_workers", "max_steps"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name} must be positive")
    if args.group_size < 2:
        parser.error("--group_size must be at least 2")
    if args.save_every < 0:
        parser.error("--save_every must be nonnegative")
    for name in ("lr", "temperature"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name} must be finite and positive")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f"Choose a new output directory: {args.output_dir}")

    load_dotenv()
    try:
        rows = read_jsonl(args.train_data)
        if not rows:
            raise ValueError(f"No RL samples in {args.train_data}")
        args.train_data_sha256 = file_sha256(args.train_data)
        resume = load_resume_checkpoint(args) if args.resume_from is not None else None
        if resume:
            planned_steps = args.num_epochs * math.ceil(len(rows) / args.batch_size)
            total_steps = min(planned_steps, args.max_steps or planned_steps)
            if total_steps <= resume["training"]["num_steps"]:
                raise ValueError(f"Checkpoint already covers step {total_steps}; increase the total step limit")
        source_checkpoint = resume["sft_checkpoint"] if resume else load_checkpoint(args.sft_checkpoint)
        categories = Counter(row["category"] for row in rows)
        if "coding" in categories:
            check_code_image(args.code_image)
        if_verifiers = load_if_verifiers(args.if_verifier) if "if" in categories else {}
        renderer = renderers.get_renderer(resolve_renderer_name(None), get_tokenizer(MODEL))
        problems = prepare_problems(rows, renderer, if_verifiers, args.code_image)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True)
    print(f"Prompts: {dict(categories)} | generation limits: {TOKEN_LIMITS}", flush=True)
    asyncio.run(train(args, source_checkpoint, problems, renderer, resume=resume))


if __name__ == "__main__":
    main()
