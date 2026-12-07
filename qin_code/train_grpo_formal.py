"""Budgeted math+instruction GRPO from the original SFT step1250 checkpoint.

Original group population-std advantages, clipped PPO, sequence-mean reduction,
and frozen-SFT centered KL reward shaping, following the Cookbook implementation.
All calls are reserved before submission. No critic, teacher targets, or code RL.
"""
import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import certifi
import numpy as np
import tinker
from tinker import TensorData, types
from tinker.lib.retry_handler import RetryConfig
from tinker_cookbook import renderers
from tinker_cookbook.utils.cost_estimation import TokenUsage, fetch_model_pricing

from formal_grpo_budget import BudgetLedger
from formal_grpo_rewards import load_if_functions, prepare_if_label, score_response
from train_grpo import MODEL, SOURCE, build_datum, normalized_advantages, read_rows, validate_baseline, write_json


LOG = logging.getLogger("formal_grpo")


def sampling_retry_config(timeout):
    return RetryConfig(enable_retry_logic=False, progress_timeout=timeout)


def rollout_seed(base, iteration, prompt_index, completion_index, prompts_per_batch, group_size):
    return (base + ((iteration * prompts_per_batch + prompt_index) * group_size + completion_index)) % (2**31 - 1)


def domain(row):
    return "if" if row["task"] == "if" else "math"


def generation_limit(row, args):
    return args.if_max_tokens if domain(row) == "if" else args.math_max_tokens


def prompt_content(row):
    if domain(row) == "if":
        return row["question"]
    return row["question"] + "\n\nSolve the problem with concise reasoning. End with the final answer on its own line: ANSWER: <answer>"


def select_batch(pools, size, rng):
    if size % 4:
        raise ValueError("Batch size must be divisible by four")
    # Half IF; the math half is equally split GSM8K / competition math.
    rows = rng.sample(pools["if"], size // 2)
    rows += rng.sample(pools["gsm"], size // 4)
    rows += rng.sample(pools["math"], size // 4)
    rng.shuffle(rows)
    return rows


def upper_sample_usage(prompt, count, max_tokens):
    return TokenUsage(sampled=count * max_tokens, prefill_uncached=count * prompt.length)


def observed_sample_usage(response, prompt, count):
    # Ignore cache discounts in the live ledger: actual output length plus an
    # upper estimate for all prefill. This remains conservative across engines.
    return TokenUsage(sampled=sum(len(s.tokens) for s in response.sequences),
                      prefill_uncached=count * prompt.length)


def batch_upper_usage(prompts, rows, args):
    group = args.group_size
    full = group * sum(p.length + generation_limit(r, args) for p, r in zip(prompts, rows, strict=True))
    return TokenUsage(
        sampled=group * sum(generation_limit(r, args) for r in rows) + (group * len(rows) if args.kl_coef else 0),
        prefill_uncached=group * sum(p.length for p in prompts) + (full if args.kl_coef else 0),
        trained=full * args.ppo_epochs,
    )


def apply_reference_shaping(datums, lengths, reference_logprobs, coefficient):
    """Same centered action-token KL reward shaping as Cookbook, discount=0."""
    differences = []
    for datum, length, logprobs in zip(datums, lengths, reference_logprobs, strict=True):
        reference = np.asarray(logprobs[-length:], dtype=np.float64)
        old = np.asarray(datum.loss_fn_inputs["logprobs"].tolist(), dtype=np.float64)[-length:]
        if len(reference) != length or not np.isfinite(reference).all():
            raise ValueError("Reference action logprobs are incomplete/nonfinite")
        differences.append(old - reference)
    average = float(np.concatenate(differences).mean())
    for datum, length, diff in zip(datums, lengths, differences, strict=True):
        advantages = np.asarray(datum.loss_fn_inputs["advantages"].tolist(), dtype=np.float64)
        advantages[-length:] += coefficient * (average - diff)
        datum.loss_fn_inputs["advantages"] = TensorData.from_numpy(advantages.astype(np.float32))
    return average


def action_diagnostics(datums, lengths, outputs):
    differences = []
    for datum, length, output in zip(datums, lengths, outputs, strict=True):
        old = np.asarray(datum.loss_fn_inputs["logprobs"].tolist(), dtype=np.float64)[-length:]
        current = np.asarray(output["logprobs"].tolist(), dtype=np.float64)[-length:]
        if len(current) != length or not np.isfinite(current).all():
            raise ValueError("Nonfinite/incomplete current action logprobs")
        differences.extend(old - current)
    differences = np.asarray(differences)
    ratios = np.exp(-differences)
    if not np.isfinite(ratios).all():
        raise ValueError("Nonfinite PPO probability ratios")
    return {"completion_kl_old_current": float(differences.mean()),
            "completion_ratio_mean": float(ratios.mean()),
            "completion_clip_fraction": float(((ratios < .8) | (ratios > 1.2)).mean())}


def inspect_log_audit(directory):
    from inspect_ai.log import read_eval_log
    expected = {"task": ("ifeval", 541), "inspect_evals/math": ("math500", 500),
                "inspect_evals/mbpp": ("mbpp", 257)}
    files = sorted(Path(directory).glob("*.eval"))
    if len(files) != 3:
        raise RuntimeError("Expected exactly three complete Inspect logs")
    seen, audit = set(), []
    for path in files:
        log = read_eval_log(path)
        name, count = expected[log.eval.task]
        samples = log.samples or []
        if (name in seen or log.status != "success" or log.error is not None
                or len(samples) != count or log.results is None
                or log.results.completed_samples != count or log.results.total_samples != count
                or len({(str(s.id), s.epoch) for s in samples}) != count
                or any(s.error is not None or not s.scores or s.epoch != 1 for s in samples)):
            raise RuntimeError(f"Incomplete/error-containing full evaluation: {path}")
        seen.add(name)
        audit.append({"task": name, "samples": count, "status": log.status,
                      "file": str(path), "input_tokens": sum(u.input_tokens for u in log.stats.model_usage.values()),
                      "output_tokens": sum(u.output_tokens for u in log.stats.model_usage.values())})
    return audit


async def main(args):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    status = {"phase": "initializing", "source_checkpoint": SOURCE, "optimizer_steps": 0,
              "new_run_budget_usd": args.total_budget, "previous_runs_excluded_from_new_run_cap": True}

    def update(**values):
        status.update(values)
        write_json(out / "status.json", status)

    update()
    write_json(out / "config.json", vars(args))
    train, dev = read_rows(Path(args.data_dir) / "train.jsonl"), read_rows(Path(args.data_dir) / "dev.jsonl")
    pools = {name: [r for r in train if r["task"] == name] for name in ("gsm", "math", "if")}
    if len(dev) != 400 or Counter(domain(r) for r in dev) != {"math": 200, "if": 200}:
        raise ValueError("Formal development must contain exactly 200 math + 200 IF questions")
    if {r["prompt_sha256"] for r in train} & {r["prompt_sha256"] for r in dev}:
        raise ValueError("Train/development prompt overlap")
    functions = load_if_functions()
    for row in train + dev:
        if row.get("split") != "train":
            raise ValueError("Every optimization/development row must originate from a source train split")
        if row["task"] == "if":
            prepare_if_label(row["if_label"], functions)
    if args.baseline_results:
        validate_baseline(args.baseline_results, SOURCE.replace("/weights/", "/sampler_weights/"))
        baseline_source = Path(args.baseline_results).parent / "eval_logs" / "sft_results"
        write_json(out / "baseline_log_audit.json", inspect_log_audit(baseline_source))
    source_files = ["train_grpo_formal.py", "formal_grpo_budget.py", "formal_grpo_rewards.py", "prepare_formal_grpo_data.py", "prepare_grpo_data.py",
                    "train_grpo.py", "grpo_rewards.py", "vendor/ai2_if_functions.py",
                    "evaluation/eval_all.py", "evaluation/eval_ifeval.py", "evaluation/eval_math.py",
                    "evaluation/eval_code.py", "evaluation/math_scorer.py", "evaluation/renderer_utils.py"]
    hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in source_files}
    write_json(out / "source_hashes.json", hashes)
    for name in source_files:
        destination = out / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, destination)
    shutil.copyfile(Path(args.data_dir) / "manifest.json", out / "data_manifest.json")
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=(out / "dependencies.txt").open("w"), check=True)
    rates = fetch_model_pricing(MODEL)
    if rates is None:
        raise RuntimeError("Current model pricing unavailable; refusing paid calls")
    write_json(out / "pricing.json", asdict(rates))
    if args.carry_ledger_from:
        source_ledger = Path(args.carry_ledger_from)
        shutil.copyfile(source_ledger, out / "budget_ledger.json")
        write_json(out / "carried_ledger_provenance.json", {"source": str(source_ledger),
            "sha256": hashlib.sha256(source_ledger.read_bytes()).hexdigest(),
            "reason": "All prior attempt costs remain within the same approved new-run budget"})
    ledger = BudgetLedger(rates, args.train_budget, args.total_budget, path=out / "budget_ledger.json")
    for rid, record in ledger.snapshot()["reservations"].items():
        if record["status"] == "pending":
            ledger.settle(rid)
    service, trainer, sampler = None, None, None
    optimizer_steps = iterations = mixed_total = groups_total = failed_batches = 0
    rng = random.Random(args.seed)
    checkpoints, best_macro, best_guarded = [], None, None
    baseline_dev = None
    stale = 0
    stop_reason = "requested_iterations_completed"

    async def request_sample(client, prompt, count, parameters, phase="training", **extra):
        reservation = ledger.reserve(upper_sample_usage(prompt, count, parameters.max_tokens), phase=phase)
        try:
            response = await asyncio.wait_for(client.sample(prompt=prompt, num_samples=count,
                                                           sampling_params=parameters, **extra), args.rpc_timeout)
        except BaseException:
            ledger.settle(reservation)
            raise
        if len(response.sequences) != count:
            ledger.settle(reservation)
            raise RuntimeError("Incomplete sampling response")
        ledger.settle(reservation, observed_sample_usage(response, prompt, count))
        return response

    try:
        service = tinker.ServiceClient(user_metadata={"recipe": "formal_math_if_grpo", "run_name": args.run_name})
        trainer = await asyncio.wait_for(service.create_training_client_from_state(SOURCE, base_model=MODEL), args.rpc_timeout)
        info = trainer.get_info()
        if info.model_data.model_name != MODEL or info.lora_rank != 32:
            raise ValueError("Source checkpoint model/rank differs from expected SFT1250")
        tokenizer = trainer.get_tokenizer()
        renderer = renderers.get_renderer("role_colon", tokenizer)
        reference = await asyncio.wait_for(service.create_sampling_client(model_path=SOURCE.replace("/weights/", "/sampler_weights/"),
                                    base_model=MODEL, retry_config=sampling_retry_config(args.rpc_timeout)), args.rpc_timeout)
        prompt = lambda row: renderer.build_generation_prompt([renderers.Message(role="user", content=prompt_content(row))])
        text = lambda sequence: renderers.get_text_content(renderer.parse_response(sequence.tokens)[0])
        dev_prompts = [prompt(row) for row in dev]
        dev_bound = TokenUsage(prefill_uncached=sum(p.length for p in dev_prompts),
                               sampled=sum(generation_limit(row, args) for row in dev))

        async def evaluate_development(client, label):
            if not ledger.can_reserve(dev_bound):
                raise RuntimeError("Development evaluation budget unavailable")
            scores, predictions = defaultdict(list), []
            for start in range(0, len(dev), args.dev_concurrency):
                rows, prompts = dev[start:start+args.dev_concurrency], dev_prompts[start:start+args.dev_concurrency]
                responses = await asyncio.gather(*[
                    request_sample(client, p, 1, types.SamplingParams(max_tokens=generation_limit(r, args), temperature=0.0,
                        top_p=1.0, stop=renderer.get_stop_sequences(), seed=args.seed + 900000 + start + i))
                    for i, (r, p) in enumerate(zip(rows, prompts, strict=True))], return_exceptions=True)
                for row, response in zip(rows, responses, strict=True):
                    if isinstance(response, BaseException):
                        raise RuntimeError(f"Development sampling failed: {type(response).__name__}") from response
                    answer = text(response.sequences[0])
                    reward = await score_response(row, answer, functions)
                    scores[domain(row)].append(reward)
                    predictions.append({"id": row["id"], "task": row["task"], "response": answer,
                                        "reward": reward, "generated_tokens": len(response.sequences[0].tokens)})
            result = {"label": label, "macro_accuracy": float(np.mean([np.mean(scores[k]) for k in ("math", "if")])),
                      "domains": {k: {"correct": int(sum(v)), "count": len(v), "accuracy": float(np.mean(v))} for k, v in scores.items()},
                      "estimated_usd": ledger.snapshot()["estimated_usd"]}
            write_json(out / f"dev_predictions_{label}.json", predictions)
            with (out / "dev_history.jsonl").open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            LOG.info("DEVELOPMENT %s", result)
            return result

        async def save_checkpoint(step):
            nonlocal best_macro, best_guarded, stale
            name = f"{args.run_name}_step_{step}"
            state = await asyncio.wait_for(trainer.save_state(name=name), args.rpc_timeout)
            weights = await asyncio.wait_for(trainer.save_weights_for_sampler(name=name), args.rpc_timeout)
            score = await evaluate_development(sampler, f"step_{step}")
            guarded = all(score["domains"][k]["accuracy"] >= baseline_dev["domains"][k]["accuracy"] - args.dev_regression_tolerance for k in ("math", "if"))
            item = {"iteration": step, "optimizer_steps": optimizer_steps, "training_state_path": state.path,
                    "checkpoint_path": weights.path, "base_model": MODEL, "renderer_name": "role_colon",
                    "development": score, "regression_guard_passed": guarded, "published": False}
            checkpoints.append(item)
            if best_macro is None or score["macro_accuracy"] > best_macro["development"]["macro_accuracy"]:
                best_macro = item
                stale = 0
            else:
                stale += 1
            if guarded and (best_guarded is None or score["macro_accuracy"] > best_guarded["development"]["macro_accuracy"]):
                best_guarded = item
            write_json(out / "checkpoints.json", checkpoints)
            write_json(out / "best_checkpoint.json", best_guarded or best_macro)
            update(phase="training", last_dev=score, best_iteration=(best_guarded or best_macro)["iteration"],
                   estimated_usd=ledger.snapshot()["estimated_usd"])

        update(phase="baseline_dev", model_id=info.model_id, base_model=MODEL, lora_rank=info.lora_rank)
        baseline_dev = await evaluate_development(reference, "sft_step1250")
        sampler = await asyncio.wait_for(trainer.save_weights_and_get_sampling_client(), args.rpc_timeout)
        for step in range(1, args.steps + 1):
            rows = select_batch(pools, args.groups_per_batch, rng)
            prompts = [prompt(row) for row in rows]
            if not ledger.can_reserve(batch_upper_usage(prompts, rows, args) + dev_bound):
                stop_reason = "training_budget_reserved_for_checkpoint"
                break
            update(phase="training", current_iteration=step, estimated_usd=ledger.snapshot()["estimated_usd"])
            async def rollout_group(row, p, group_index):
                # This backend repeats a supplied seed across num_samples>1.
                # Submit independent requests so every response has its own seed.
                completed = await asyncio.gather(*[
                    request_sample(sampler, p, 1, types.SamplingParams(
                        max_tokens=generation_limit(row, args), temperature=args.temperature, top_p=1.0,
                        stop=renderer.get_stop_sequences(), seed=rollout_seed(args.seed, step, group_index,
                            sample_index, args.groups_per_batch, args.group_size)))
                    for sample_index in range(args.group_size)], return_exceptions=True)
                if any(isinstance(value, BaseException) for value in completed):
                    raise RuntimeError("Incomplete independent rollout group; all request costs accounted")
                return SimpleNamespace(sequences=[value.sequences[0] for value in completed])

            responses = await asyncio.gather(*[rollout_group(row, p, i)
                for i, (row, p) in enumerate(zip(rows, prompts, strict=True))], return_exceptions=True)
            if any(isinstance(r, BaseException) for r in responses):
                failed_batches += 1
                LOG.error("Sampling batch failed; successful and ambiguous costs retained. failed_batches=%s", failed_batches)
                if failed_batches >= args.max_failed_batches:
                    stop_reason = "sampling_failures"
                    break
                continue
            failed_batches = 0
            datums, lengths, per_task, rollouts = [], [], defaultdict(Counter), []
            for row, p, response in zip(rows, prompts, responses, strict=True):
                sequences = response.sequences
                answers = [text(s) for s in sequences]
                rewards = [await score_response(row, answer, functions) for answer in answers]
                advantages = normalized_advantages(rewards)
                mixed = bool(np.any(advantages))
                task_stats = per_task[row["task"]]
                task_stats.update(groups=1, mixed_groups=int(mixed), completions=len(sequences), reward_sum=sum(rewards),
                                  generated_tokens=sum(len(s.tokens) for s in sequences),
                                  truncated=sum(s.stop_reason == "length" for s in sequences),
                                  distinct_completions=len({tuple(s.tokens) for s in sequences}))
                rollouts.append({"iteration": step, "id": row["id"], "task": row["task"], "rewards": rewards,
                                 "responses": answers, "generated_lengths": [len(s.tokens) for s in sequences]})
                if mixed:
                    for sequence, advantage in zip(sequences, advantages, strict=True):
                        datums.append(build_datum(p.to_ints(), list(sequence.tokens), sequence.logprobs, float(advantage)))
                        lengths.append(len(sequence.tokens))
            with (out / "rollouts.jsonl").open("a") as stream:
                for row in rollouts:
                    stream.write(json.dumps(row, ensure_ascii=True) + "\n")
            if sum(v["distinct_completions"] for v in per_task.values()) <= len(rows):
                raise RuntimeError("All rollout groups have identical completions; refusing ineffective training")
            reference_kl, optimization = None, []
            if datums:
                if args.kl_coef:
                    full_inputs = [d.model_input.append_int(int(d.loss_fn_inputs["target_tokens"].tolist()[-1])) for d in datums]
                    references = await asyncio.gather(*[
                        request_sample(reference, p, 1, types.SamplingParams(max_tokens=1, temperature=0), include_prompt_logprobs=True)
                        for p in full_inputs], return_exceptions=True)
                    if any(isinstance(r, BaseException) for r in references):
                        raise RuntimeError("Reference scoring incomplete; no optimizer update submitted for this batch")
                    reference_kl = apply_reference_shaping(datums, lengths, [r.prompt_logprobs for r in references], args.kl_coef)
                for datum, length in zip(datums, lengths, strict=True):
                    datum.loss_fn_inputs.pop("mask")
                    values = np.asarray(datum.loss_fn_inputs["advantages"].tolist(), dtype=np.float32) / length
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite action advantages")
                    datum.loss_fn_inputs["advantages"] = TensorData.from_numpy(values)
                tokens = sum(d.model_input.length for d in datums)
                for epoch in range(args.ppo_epochs):
                    reservation = ledger.reserve(TokenUsage(trained=tokens))
                    try:
                        fb = await asyncio.wait_for(trainer.forward_backward(datums, loss_fn="ppo",
                            loss_fn_config={"clip_low_threshold": .8, "clip_high_threshold": 1.2}), args.rpc_timeout)
                    except BaseException:
                        ledger.settle(reservation)
                        raise
                    ledger.settle(reservation, TokenUsage(trained=tokens))
                    diagnostics = action_diagnostics(datums, lengths, fb.loss_fn_outputs)
                    # Never resubmit an ambiguous optimizer step.
                    await asyncio.wait_for(trainer.optim_step(types.AdamParams(learning_rate=args.lr, beta1=.9, beta2=.95, eps=1e-8)), args.rpc_timeout)
                    optimizer_steps += 1
                    optimization.append({"epoch": epoch + 1, **diagnostics, "loss_metrics": dict(fb.metrics)})
                sampler = await asyncio.wait_for(trainer.save_weights_and_get_sampling_client(), args.rpc_timeout)
            iterations = step
            mixed = sum(v["mixed_groups"] for v in per_task.values())
            mixed_total += mixed
            groups_total += len(rows)
            for values in per_task.values():
                values["mean_reward"] = values["reward_sum"] / values["completions"]
            metric = {"iteration": step, "optimizer_steps": optimizer_steps, "tasks": per_task,
                      "mixed_groups": mixed, "groups": len(rows), "reference_kl": reference_kl,
                      "optimization": optimization, "estimated_usd": ledger.snapshot()["estimated_usd"]}
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metric) + "\n")
            LOG.info("GRPO step=%s updates=%s mixed=%s/%s rewards=%s cost=$%.4f", step, optimizer_steps,
                     mixed, len(rows), {k: round(v["mean_reward"], 4) for k, v in per_task.items()}, metric["estimated_usd"])
            update(phase="training", iteration=step, optimizer_steps=optimizer_steps, mixed_groups=mixed,
                   task_metrics=per_task, reference_kl=reference_kl, estimated_usd=metric["estimated_usd"])
            if step % args.save_every == 0:
                await save_checkpoint(step)
                if step >= args.min_steps and stale >= args.patience:
                    stop_reason = "development_patience_exhausted"
                    break
        if not optimizer_steps:
            raise RuntimeError("No optimizer update occurred")
        if not checkpoints or checkpoints[-1]["iteration"] != iterations:
            await save_checkpoint(iterations)
        selected = best_guarded or best_macro
        write_json(out / "training_summary.json", {"source_checkpoint": SOURCE, "baseline_development": baseline_dev,
            "iterations": iterations, "optimizer_steps": optimizer_steps, "mixed_groups": mixed_total, "total_groups": groups_total,
            "stop_reason": stop_reason, "best_trained_checkpoint": selected, "best_macro_checkpoint": best_macro,
            "selection_regression_guard_used": best_guarded is not None, "budget": ledger.snapshot(),
            "algorithm": "Group population-std advantages, tokenwise clipped PPO, sequence-mean reduction, frozen1250 centeredKL reward shaping"})
        update(phase="awaiting_full_evaluation", checkpoint_path=selected["checkpoint_path"])
        # Full evaluation is a separate resumable local entry point: it uses the
        # same durable ledger and requires an isolated code execution preflight.
    except BaseException as exc:
        update(phase="failed", error_type=type(exc).__name__, optimizer_steps=optimizer_steps)
        write_json(out / "error.json", {"type": type(exc).__name__, "message": str(exc).replace(os.environ.get("TINKER_API_KEY", "__NO_KEY__"), "[REDACTED]")[:1500]})
        if trainer is not None and optimizer_steps:
            try:
                name = f"{args.run_name}_recovery_{optimizer_steps}_{int(time.time())}"
                state = await asyncio.wait_for(trainer.save_state(name=name), 60)
                weights = await asyncio.wait_for(trainer.save_weights_for_sampler(name=name), 60)
                write_json(out / "recovery_checkpoint.json", {"training_state_path": state.path,
                    "checkpoint_path": weights.path, "confirmed_optimizer_steps": optimizer_steps})
            except BaseException as recovery_error:
                write_json(out / "recovery_error.json", {"type": type(recovery_error).__name__})
        raise
    finally:
        if service is not None:
            try:
                await asyncio.wait_for(service.close("success" if status["phase"] != "failed" else "errored",
                    detail="Formal GRPO training ended; checkpoint preserved"), 30)
            except BaseException as exc:
                write_json(out / "session_close_error.json", {"type": type(exc).__name__})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/grpo_formal_20261206")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--carry-ledger-from", default=None,
                        help="Preserve paid exposure from a stopped attempt within the same $50 cap")
    parser.add_argument("--baseline-results", default="outputs/grpo_step1250_20261204_mixed/sft_results.json")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--groups-per-batch", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--math-max-tokens", type=int, default=4096)
    parser.add_argument("--if-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--kl-coef", type=float, default=.03)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--min-steps", type=int, default=80)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--dev-regression-tolerance", type=float, default=.02)
    parser.add_argument("--dev-concurrency", type=int, default=32)
    parser.add_argument("--rpc-timeout", type=int, default=300)
    parser.add_argument("--max-failed-batches", type=int, default=3)
    parser.add_argument("--train-budget", type=float, default=38)
    parser.add_argument("--total-budget", type=float, default=50)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    for key in ("steps", "groups_per_batch", "group_size", "ppo_epochs", "math_max_tokens", "if_max_tokens", "save_every",
                "min_steps", "patience", "dev_concurrency", "rpc_timeout", "max_failed_batches"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.groups_per_batch % 4 or args.group_size < 2:
        parser.error("Require groups-per-batch divisible by4 and group-size>=2")
    if not 0 < args.train_budget < args.total_budget <= 50:
        parser.error("Require 0 < training budget < total budget <= approved NEW-run $50")
    for key in ("lr", "temperature"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"{key} must be finite and positive")
    if not math.isfinite(args.kl_coef) or args.kl_coef < 0 or not 0 <= args.dev_regression_tolerance <= 1:
        parser.error("Invalid KL coefficient/development tolerance")
    return args


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
