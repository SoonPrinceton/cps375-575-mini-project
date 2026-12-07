"""Finish the formal GRPO run with one full, budgeted three-task evaluation.

Can wait alongside training. The training ledger is opened only AFTER training
ends. MBPP execution requires the verified macOS Seatbelt adapter; no fallback.
"""
import argparse
import asyncio
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

import certifi
import tinker
from tinker_cookbook.utils.cost_estimation import TokenCostRates, TokenUsage

from formal_grpo_budget import BudgetLedger
from macos_grpo_sandbox import hardened_local_sandbox
from train_grpo import MODEL, SOURCE, validate_baseline, write_json
from train_grpo_formal import inspect_log_audit, observed_sample_usage, upper_sample_usage


async def main(args):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    out = Path(args.run_dir)
    print("EVALUATION_WATCHER_STARTED", str(out), flush=True)
    deadline = time.monotonic() + args.wait_timeout
    previous_phase = None
    while True:
        status_path = out / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        phase = status.get("phase")
        if phase != previous_phase:
            print("TRAINING_PHASE", phase, flush=True)
            previous_phase = phase
        if phase == "complete":
            print("Formal evaluation already complete", flush=True)
            return
        if phase == "failed":
            raise RuntimeError("Training failed; refusing evaluation of an unspecified checkpoint")
        if phase == "evaluation_failed":
            raise RuntimeError("Previous evaluation failed; inspect its error before restarting")
        if phase == "awaiting_full_evaluation":
            break
        if not args.wait_for_training or time.monotonic() > deadline:
            raise RuntimeError(f"Training is not ready for evaluation: {phase}")
        await asyncio.sleep(10)
    # Keep this handle alive until process exit. Duplicate background launches
    # must never open independent writers on the same budget ledger.
    evaluation_lock = (out / "evaluation.lock").open("a+")
    try:
        fcntl.flock(evaluation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another evaluation worker owns this run", flush=True)
        return
    config = json.loads((out / "config.json").read_text())
    selected = json.loads((out / "best_checkpoint.json").read_text())
    rates = TokenCostRates(**json.loads((out / "pricing.json").read_text()))
    ledger = BudgetLedger(rates, config["train_budget"], config["total_budget"], path=out / "budget_ledger.json")
    if ledger.snapshot()["pending_reserved_usd"]:
        raise RuntimeError("Training has unresolved pending reservations")
    source_sampler = SOURCE.replace("/weights/", "/sampler_weights/")
    baseline_path = Path(config["baseline_results"])
    baseline = validate_baseline(baseline_path, source_sampler)
    shutil.copyfile(baseline_path, out / "sft_results.json")
    write_json(out / "baseline_reuse.json", {"source": str(baseline_path),
        "sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(), "same_checkpoint_settings_evaluator_sources": True})
    replay = out / "baseline_mbpp_sandbox_replay.json"
    replay_deadline = time.monotonic() + 600
    while not replay.exists() and args.wait_for_training and time.monotonic() < replay_deadline:
        await asyncio.sleep(5)
    if not replay.exists():
        raise RuntimeError("Protected baseline MBPP replay is required before comparable evaluation")
    compatibility = json.loads(replay.read_text())
    # The replay producer supplies these explicit integrity checks. Do not infer
    # compatibility merely from the aggregate accuracy.
    if not compatibility.get("all_flags_match") or compatibility.get("samples") != 257:
        raise RuntimeError("Protected baseline MBPP replay did not match the cached baseline")
    replay_log = Path(compatibility["baseline_log"])
    if (hashlib.sha256(replay_log.read_bytes()).hexdigest() != compatibility["baseline_log_sha256"]
            or hashlib.sha256(Path("macos_grpo_sandbox.py").read_bytes()).hexdigest() != compatibility["helper_sha256"]
            or hashlib.sha256(Path(compatibility["official_scorer_path"]).read_bytes()).hexdigest() != compatibility["official_scorer_file_sha256"]
            or compatibility.get("original_correct") != 202):
        raise RuntimeError("Protected baseline replay provenance changed")
    from evaluation.eval_all import MAX_TOKENS, run_core
    status.update(phase="full_evaluation", checkpoint_path=selected["checkpoint_path"])
    write_json(out / "status.json", status)
    source_files = ["evaluate_grpo_formal.py", "macos_grpo_sandbox.py", "formal_grpo_budget.py",
                    "replay_formal_mbpp_baseline.py", "evaluation/eval_all.py", "evaluation/eval_ifeval.py",
                    "evaluation/eval_math.py", "evaluation/eval_code.py", "evaluation/math_scorer.py", "evaluation/renderer_utils.py"]
    source_hashes = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in source_files}
    write_json(out / "evaluation_source_hashes.json", source_hashes)
    for name in source_files:
        destination = out / "evaluation_source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, destination)
    original_sample = tinker.SamplingClient.sample
    events, callback_errors, calls = [], [], []
    lock = threading.Lock()

    def guarded_sample(client, prompt, num_samples, sampling_params, **extra):
        rid = ledger.reserve(upper_sample_usage(prompt, num_samples, sampling_params.max_tokens), phase="evaluation")
        event = threading.Event()
        with lock:
            events.append(event)
            calls.append(rid)
        try:
            future = original_sample(client, prompt=prompt, num_samples=num_samples, sampling_params=sampling_params, **extra)
        except BaseException:
            ledger.settle(rid)
            event.set()
            raise

        def settle(completed):
            try:
                try:
                    response = completed.result()
                except BaseException:
                    ledger.settle(rid)
                else:
                    if len(response.sequences) != num_samples:
                        ledger.settle(rid)
                    else:
                        ledger.settle(rid, observed_sample_usage(response, prompt, num_samples))
            except BaseException as exc:
                with lock:
                    callback_errors.append(type(exc).__name__)
            finally:
                event.set()

        future.future().add_done_callback(settle)
        return future

    tinker.SamplingClient.sample = guarded_sample
    try:
        async with hardened_local_sandbox(max_parallel=8) as attestation:
            write_json(out / "code_sandbox_attestation.json", attestation)
            _, task_results = await run_core(base_model=MODEL, checkpoint_path=selected["checkpoint_path"],
                renderer_name="role_colon", temperature=0.0, top_p=1.0, limit=None,
                log_dir=str(out / "eval_logs" / "grpo_results"), verbose=False)
        write_json(out / "code_sandbox_attestation.json", attestation)
        until = time.monotonic() + 30
        while not all(event.is_set() for event in events) and time.monotonic() < until:
            await asyncio.sleep(.05)
        if not all(event.is_set() for event in events) or callback_errors:
            raise RuntimeError(f"Evaluation accounting incomplete: {callback_errors}")
        result = {"checkpoint_path": selected["checkpoint_path"], "base_model": MODEL,
                  "settings": {"renderer_name": "role_colon", "temperature": 0.0, "top_p": 1.0,
                               "max_tokens": MAX_TOKENS, "limit": None}, **task_results}
        write_json(out / "grpo_results.json", result)
        audit = inspect_log_audit(out / "eval_logs" / "grpo_results")
        write_json(out / "evaluation_verification.json", {"audit": audit, "sampling_requests": len(calls),
            "all_settlement_callbacks_complete": True, "baseline_protected_replay_matches": True})
        metric_names = {"ifeval": "google/IFEval/final_acc", "math500": "math500/accuracy", "mbpp": "mbpp/accuracy"}
        scores = {task: {"sft_percent": baseline[task]["metrics"][key] * 100,
                         "grpo_percent": result[task]["metrics"][key] * 100,
                         "delta_percentage_points": (result[task]["metrics"][key] - baseline[task]["metrics"][key]) * 100}
                  for task, key in metric_names.items()}
        means = {label: sum(row[label] for row in scores.values()) / 3 for label in ("sft_percent", "grpo_percent")}
        write_json(out / "comparison.json", {"sft_checkpoint": source_sampler,
            "grpo_checkpoint": selected["checkpoint_path"], "scores": scores, "means": means,
            "selection": "Balanced independent train-derived math+IF development; full three-task evaluation after checkpoint selection",
            "code_reward_during_training": False,
            "sft_code_flags_unchanged_under_protected_execution": True})
        inputs = sum(row["input_tokens"] for row in audit)
        outputs = sum(row["output_tokens"] for row in audit)
        write_json(out / "cost_summary.json", {"new_run_budget_usd": config["total_budget"],
            "ledger": ledger.snapshot(), "new_evaluation_input_tokens": inputs, "new_evaluation_output_tokens": outputs,
            "new_evaluation_token_estimate_range_usd": [
                (inputs*rates.cached_prefill_usd_per_million + outputs*rates.sample_usd_per_million)/1e6,
                (inputs*rates.prefill_usd_per_million + outputs*rates.sample_usd_per_million)/1e6],
            "note": "Live ledger ignores all cache discounts and retains bounds for ambiguous failures. Estimates are not the final invoice. Previous experiments are outside this new-run cap."})
        status.update(phase="complete", estimated_usd=ledger.snapshot()["estimated_usd"],
                      checkpoint_path=selected["checkpoint_path"], full_evaluation_verified=True)
        write_json(out / "status.json", status)
        print(json.dumps({"comparison": scores, "means": means, "estimated_usd": ledger.snapshot()["estimated_usd"]}, indent=2), flush=True)
    except BaseException as exc:
        status.update(phase="evaluation_failed", evaluation_error_type=type(exc).__name__)
        write_json(out / "status.json", status)
        message = str(exc).replace(os.environ.get("TINKER_API_KEY", "__NO_KEY__"), "[REDACTED]")
        write_json(out / "evaluation_error.json", {"type": type(exc).__name__, "message": message[:1500]})
        raise
    finally:
        tinker.SamplingClient.sample = original_sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/grpo_formal_step1250_20261206")
    parser.add_argument("--wait-for-training", action="store_true")
    parser.add_argument("--wait-timeout", type=int, default=14400)
    asyncio.run(main(parser.parse_args()))
