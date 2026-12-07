"""Independently verify a COMPLETED formal GRPO run without paid/model calls.

Reads saved records and Inspect logs; never grades responses again or executes
their code. Only the final_verification.json output is written, after the run's
status says complete. Run this after evaluate_grpo_formal.py has finished.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-9B-Base"
SOURCE = "tinker://c13ae19c-4793-58d4-95b2-53c855738211:train:0/sampler_weights/balanced_20k_step_1250"
COUNTS = {"ifeval": 541, "math500": 500, "mbpp": 257}
LIMITS = {"ifeval": 1024, "math500": 4096, "mbpp": 4096}
TASKS = {"task": "ifeval", "inspect_evals/ifeval": "ifeval",
         "inspect_evals/math": "math500", "inspect_evals/mbpp": "mbpp"}
USAGE_FIELDS = ("sampled", "prefill_cached", "prefill_uncached", "trained")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def read_json(value):
    return json.loads(path(value).read_text(encoding="utf-8"))


def rows(value):
    with path(value).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(value):
    return hashlib.sha256(path(value).read_bytes()).hexdigest()


def canonical(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json", exclude_none=True)
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def close(a, b, label):
    require(isinstance(a, (int, float)) and isinstance(b, (int, float))
            and math.isfinite(a) and math.isfinite(b)
            and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10), label)


def prompt_hash(question):
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question).casefold()).strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def stderr(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))


def if_metrics(samples):
    n = len(samples)
    total = sum(s["num_instructions"] for s in samples)
    result = {}
    for kind in ("strict", "loose"):
        flags = [int(s["prompt_" + kind]) for s in samples]
        result["prompt_" + kind + "_acc"] = sum(flags) / n
        result["prompt_" + kind + "_stderr"] = stderr(flags)
        mean = sum(s["inst_" + kind] for s in samples) / total
        influence = [s["inst_" + kind] - mean * s["num_instructions"] for s in samples]
        result["inst_" + kind + "_acc"] = mean
        result["inst_" + kind + "_stderr"] = math.sqrt(n / (n - 1) * sum(v * v for v in influence)) / total
    result["final_acc"] = sum(result[k + "_acc"] for k in
                              ("prompt_strict", "prompt_loose", "inst_strict", "inst_loose")) / 4
    # Cluster influence for the combined ratio/mean estimator, algebraically
    # reduced rather than invoking Inspect's metric implementation.
    influence = [0.25 * (s["inst_strict"] + s["inst_loose"])
                 + 0.25 * (s["prompt_strict"] + s["prompt_loose"]) * total / n
                 - result["final_acc"] * s["num_instructions"] for s in samples]
    result["final_stderr"] = math.sqrt(n / (n - 1) * sum(v * v for v in influence)) / total
    return result


def check_if_score(value, identifier):
    names = {"prompt_level_strict", "prompt_level_loose", "num_instructions",
             "inst_level_strict", "inst_level_loose"}
    require(isinstance(value, dict) and set(value) == names, f"IFEval score schema: {identifier}")
    require(type(value["num_instructions"]) is int and value["num_instructions"] > 0,
            f"IFEval instruction count: {identifier}")
    for mode in ("strict", "loose"):
        require(type(value["prompt_level_" + mode]) is bool
                and type(value["inst_level_" + mode]) is int
                and 0 <= value["inst_level_" + mode] <= value["num_instructions"],
                f"IFEval score value: {identifier}")
        require(value["prompt_level_" + mode] == (value["inst_level_" + mode] == value["num_instructions"]),
                f"IFEval prompt/instruction inconsistency: {identifier}")
    # Do not impose strict <= loose. The pinned evaluator constructs checkers
    # independently for the two passes, and some inputs trigger random defaults
    # (e.g. a nonalphabetic letter in LetterFrequencyChecker). Saved official
    # counts can therefore be nonmonotonic even though loose includes the raw
    # response. Preserve and report those flags instead of changing scoring.
    return {"id": str(identifier), "prompt_strict": value["prompt_level_strict"],
            "prompt_loose": value["prompt_level_loose"], "num_instructions": value["num_instructions"],
            "inst_strict": value["inst_level_strict"], "inst_loose": value["inst_level_loose"]}


def model_inputs(sample):
    result = []
    for message in sample.messages:
        if message.role in ("system", "user"):
            content = message.content
            if isinstance(content, list):
                content = [v.model_dump(mode="json", exclude_none=True) if hasattr(v, "model_dump") else v for v in content]
            result.append({"role": message.role, "content": content})
    require(bool(result), f"No recorded user/system model input: {sample.id}")
    return result


def audit_logs(directory, exported):
    from inspect_ai.log import read_eval_log

    files = sorted(path(directory).glob("*.eval"))
    require(len(files) == 3, f"Expected exactly three raw Inspect logs: {directory}")
    audited, raw_samples = {}, {}
    for filename in files:
        log = read_eval_log(filename)
        task = TASKS.get(log.eval.task)
        require(task in COUNTS and task not in audited, f"Unexpected/duplicate task: {filename.name}")
        samples = log.samples or []
        expected = COUNTS[task]
        require(log.status == "success" and log.error is None and log.results is not None
                and log.results.completed_samples == expected and log.results.total_samples == expected
                and len(samples) == expected, f"Incomplete raw log: {filename.name}")
        require(len({str(s.id) for s in samples}) == expected
                and all(s.epoch == 1 and s.error is None and len(s.scores or {}) == 1 for s in samples),
                f"Sample errors/IDs/epochs/scores: {filename.name}")
        generated = log.eval.model_generate_config
        for key, wanted in (("temperature", 0), ("top_p", 1), ("max_tokens", LIMITS[task])):
            close(getattr(generated, key), wanted, f"Generation config differs: {task}/{key}")
        flags, input_hashes, target_hashes = {}, {}, {}
        if_diagnostics = {"strict_greater_than_loose_ids": [], "letter_frequency_constraints": 0,
                          "nonalphabetic_or_invalid_letter_constraints": 0,
                          "nonalphabetic_or_invalid_letter_sample_ids": []}
        for sample in samples:
            identifier = str(sample.id)
            score = next(iter(sample.scores.values())).value
            if task == "ifeval":
                flags[identifier] = check_if_score(score, identifier)
                if score["inst_level_strict"] > score["inst_level_loose"]:
                    if_diagnostics["strict_greater_than_loose_ids"].append(identifier)
                metadata = sample.metadata or {}
                arguments = metadata.get("kwargs", {})
                invalid = False
                for index, instruction in enumerate(metadata.get("instruction_id_list", [])):
                    if instruction != "keywords:letter_frequency":
                        continue
                    if_diagnostics["letter_frequency_constraints"] += 1
                    parameters = (arguments[index] if isinstance(arguments, list)
                                  else arguments.get(str(index), arguments.get(index, {})))
                    letter = parameters.get("letter")
                    if not (isinstance(letter, str) and len(letter) == 1
                            and len(letter.lower()) == 1 and "a" <= letter.lower() <= "z"):
                        if_diagnostics["nonalphabetic_or_invalid_letter_constraints"] += 1
                        invalid = True
                if invalid:
                    if_diagnostics["nonalphabetic_or_invalid_letter_sample_ids"].append(identifier)
            else:
                require(score in ("C", "I"), f"Unexpected correctness score: {task}/{identifier}")
                flags[identifier] = {"id": identifier, "correct": score == "C"}
            input_hashes[identifier] = value_hash(model_inputs(sample))
            target = sample.target
            if task == "ifeval":
                target = {"target": target, "instruction_id_list": sample.metadata["instruction_id_list"],
                          "kwargs": sample.metadata["kwargs"]}
            target_hashes[identifier] = value_hash(target)
        exported_samples = exported[task]["samples"]
        require(len(exported_samples) == expected and len({str(s["id"]) for s in exported_samples}) == expected,
                f"Export sample count/IDs: {task}")
        export_flags = {str(s["id"]): {**s, "id": str(s["id"])} for s in exported_samples}
        require(export_flags == flags, f"Export flags do not match raw logs: {task}")
        computed = if_metrics(list(flags.values())) if task == "ifeval" else {
            "accuracy": sum(s["correct"] for s in flags.values()) / expected,
            "stderr": stderr([int(s["correct"]) for s in flags.values()]),
        }
        report_metrics = {k.rsplit("/", 1)[-1]: v for k, v in exported[task]["metrics"].items()}
        require(set(report_metrics) == set(computed), f"Unexpected exported metric names: {task}")
        require(len(log.results.scores) == 1, f"Unexpected raw aggregate scorer count: {task}")
        log_metrics = {k.rsplit("/", 1)[-1]: v.value for k, v in log.results.scores[0].metrics.items()}
        require(set(log_metrics) == set(computed), f"Unexpected raw aggregate metric names: {task}")
        for metric, value in computed.items():
            close(report_metrics[metric], value, f"Export metric mismatch: {task}/{metric}")
            close(log_metrics[metric], value, f"Raw aggregate mismatch: {task}/{metric}")
        audited[task] = {"file": str(filename), "sha256": sha(filename), "status": log.status,
                         "samples": expected, "epochs": [1], "sample_errors": 0,
                         "missing_scores": 0, "metrics_recomputed": computed,
                         "task_version": str(log.eval.task_version),
                         "input_tokens": sum(u.input_tokens for u in log.stats.model_usage.values()),
                         "output_tokens": sum(u.output_tokens for u in log.stats.model_usage.values()),
                         "prompt_hashes": input_hashes, "target_hashes": target_hashes}
        if task == "ifeval":
            if_diagnostics["strict_greater_than_loose_count"] = len(if_diagnostics["strict_greater_than_loose_ids"])
            if_diagnostics["invalid_letter_sample_count"] = len(if_diagnostics["nonalphabetic_or_invalid_letter_sample_ids"])
            audited[task]["scorer_diagnostics"] = if_diagnostics
        raw_samples[task] = {str(s.id): s for s in samples}
    require(set(audited) == set(COUNTS), "Missing raw benchmark task")
    return audited, raw_samples


def audit_sources(out, config):
    verified = {}
    for record, snapshot in (("source_hashes.json", "source_snapshot"),
                             ("evaluation_source_hashes.json", "evaluation_source_snapshot")):
        hashes = read_json(out / record)
        require(bool(hashes), f"Missing source provenance: {record}")
        for filename, expected in hashes.items():
            require(not Path(filename).is_absolute() and ".." not in Path(filename).parts,
                    "Expected repository-relative source snapshot paths")
            require(sha(filename) == expected, f"Live source hash changed: {filename}")
            require(sha(out / snapshot / filename) == expected, f"Source snapshot hash mismatch: {filename}")
        verified[record] = len(hashes)
    data_directory = path(config["data_dir"])
    manifest = read_json(out / "data_manifest.json")
    require(manifest == read_json(data_directory / "manifest.json"), "Prepared-data manifest changed")
    require(sha("prepare_formal_grpo_data.py") == manifest["preparation_source_sha256"], "Preparation source changed")
    require(sha(manifest["if_verifier"]["local_path"]) == manifest["if_verifier"]["sha256"]
            == "9a0912f3475ce3b48b82b017bebb6f31bad443a2699e4277d7739bffe1f16f19",
            "Pinned IF verifier changed")
    mathematical_sources = {r["dataset"]: r for r in manifest["math_source_provenance"]}
    for source in [manifest["source_math_manifest"], *manifest["source_math_files"]]:
        require(sha(source["path"]) == source["sha256"], "Mathematical source file changed")
    datasets = {}
    for split in ("train", "dev"):
        filename = data_directory / (split + ".jsonl")
        metadata = manifest["pools"][split]
        require(sha(filename) == metadata["sha256"], f"Prepared {split} bytes changed")
        data = list(rows(filename))
        require(len(data) == metadata["rows"] and Counter(r["task"] for r in data) == metadata["task_counts"],
                f"Prepared {split} counts changed")
        require([r["id"] for r in data] == metadata["ids"]
                and [r["prompt_sha256"] for r in data] == metadata["prompt_sha256"], f"Prepared {split} membership changed")
        indexed = {}
        hashes = set()
        for row in data:
            key = (row["task"], str(row["id"]))
            require(row["task"] in ("gsm", "math", "if") and row["split"] == "train"
                    and key not in indexed, f"Invalid source split/duplicate ID in {split}")
            require(prompt_hash(row["question"]) == row["prompt_sha256"], f"Prompt hash changed: {key}")
            require(row["prompt_sha256"] not in hashes, f"Duplicate prompt within {split}")
            if row["task"] == "if":
                require(row["source"] == manifest["if_source"]["dataset"]
                        and type(row["source_id"]) is int
                        and 0 <= row["source_id"] < manifest["if_source"]["count"]
                        and row["id"] == f"rlvr_if_train:{row['source_id']}", "IF source row range/ID mismatch")
            else:
                source = mathematical_sources[row["source"]]
                require(source["split"] == "train" and type(row["source_id"]) is int,
                        "Mathematical source row is not indexed in a train split")
                count = source["count"] if row["task"] == "gsm" else source["source_counts"][row["config"]]
                expected_id = (f"gsm8k:train:{row['source_id']}" if row["task"] == "gsm" else
                               f"hendrycks_math:{row['config']}:train:{row['source_id']}")
                require(0 <= row["source_id"] < count and row["id"] == expected_id,
                        "Mathematical source row range/ID mismatch")
            indexed[key] = row
            hashes.add(row["prompt_sha256"])
        datasets[split] = {"rows": indexed, "hashes": hashes}
    require(not datasets["train"]["hashes"] & datasets["dev"]["hashes"], "Train/dev prompt overlap")
    require(len(datasets["dev"]["rows"]) == 400, "Expected independent development400")
    return verified, datasets, manifest


def audit_development(out, config, datasets):
    checkpoints = read_json(out / "checkpoints.json")
    summary = read_json(out / "training_summary.json")
    best = read_json(out / "best_checkpoint.json")
    history = list(rows(out / "dev_history.jsonl"))
    by_label = {r["label"]: r for r in history}
    require(len(history) == len(by_label) == len(checkpoints) + 1, "Development history count/labels differ")
    dev_rows = datasets["dev"]["rows"]
    for label, reported in by_label.items():
        predictions = read_json(out / f"dev_predictions_{label}.json")
        require(len(predictions) == len(dev_rows), f"Development predictions incomplete: {label}")
        require({(r["task"], str(r["id"])) for r in predictions} == set(dev_rows), f"Development membership: {label}")
        domains = defaultdict(list)
        for row in predictions:
            require(row["reward"] in (0, 1), f"Nonbinary development reward: {label}")
            limit = config["if_max_tokens"] if row["task"] == "if" else config["math_max_tokens"]
            require(type(row["generated_tokens"]) is int and 0 <= row["generated_tokens"] <= limit,
                    f"Development token range: {label}")
            domains["if" if row["task"] == "if" else "math"].append(row["reward"])
        for domain in ("math", "if"):
            values, record = domains[domain], reported["domains"][domain]
            require(len(values) == record["count"] == 200 and sum(values) == record["correct"], "Development domain counts")
            close(sum(values) / len(values), record["accuracy"], "Development domain accuracy")
        close(reported["macro_accuracy"], sum(reported["domains"][d]["accuracy"] for d in ("math", "if")) / 2,
              "Development macro average")
    baseline = by_label["sft_step1250"]
    require(summary["baseline_development"] == baseline, "Baseline development summary differs")
    require(checkpoints and len({c["iteration"] for c in checkpoints}) == len(checkpoints), "Checkpoint iterations")
    require([c["iteration"] for c in checkpoints] == sorted(c["iteration"] for c in checkpoints), "Checkpoint chronology")
    for checkpoint in checkpoints:
        require(checkpoint["development"] == by_label[f"step_{checkpoint['iteration']}"], "Checkpoint dev record differs")
        guarded = all(checkpoint["development"]["domains"][d]["accuracy"]
                      >= baseline["domains"][d]["accuracy"] - config["dev_regression_tolerance"]
                      for d in ("math", "if"))
        require(checkpoint["regression_guard_passed"] is guarded, "Checkpoint regression guard differs")
    guarded = [c for c in checkpoints if c["regression_guard_passed"]]
    criterion = lambda c: c["development"]["macro_accuracy"]
    chosen = max(guarded or checkpoints, key=criterion)
    require(chosen == best == summary["best_trained_checkpoint"], "Selected checkpoint is not the declared guarded macro optimum")
    require(max(checkpoints, key=criterion) == summary["best_macro_checkpoint"], "Best macro checkpoint differs")
    require(summary["selection_regression_guard_used"] is bool(guarded), "Selection guard summary differs")
    require(1 <= chosen["iteration"] <= summary["iterations"]
            and chosen["checkpoint_path"].replace("/sampler_weights/", "/weights/") == chosen["training_state_path"],
            "Chosen checkpoint state/sampler name or iteration differs")
    return summary, {"checkpoint": chosen["checkpoint_path"], "iteration": chosen["iteration"],
                     "optimizer_steps": chosen["optimizer_steps"], "criterion": "earliest maximum macro among guarded checkpoints; otherwise maximum macro",
                     "regression_guard_used": bool(guarded), "development_evaluations": len(history),
                     "baseline_macro": baseline["macro_accuracy"], "selected_macro": criterion(chosen)}


def audit_rollouts(out, config, datasets, summary):
    metrics = list(rows(out / "metrics.jsonl"))
    indexed = {r["iteration"]: r for r in metrics}
    require(len(indexed) == len(metrics) and list(indexed) == sorted(indexed), "Training metric iterations")
    actual = defaultdict(lambda: defaultdict(Counter))
    iteration_ids = defaultdict(set)
    used = defaultdict(set)
    for row in rows(out / "rollouts.jsonl"):
        step, task = row["iteration"], row["task"]
        key = (task, str(row["id"]))
        require(type(step) is int and 1 <= step <= summary["iterations"] <= config["steps"] and step in indexed,
                "Rollout iteration outside confirmed training range")
        require(key in datasets["train"]["rows"] and key not in datasets["dev"]["rows"], "Rollout ID outside training pool")
        source = datasets["train"]["rows"][key]
        ph = source["prompt_sha256"]
        require(ph not in iteration_ids[step], "Duplicate rollout prompt within a batch")
        iteration_ids[step].add(ph)
        used[task].add(ph)
        rewards, responses, lengths = row["rewards"], row["responses"], row["generated_lengths"]
        require(len(rewards) == len(responses) == len(lengths) == config["group_size"] == 8,
                "Incomplete eight-response rollout group")
        limit = config["if_max_tokens"] if task == "if" else config["math_max_tokens"]
        require(all(v in (0, 1) for v in rewards) and all(isinstance(v, str) for v in responses)
                and all(type(v) is int and 0 <= v <= limit for v in lengths), "Rollout rewards/text/token ranges")
        actual[step][task].update(groups=1, mixed_groups=int(min(rewards) < max(rewards)),
                                  completions=8, reward_sum=sum(rewards), generated_tokens=sum(lengths))
    optimizer_steps = 0
    mixed_total = groups_total = 0
    for step, metric in indexed.items():
        task_counts = {task: actual[step][task]["groups"] for task in ("if", "gsm", "math")}
        require(task_counts == {"if": config["groups_per_batch"] // 2,
                                "gsm": config["groups_per_batch"] // 4,
                                "math": config["groups_per_batch"] // 4}, "Rollout batch task allocation")
        require(len(iteration_ids[step]) == config["groups_per_batch"], "Rollout batch unique prompt count")
        mixed = sum(v["mixed_groups"] for v in actual[step].values())
        require(metric["mixed_groups"] == mixed and metric["groups"] == config["groups_per_batch"], "Training group counters differ")
        for task, counters in actual[step].items():
            for name, value in counters.items():
                close(metric["tasks"][task][name], value, f"Task rollout counter mismatch: {task}/{name}")
            close(metric["tasks"][task]["mean_reward"], counters["reward_sum"] / counters["completions"], "Task reward mean")
        optimization = metric["optimization"]
        require(len(optimization) == (config["ppo_epochs"] if mixed else 0), "PPO update epoch count")
        for epoch, record in enumerate(optimization, 1):
            require(record["epoch"] == epoch, "PPO epoch order")
            for name in ("completion_kl_old_current", "completion_ratio_mean", "completion_clip_fraction"):
                require(math.isfinite(record[name]), "Nonfinite completion-only PPO diagnostic")
            require(record["completion_ratio_mean"] > 0 and 0 <= record["completion_clip_fraction"] <= 1, "PPO ratio/clip range")
        optimizer_steps += len(optimization)
        require(metric["optimizer_steps"] == optimizer_steps, "Confirmed optimizer counter differs")
        mixed_total += mixed
        groups_total += config["groups_per_batch"]
    require(metrics and metrics[-1]["iteration"] == summary["iterations"]
            and optimizer_steps == summary["optimizer_steps"] > 0
            and mixed_total == summary["mixed_groups"] and groups_total == summary["total_groups"], "Training summary counters differ")
    return {"completed_batches": len(metrics), "iteration_range": [metrics[0]["iteration"], metrics[-1]["iteration"]],
            "optimizer_steps": optimizer_steps, "groups": groups_total, "completions": groups_total * 8,
            "mixed_groups": mixed_total, "unique_used_prompts": {k: len(v) for k, v in sorted(used.items())},
            "train_prompt_count": len(datasets["train"]["hashes"]), "dev_prompt_count": len(datasets["dev"]["hashes"]),
            "train_dev_prompt_overlap": 0}


def audit_ledger(out, config, training_summary):
    ledger, prices = read_json(out / "budget_ledger.json"), read_json(out / "pricing.json")
    require(set(prices) == {"sample_usd_per_million", "cached_prefill_usd_per_million",
                           "prefill_usd_per_million", "train_usd_per_million"}
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in prices.values()),
            "Invalid recorded model prices")
    require(ledger["prices"] == prices and not ledger["halted"], "Ledger pricing/halted state differs")
    require(ledger["pending_count"] == 0 and ledger["pending_reserved_usd"] == 0 and not ledger["pending"], "Unresolved budget reservations")
    usage = {phase: Counter(ledger["archived_settled_usage"][phase]) for phase in ("training", "evaluation")}
    unknown = 0
    def cost(counts):
        require(set(counts) == set(USAGE_FIELDS) and all(type(v) is int and v >= 0 for v in counts.values()), "Invalid billed token counts")
        return (counts["sampled"] * prices["sample_usd_per_million"]
                + counts["prefill_cached"] * prices["cached_prefill_usd_per_million"]
                + counts["prefill_uncached"] * prices["prefill_usd_per_million"]
                + counts["trained"] * prices["train_usd_per_million"]) / 1e6
    for record in ledger["reservations"].values():
        require(record["status"] == "settled" and record["phase"] in usage, "Unsettled/unknown ledger row")
        close(record["reserved_usd"], cost(record["reserved_usage"]), "Reservation price differs")
        close(record["charged_usd"], cost(record["charged_usage"]), "Charged price differs")
        require(record["charged_usd"] <= record["reserved_usd"] + 1e-9, "Reservation overrun")
        if not record["actual_known"]:
            unknown += 1
            require(record["charged_usage"] == record["reserved_usage"], "Ambiguous call did not retain full bound")
        usage[record["phase"]].update(record["charged_usage"])
    total = {key: usage["training"][key] + usage["evaluation"][key] for key in USAGE_FIELDS}
    require(total == ledger["usage"] == ledger["settled_usage"], "Independent ledger token totals differ")
    for phase in usage:
        require(dict(usage[phase]) == ledger[phase + "_usage"], "Phase usage differs")
        close(cost(usage[phase]), ledger[phase + "_estimated_usd"], "Phase cost differs")
    close(cost(total), ledger["estimated_usd"], "Total ledger estimate differs")
    require(0 < ledger["training_cap_usd"] == config["train_budget"]
            < ledger["total_cap_usd"] == config["total_budget"] <= 50
            and cost(total) <= config["total_budget"] + 1e-9
            and cost(usage["training"]) <= config["train_budget"] + 1e-9, "Approved new-run budget exceeded")
    require(ledger["archived_settled_count"] + len(ledger["reservations"]) == ledger["reservation_count"]
            == ledger["settled_count"] == ledger["next_id"] - 1, "Ledger reservation counts differ")
    evaluation_calls = ledger["reservation_count"] - training_summary["budget"]["reservation_count"]
    verification = read_json(out / "evaluation_verification.json")
    require(evaluation_calls == verification["sampling_requests"] >= sum(COUNTS.values())
            and verification["all_settlement_callbacks_complete"], "Evaluation callback/request accounting differs")
    require(read_json(out / "cost_summary.json")["ledger"] == ledger, "Saved cost-summary ledger differs")
    return {"estimated_usd": cost(total), "training_estimated_usd": cost(usage["training"]),
            "evaluation_estimated_usd": cost(usage["evaluation"]), "approved_cap_usd": config["total_budget"],
            "pending_reservations": 0, "ambiguous_calls_charged_at_bounds": unknown,
            "evaluation_sampling_requests": evaluation_calls}


def audit_replay(out, sft_samples):
    proof = read_json(out / "baseline_mbpp_sandbox_replay.json")
    require(proof["samples"] == 257 and proof["all_flags_match"] and proof["mismatch_count"] == 0
            and proof["original_correct"] == proof["replayed_correct"] == 202, "Protected baseline replay did not match")
    require(sha(proof["baseline_log"]) == proof["baseline_log_sha256"]
            and sha("macos_grpo_sandbox.py") == proof["helper_sha256"]
            and sha(proof["official_scorer_path"]) == proof["official_scorer_file_sha256"]
            and sha("replay_formal_mbpp_baseline.py") == proof["replay_script_sha256"], "Protected replay provenance changed")
    require(len(proof["results"]) == len({str(r["id"]) for r in proof["results"]}) == 257, "Replay sample membership")
    for row in proof["results"]:
        sample = sft_samples["mbpp"][str(row["id"])]
        expected = next(iter(sample.scores.values())).value == "C"
        require(row["epoch"] == 1 and row["flags_match"] and row["original_correct"] == row["replayed_correct"] == expected,
                "Replay sample flag differs")
        blocks = re.findall(r"```python\n(.*?)```", sample.output.completion, re.DOTALL)
        generated = blocks[0] if blocks else sample.output.completion
        executed = generated
        for assertion in sample.target:
            executed += f"\n{assertion}, {repr(assertion[len('assert '):])}"
        require(hashlib.sha256(generated.encode()).hexdigest() == row["generated_code_sha256"]
                and hashlib.sha256(executed.encode()).hexdigest() == row["executed_code_sha256"], "Replayed completion/target bytes differ")
    evidence = read_json(out / "code_sandbox_attestation.json")
    require(evidence["smoke_tests"] == "passed" and evidence["no_unrestricted_fallback"]
            and evidence["implementation_sha256"] == proof["helper_sha256"], "Formal sandbox attestation differs")
    return {"samples": 257, "correct": 202, "all_individual_flags_match": True,
            "helper_sha256": proof["helper_sha256"], "generated_code_reexecuted_by_this_verifier": False}


def verify(out):
    status = read_json(out / "status.json")
    require(status.get("phase") == "complete", "Run must be complete before offline final verification")
    config = read_json(out / "config.json")
    sources, datasets, manifest = audit_sources(out, config)
    summary, selection = audit_development(out, config, datasets)
    require(summary["source_checkpoint"] == SOURCE.replace("/sampler_weights/", "/weights/"),
            "Training did not start from declared original SFT1250")
    training = audit_rollouts(out, config, datasets, summary)
    sft, grpo = read_json(out / "sft_results.json"), read_json(out / "grpo_results.json")
    expected_settings = {"renderer_name": "role_colon", "temperature": 0.0, "top_p": 1.0,
                         "max_tokens": LIMITS, "limit": None}
    require(sft["checkpoint_path"] == SOURCE and grpo["checkpoint_path"] == selection["checkpoint"]
            == status["checkpoint_path"] and sft["base_model"] == grpo["base_model"] == MODEL
            and sft["settings"] == grpo["settings"] == expected_settings, "Exported checkpoints/settings differ")
    original_baseline = path(config["baseline_results"])
    reuse = read_json(out / "baseline_reuse.json")
    require(sha(original_baseline) == sha(out / "sft_results.json") == reuse["sha256"], "Reused baseline bytes changed")
    baseline_audit, baseline_samples = audit_logs(original_baseline.parent / "eval_logs" / "sft_results", sft)
    new_audit, _ = audit_logs(out / "eval_logs" / "grpo_results", grpo)
    for task in COUNTS:
        for field in ("prompt_hashes", "target_hashes", "task_version"):
            require(baseline_audit[task][field] == new_audit[task][field], f"Models saw different benchmark IDs/inputs/targets/version: {task}")
        # Retain only a compact aggregate digest, never export public prompts.
        for record in (baseline_audit[task], new_audit[task]):
            record["model_input_membership_sha256"] = value_hash(record.pop("prompt_hashes"))
            record["target_membership_sha256"] = value_hash(record.pop("target_hashes"))
    protected = audit_replay(out, baseline_samples)
    costs = audit_ledger(out, config, summary)
    close(status["estimated_usd"], costs["estimated_usd"], "Completion status cost differs")
    require(status["optimizer_steps"] == summary["optimizer_steps"], "Completion optimizer count differs")
    cost_summary = read_json(out / "cost_summary.json")
    inputs = sum(r["input_tokens"] for r in new_audit.values())
    outputs = sum(r["output_tokens"] for r in new_audit.values())
    require(cost_summary["new_evaluation_input_tokens"] == inputs
            and cost_summary["new_evaluation_output_tokens"] == outputs, "Evaluation token totals differ")
    prices = read_json(out / "pricing.json")
    cost_range = [(inputs * prices[k] + outputs * prices["sample_usd_per_million"]) / 1e6
                  for k in ("cached_prefill_usd_per_million", "prefill_usd_per_million")]
    for actual, expected in zip(cost_summary["new_evaluation_token_estimate_range_usd"], cost_range, strict=True):
        close(actual, expected, "Evaluation cached-prefill cost interval differs")
    costs["new_evaluation_token_estimate_range_usd"] = cost_range
    metric = {"ifeval": "final_acc", "math500": "accuracy", "mbpp": "accuracy"}
    scores = {task: {"sft_percent": baseline_audit[task]["metrics_recomputed"][metric[task]] * 100,
                     "grpo_percent": new_audit[task]["metrics_recomputed"][metric[task]] * 100} for task in COUNTS}
    for values in scores.values():
        values["delta_percentage_points"] = values["grpo_percent"] - values["sft_percent"]
    means = {label: sum(v[label] for v in scores.values()) / 3 for label in ("sft_percent", "grpo_percent")}
    comparison = read_json(out / "comparison.json")
    for task, values in scores.items():
        for label, value in values.items():
            close(comparison["scores"][task][label], value, "Comparison metric differs")
    for label, value in means.items():
        close(comparison["means"][label], value, "Comparison macro average differs")
    return {"passed": True, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "verifier_sha256": sha(__file__), "run_dir": str(out), "scores": scores, "means": means,
            "raw_logs": {"reused_sft": baseline_audit, "new_grpo": new_audit},
            "same_benchmark_ids_user_system_inputs_and_targets": True,
            "all_exported_accuracies_and_standard_errors_independently_recomputed": True,
            "source_snapshot_files_checked": sources, "prepared_data_counts": {s: len(v["rows"]) for s, v in datasets.items()},
            "source_train_splits_only": True, "selection": selection, "training": training,
            "protected_baseline": protected, "cost": costs,
            "ifeval_scoring_limitations": {
                "description": "The pinned course checker replaces nonalphabetic/invalid letters with random ASCII letters and rebuilds constraints separately for strict/loose passes. Saved counts need not be monotonic; all saved scores are preserved.",
                "sft": baseline_audit["ifeval"]["scorer_diagnostics"],
                "grpo": new_audit["ifeval"]["scorer_diagnostics"]},
            "limits": ["Saved correctness flags are audited against exports; mathematical/IF rewards and generated code are not executed again.",
                       "Token-price ledger is a conservative estimate, not a provider invoice.",
                       "IFEval includes existing checker random-fallback behavior; its point differences also reflect scorer variability.",
                       "Development is held out from this run's optimization data, not guaranteed unseen by the parent SFT."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/grpo_formal_step1250_20261206")
    args = parser.parse_args()
    out = path(args.run_dir)
    # Do not write artifacts or start any audits while the training/eval watcher runs.
    require(read_json(out / "status.json").get("phase") == "complete", "Run is not complete; verifier was not started")
    report = verify(out)
    destination = out / "final_verification.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"passed": True, "scores": report["scores"], "means": report["means"],
                      "unique_used_prompts": report["training"]["unique_used_prompts"],
                      "cost": report["cost"], "verification_file": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
