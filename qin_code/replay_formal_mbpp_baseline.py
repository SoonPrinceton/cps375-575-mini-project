"""Replay saved MBPP completions only inside the fail-closed Seatbelt helper.

No model calls or dataset downloads occur. The code and appended assertions are
constructed exactly as inspect_evals.mbpp.mbpp.verify constructs them.
"""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import re
import tempfile

from inspect_ai.log import read_eval_log
import macos_grpo_sandbox

official_mbpp = importlib.import_module("inspect_evals.mbpp.mbpp")


DEFAULT_LOG = Path(
    "outputs/grpo_step1250_20261204_mixed/eval_logs/sft_results/"
    "2026-12-04T19-35-09+00-00_mbpp_T7WiUJe5L2krPpVMZu6mtR.eval"
)
DEFAULT_OUTPUT = Path(
    "outputs/grpo_formal_step1250_20261206/baseline_mbpp_sandbox_replay.json"
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def error_kind(stderr: str, success: bool) -> str | None:
    """Describe a failure without copying any generated source or test text."""
    if success:
        return None
    if "Sandbox output limit exceeded" in stderr:
        return "output_limit"
    if "Sandbox completion marker missing" in stderr:
        return "completion_marker_missing"
    matches = re.findall(r"^([A-Za-z_][A-Za-z_0-9]*(?:Error|Exception))(?::|$)", stderr, re.MULTILINE)
    return matches[-1] if matches else "nonzero_exit"


async def replay(log_path: Path, output_path: Path) -> dict:
    helper_path = Path(macos_grpo_sandbox.__file__).resolve()
    scorer_path = Path(inspect.getfile(official_mbpp)).resolve()
    helper_sha = sha256_file(helper_path)
    scorer_sha = sha256_file(scorer_path)
    log_sha = sha256_file(log_path)
    log = read_eval_log(log_path)
    samples = log.samples or []
    if log.status != "success" or len(samples) != 257:
        raise ValueError("Expected the completed 257-sample baseline MBPP log")
    if len({(str(s.id), s.epoch) for s in samples}) != 257:
        raise ValueError("Duplicate sample IDs/epochs in baseline log")
    if any(s.epoch != 1 or set(s.scores or {}) != {"verify"} for s in samples):
        raise ValueError("Unexpected baseline epochs or score schema")
    expected_flags = [s.scores["verify"].value for s in samples]
    if Counter(expected_flags) != {"C": 202, "I": 55}:
        raise ValueError("Saved baseline flags differ from the expected 202/257")
    if official_mbpp.VERIFY_TIMEOUT != 30:
        raise ValueError("Official verifier timeout changed")

    # No candidate execution precedes these trusted, fixed isolation probes.
    attestation = await macos_grpo_sandbox.smoke_test()
    if attestation["implementation_sha256"] != helper_sha:
        raise RuntimeError("Sandbox implementation changed during preflight")
    gate = asyncio.Semaphore(8)

    async def one(sample):
        if not isinstance(sample.target, list) or not all(isinstance(t, str) and t.startswith("assert ") for t in sample.target):
            raise ValueError(f"Unexpected assertion targets for sample {sample.id}")
        # EXACT official verify() construction; do not import target solutions.
        generated_code = official_mbpp.find_code(sample.output.completion)
        code = generated_code
        for test_case in sample.target:
            code += f"\n{test_case}, {repr(test_case[len('assert ') :])}"

        async with gate:
            with tempfile.TemporaryDirectory(prefix="formal-mbpp-replay-") as directory:
                timed_out = False
                try:
                    result = await macos_grpo_sandbox.run_python(
                        code, directory, timeout=official_mbpp.VERIFY_TIMEOUT
                    )
                except TimeoutError:
                    timed_out = True
                    result = macos_grpo_sandbox.Result(False, 1, "", "Verification timed out.")
                # SandboxUnavailable and every unexpected helper exception are
                # intentionally fatal: no unrestricted fallback is permitted.
        expected_correct = sample.scores["verify"].value == "C"
        return {
            "id": sample.id,
            "epoch": sample.epoch,
            "original_correct": expected_correct,
            "replayed_correct": result.success,
            "flags_match": expected_correct == result.success,
            "returncode": result.returncode,
            "timed_out": timed_out,
            "error_kind": "timeout" if timed_out else error_kind(result.stderr, result.success),
            "generated_code_sha256": sha256_bytes(generated_code.encode()),
            "executed_code_sha256": sha256_bytes(code.encode()),
            "stdout_sha256": sha256_bytes(result.stdout.encode()),
            "stderr_sha256": sha256_bytes(result.stderr.encode()),
            "stdout_bytes": len(result.stdout.encode()),
            "stderr_bytes": len(result.stderr.encode()),
        }

    tasks = [asyncio.create_task(one(sample)) for sample in samples]
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    if sha256_file(helper_path) != helper_sha or sha256_file(scorer_path) != scorer_sha or sha256_file(log_path) != log_sha:
        raise RuntimeError("Replay source/helper/scorer changed during execution")
    mismatches = [row["id"] for row in results if not row["flags_match"]]
    report = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "operation": "offline_saved_completion_replay_no_model_calls",
        "samples": len(results),
        "original_correct": sum(row["original_correct"] for row in results),
        "replayed_correct": sum(row["replayed_correct"] for row in results),
        "all_flags_match": not mismatches,
        "mismatch_count": len(mismatches),
        "mismatch_ids": mismatches,
        "baseline_log": str(log_path.resolve()),
        "baseline_log_sha256": log_sha,
        "helper_path": str(helper_path),
        "helper_sha256": helper_sha,
        "official_scorer_path": str(scorer_path),
        "official_scorer_file_sha256": scorer_sha,
        "official_find_code_sha256": sha256_bytes(inspect.getsource(official_mbpp.find_code).encode()),
        "replay_script_sha256": sha256_file(Path(__file__)),
        "package_versions": {name: version(name) for name in ("inspect-ai", "inspect-evals")},
        "timeout_seconds": 30,
        "max_parallel": 8,
        "assertion_construction": "official verify: find_code(completion), append newline + test_case + comma + repr(test_case[len('assert '):])",
        "no_unrestricted_fallback": True,
        "sandbox_attestation": attestation,
        "error_counts": dict(Counter(row["error_kind"] for row in results if row["error_kind"])),
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = asyncio.run(replay(args.log, args.output))
    print(json.dumps({key: report[key] for key in ("samples", "original_correct", "replayed_correct", "all_flags_match", "mismatch_count", "mismatch_ids", "error_counts")}))
    raise SystemExit(0 if report["all_flags_match"] else 1)


if __name__ == "__main__":
    main()
