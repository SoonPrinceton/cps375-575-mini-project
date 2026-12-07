"""Offline checks of formal GRPO objectives, request bounds, and CLI caps."""
from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tinker import TensorData, types
from tinker_cookbook.utils.cost_estimation import TokenUsage

from train_grpo import build_datum
from train_grpo_formal import (
    action_diagnostics, apply_reference_shaping, batch_upper_usage, domain,
    generation_limit, observed_sample_usage, parse_args, prompt_content,
    rollout_seed, sampling_retry_config, select_batch, upper_sample_usage,
)


class FormalGRPORunnerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(if_max_tokens=1024, math_max_tokens=4096,
                                    group_size=8, ppo_epochs=2, kl_coef=.03)

    def test_sampling_retry_config_uses_actual_sdk_constructor(self):
        config = sampling_retry_config(300)
        self.assertFalse(config.enable_retry_logic)
        self.assertEqual(config.progress_timeout, 300)

    def test_rollout_seed_is_distinct_for_each_sample_and_iteration(self):
        seeds = [rollout_seed(20261206, iteration, prompt, completion, 16, 8)
                 for iteration in range(1, 151)
                 for prompt in range(16)
                 for completion in range(8)]
        self.assertEqual(len(set(seeds)), 150 * 16 * 8)
        self.assertTrue(all(0 <= seed < 2**31 - 1 for seed in seeds))
        self.assertEqual(rollout_seed(20261206, 1, 0, 0, 16, 8), seeds[0])
        # Wrapping near the backend's maximum still preserves adjacent samples.
        wrapped = [rollout_seed(2**31 - 3, 0, 0, i, 1, 8) for i in range(8)]
        self.assertEqual(len(set(wrapped)), 8)
        self.assertTrue(all(0 <= seed < 2**31 - 1 for seed in wrapped))

    def test_instruction_prompt_is_preserved_exactly(self):
        text = "Keep exactly two lines.\n  Preserve spacing and \\boxed{symbols}.  "
        row = {"task": "if", "question": text}
        self.assertEqual(domain(row), "if")
        self.assertEqual(prompt_content(row), text)
        self.assertEqual(generation_limit(row, self.args), 1024)

    def test_both_math_sources_use_answer_instruction_and_math_limit(self):
        for task in ("gsm", "math"):
            with self.subTest(task=task):
                row = {"task": task, "question": "What is 2+2?"}
                self.assertEqual(domain(row), "math")
                self.assertTrue(prompt_content(row).startswith(row["question"] + "\n\n"))
                self.assertTrue(prompt_content(row).endswith("ANSWER: <answer>"))
                self.assertEqual(generation_limit(row, self.args), 4096)

    def test_batch_has_half_instruction_quarter_each_math_source(self):
        pools = {task: [{"task": task, "id": f"{task}_{i}"} for i in range(40)]
                 for task in ("if", "gsm", "math")}
        for size in (4, 16, 32):
            with self.subTest(size=size):
                rows = select_batch(pools, size, random.Random(42))
                self.assertEqual(Counter(r["task"] for r in rows),
                                 {"if": size//2, "gsm": size//4, "math": size//4})
                self.assertEqual(len({r["id"] for r in rows}), size)
                self.assertEqual(rows, select_batch(pools, size, random.Random(42)))
        with self.assertRaises(ValueError):
            select_batch(pools, 15, random.Random(42))

    def test_sample_bound_counts_every_completion_and_uncached_prefill(self):
        prompt = types.ModelInput.from_ints([1, 2, 3, 4])
        self.assertEqual(upper_sample_usage(prompt, 8, 17),
                         TokenUsage(sampled=136, prefill_uncached=32))

    def test_observed_sample_usage_ignores_cache_discount(self):
        prompt = types.ModelInput.from_ints([1, 2, 3, 4])
        response = SimpleNamespace(
            sequences=[SimpleNamespace(tokens=[7, 8]), SimpleNamespace(tokens=[9])],
            prompt_cache_hit_tokens=4,
        )
        self.assertEqual(observed_sample_usage(response, prompt, 2),
                         TokenUsage(sampled=3, prefill_uncached=8))

    def test_batch_bound_covers_all_sampling_reference_and_training_requests(self):
        rows = [{"task": "if"}, {"task": "gsm"}, {"task": "math"}]
        prompts = [types.ModelInput.from_ints([1]*length) for length in (2, 7, 13)]
        for kl_coef in (0, .03):
            with self.subTest(kl_coef=kl_coef):
                self.args.kl_coef = kl_coef
                bound = batch_upper_usage(prompts, rows, self.args)
                requested = TokenUsage()
                for prompt, row in zip(prompts, rows, strict=True):
                    length = generation_limit(row, self.args)
                    requested += upper_sample_usage(prompt, self.args.group_size, length)
                    # Every completion can have nonzero group advantage.
                    for _ in range(self.args.group_size):
                        full_input = types.ModelInput.from_ints([1]*(prompt.length + length))
                        if kl_coef:
                            requested += upper_sample_usage(full_input, 1, 1)
                        requested += TokenUsage(trained=(full_input.length - 1)*self.args.ppo_epochs)
                self.assertEqual(bound.sampled, requested.sampled)
                self.assertEqual(bound.prefill_uncached, requested.prefill_uncached)
                self.assertGreaterEqual(bound.trained, requested.trained)
                self.assertEqual(bound.prefill_cached, 0)
        with self.assertRaises(ValueError):
            batch_upper_usage(prompts[:-1], rows, self.args)

    def test_reference_shaping_is_global_action_token_centered_kl(self):
        first = build_datum([1, 2, 3], [4, 5], [-1., -2.], 1.)
        second = build_datum([6, 7], [8, 9, 10], [-.5, -1., -1.5], -1.)
        # Prefix None/NaN values must never enter the action KL calculation.
        references = [[None, float("nan"), None, -1.2, -1.7],
                      [None, None, -.8, -.6, -1.9]]
        differences = np.array([.2, -.3, .3, -.4, .4])
        average = differences.mean()
        result = apply_reference_shaping([first, second], [2, 3], references, .03)
        self.assertAlmostEqual(result, average, places=6)
        actual_first = np.array(first.loss_fn_inputs["advantages"].tolist())
        actual_second = np.array(second.loss_fn_inputs["advantages"].tolist())
        np.testing.assert_allclose(actual_first[:2], [0, 0], atol=1e-8)
        np.testing.assert_allclose(actual_second[:1], [0], atol=1e-8)
        np.testing.assert_allclose(actual_first[-2:], 1 + .03*(average - differences[:2]), atol=1e-7)
        np.testing.assert_allclose(actual_second[-3:], -1 + .03*(average - differences[2:]), atol=1e-7)
        # Centering conserves total action advantage across different lengths.
        self.assertAlmostEqual(float(actual_first[-2:].sum() + actual_second[-3:].sum()), -1., places=6)

    def test_reference_shaping_rejects_incomplete_or_nonfinite_actions(self):
        for reference in ([None, -1., float("nan")], [None, -1., None], [-1.]):
            datum = build_datum([1, 2], [3, 4], [-1., -1.], 1.)
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                apply_reference_shaping([datum], [2], [reference], .03)
        with self.assertRaises(ValueError):
            apply_reference_shaping([], [2], [], .03)

    def test_diagnostics_ignore_prompt_values_and_use_action_ratios(self):
        first = build_datum([1, 2, 3], [4, 5], [-1., -2.], 1.)
        second = build_datum([6, 7], [8], [-.5], -1.)
        first.loss_fn_inputs["logprobs"] = TensorData.from_numpy(
            np.array([float("nan"), float("inf"), -1., -2.], dtype=np.float32))
        outputs = [{"logprobs": TensorData.from_numpy(np.array([float("nan"), float("inf"), -.5, -2.5]))},
                   {"logprobs": TensorData.from_numpy(np.array([float("nan"), -.5]))}]
        result = action_diagnostics([first, second], [2, 1], outputs)
        ratios = np.exp(np.array([.5, -.5, 0.]))
        self.assertAlmostEqual(result["completion_kl_old_current"], 0.)
        self.assertAlmostEqual(result["completion_ratio_mean"], float(ratios.mean()))
        self.assertAlmostEqual(result["completion_clip_fraction"], 2/3)

    def test_diagnostics_reject_nonfinite_and_incomplete_action_values(self):
        datum = build_datum([1, 2], [3, 4], [-1., -1.], 1.)
        for values in ([0, -1, float("nan")], [0, -1, float("inf")], [-1.]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                action_diagnostics([datum], [2], [{"logprobs": TensorData.from_numpy(np.array(values))}])

    def parse(self, *options):
        with patch("sys.argv", ["train_grpo_formal.py", "--output-dir", "/tmp/offline-test", "--run-name", "test", *options]):
            return parse_args()

    def test_cli_accepts_new_fifty_dollar_budget_and_rejects_larger_cap(self):
        args = self.parse("--total-budget", "50", "--train-budget", "38")
        self.assertEqual((args.total_budget, args.train_budget), (50, 38))
        for options in (("--total-budget", "50.01"), ("--train-budget", "50"),
                        ("--total-budget", "nan"), ("--train-budget", "-1")):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as result:
                self.parse(*options)
            self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
