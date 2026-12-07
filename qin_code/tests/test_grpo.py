import unittest
import json
from pathlib import Path
import tempfile
import numpy as np

from train_grpo import build_datum, correctness, normalized_advantages, within_budget, read_rows
from tinker_cookbook.utils.cost_estimation import TokenCostRates, TokenUsage


class GrpoMathTests(unittest.TestCase):
    def test_shift_and_completion_only_mask(self):
        d = build_datum([1, 2, 3], [4, 5], [-0.2, -0.3], 1.0)
        self.assertEqual(d.model_input.to_ints(), [1, 2, 3, 4])
        self.assertEqual(d.loss_fn_inputs['target_tokens'].tolist(), [2, 3, 4, 5])
        self.assertEqual(d.loss_fn_inputs['advantages'].tolist(), [0, 0, 1, 1])
        self.assertEqual(d.loss_fn_inputs['mask'].tolist(), [0, 0, 1, 1])
        self.assertEqual(len(d.loss_fn_inputs['logprobs'].tolist()), 4)

    def test_population_normalized_group_advantages(self):
        np.testing.assert_allclose(normalized_advantages([1, 0, 1, 0]), [1, -1, 1, -1], atol=1e-7)
        np.testing.assert_equal(normalized_advantages([1, 1, 1, 1]), [0, 0, 0, 0])
        np.testing.assert_equal(normalized_advantages([0, 0, 0, 0]), [0, 0, 0, 0])

    def test_numeric_equivalence(self):
        for answer, gold in [('1,234', '1234'), ('-0.5', '-1/2'), (r'\frac{1}{2}', '0.5'), (r'\boxed{42}', '42')]:
            with self.subTest(answer=answer):
                self.assertEqual(correctness('ANSWER: ' + answer, gold), 1)

    def test_reward_cannot_use_reasoning_or_ambiguous_answers(self):
        for text in ['42', 'ANSWER: 42 or 17', '<think>ANSWER: 42', '<think>ANSWER: 42</think>\nANSWER: 3']:
            with self.subTest(text=text):
                self.assertEqual(correctness(text, '42'), 0)

    def test_budget_counts_generation_prefill_and_training(self):
        rates = TokenCostRates(1, 0.2, 2, 3)
        current = TokenUsage(sampled=1_000_000)
        next_batch = TokenUsage(prefill_uncached=1_000_000, trained=1_000_000)
        self.assertTrue(within_budget(rates, current, next_batch, 6))
        self.assertFalse(within_budget(rates, current, next_batch, 5.99))

    def test_unicode_separator_inside_json_string_is_not_a_record_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'examples.jsonl'
            rows=[{'question':'First\u2028second','answer':'1'}, {'question':'Other','answer':'2'}]
            p.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
            self.assertEqual(read_rows(p),rows)


if __name__ == '__main__':
    unittest.main()
