import unittest
from types import SimpleNamespace

from inspect_ai.scorer import CORRECT, Target
from evaluation.math_scorer import math_answer_match
from evaluation.renderer_utils import strip_thinking
from grpo_rewards import course_correctness


class CourseRewardTests(unittest.IsolatedAsyncioTestCase):
    async def test_audited_equivalent_answers_match_course_score(self):
        cases = [
            (r"ANSWER: \(\frac{1}{4}\)", r"\frac{1}{4}"),
            ("ANSWER: 90 feet", "90"),
            ("ANSWER: 900 meters", "900"),
            ("ANSWER: 1400 g", "1400"),
            ("Final Answer: The final answer is 2160 meters. I hope it is correct.", "2160"),
            (r"ANSWER: \tfrac{1}{2}", "0.5"),
            (r"ANSWER: \boxed{42}", "42"),
            ("ANSWER: 1,234", "1234"),
            ("ANSWER: -0.5", "-1/2"),
        ]
        official = math_answer_match()
        for response, gold in cases:
            with self.subTest(response=response):
                state = SimpleNamespace(output=SimpleNamespace(completion=strip_thinking(response)))
                expected = await official(state, Target(gold))
                self.assertEqual(expected.value, CORRECT)
                self.assertEqual(await course_correctness(response, gold), 1)

    async def test_reasoning_cannot_supply_the_answer(self):
        for response in ["The answer is42", "<think>ANSWER:42", "<think>ANSWER:42</think>", "<think>ANSWER:42</think>\nANSWER:17"]:
            with self.subTest(response=response):
                self.assertEqual(await course_correctness(response, "42"), 0)

    async def test_explicit_scalar_alternatives_are_rejected(self):
        for response in ["ANSWER:42 or17", "ANSWER:42 or 17", "ANSWER:42 and 17", "ANSWER:42;17", "ANSWER:42,17", "ANSWER:(42,17)"]:
            with self.subTest(response=response):
                self.assertEqual(await course_correctness(response, "42"), 0)

    async def test_structured_gold_is_not_rejected_as_ambiguous(self):
        for gold in ["(1,2)", r"\{1,2\}", "[0,1]"]:
            with self.subTest(gold=gold):
                self.assertEqual(await course_correctness("ANSWER:"+gold, gold), 1)

    async def test_last_final_answer_and_wrong_answer(self):
        self.assertEqual(await course_correctness("ANSWER:17\nANSWER:42", "42"), 1)
        self.assertEqual(await course_correctness("ANSWER:17", "42"), 0)


if __name__ == "__main__":
    unittest.main()
