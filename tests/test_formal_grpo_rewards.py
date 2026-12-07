"""Offline checks for actual math and raw single-constraint IF rewards."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from formal_grpo_rewards import (
    IF_SHA256,
    load_if_functions,
    prepare_if_label,
    score_response,
)


class PinnedVerifierTests(unittest.TestCase):
    def test_exact_local_source_loads_the_expected_registry(self):
        path = Path("vendor/ai2_if_functions.py")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), IF_SHA256)
        functions = load_if_functions(path)
        self.assertEqual(len(functions), 25)
        self.assertIn("verify_keyword_frequency", functions)
        self.assertTrue(all(callable(fn) for fn in functions.values()))

    def test_mismatched_source_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.py"
            path.write_text("raise RuntimeError('must never execute')\n")
            with patch("formal_grpo_rewards.exec", create=True) as execute:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_if_functions(path)
                execute.assert_not_called()

    def test_missing_source_has_no_download_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_if_functions(Path(directory) / "missing.py")


class IfLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = load_if_functions()

    def test_options_normalize_like_the_teammate_verifier(self):
        for raw in ["red / green, blue or yellow", ["red", "green", "blue", "yellow"]]:
            with self.subTest(raw=raw):
                label = {"func_name": "validate_choice", "options": raw, "unused": None}
                before = copy.deepcopy(label)
                fn, kwargs = prepare_if_label(label, self.functions)
                self.assertIs(fn, self.functions["validate_choice"])
                self.assertEqual(kwargs, {"options": ["red", "green", "blue", "yellow"]})
                kwargs["options"].append("changed")
                self.assertEqual(label, before)

    def test_json_label_and_null_fields(self):
        label = json.dumps({"func_name": "validate_title", "N": None})
        function, kwargs = prepare_if_label(label, self.functions)
        self.assertIs(function, self.functions["validate_title"])
        self.assertEqual(kwargs, {})

    def test_unknown_missing_and_nonobject_labels_fail_preflight(self):
        labels = [None, [], "not json", "[]", {}, {"func_name": 5},
                  {"func_name": "not_a_verifier"}]
        for label in labels:
            with self.subTest(label=label), self.assertRaises(ValueError):
                prepare_if_label(label, self.functions)

    def test_bad_arguments_fail_preflight(self):
        labels = [
            {"func_name": "verify_keyword_frequency", "word": "cat"},
            {"func_name": "verify_keyword_frequency", "word": "cat", "N": "2"},
            {"func_name": "verify_keyword_frequency", "word": "cat", "N": True},
            {"func_name": "verify_keyword_frequency", "word": "cat", "N": -1},
            {"func_name": "verify_keyword_frequency", "word": None, "N": 2},
            {"func_name": "validate_title", "unexpected": "value"},
            {"func_name": "verify_keywords", "keyword_list": "cat"},
            {"func_name": "validate_choice", "options": "cat/"},
            {"func_name": "verify_letter_frequency", "letter": "ab", "N": 2},
            {"func_name": "validate_word_constraint", "N": 2, "quantifier": "almost"},
            {"func_name": "validate_paragraphs", "N": 2, "i": 3, "first_word": "Start"},
            {"func_name": "validate_paragraphs", "N": 2, "i": 0, "first_word": "Start"},
            {"func_name": "verify_paragraph_count", "N": 0},
        ]
        for label in labels:
            with self.subTest(label=label), self.assertRaises(ValueError):
                prepare_if_label(label, self.functions)


class FormalRewardTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions = load_if_functions()

    async def test_if_uses_actual_checker_and_preserves_the_raw_prompt(self):
        row = {"task": "if", "if_label": {
            "func_name": "verify_keyword_frequency", "word": "cat", "N": 2,
        }, "messages": [{"role": "user", "content": "Say cat exactly twice; no answer tag."}]}
        before = copy.deepcopy(row)
        for text, expected in [("cat cat", 1.0), ("cat", 0.0), ("catapult cat", 0.0)]:
            with self.subTest(text=text):
                self.assertEqual(await score_response(row, text, self.functions), expected)
        self.assertEqual(row, before)

    async def test_thinking_cannot_supply_if_success(self):
        row = {"task": "if", "if_label": {
            "func_name": "verify_keywords", "keyword_list": ["required"],
        }}
        for text, expected in [
            ("<think>required</think>missing", 0.0),
            ("<think>required", 0.0),
            ("<think>plan</think>required", 1.0),
            ("plan</think>required", 1.0),
        ]:
            with self.subTest(text=text):
                self.assertEqual(await score_response(row, text, self.functions), expected)

    async def test_forbidden_words_in_thinking_are_not_graded(self):
        row = {"task": "if", "if_label": {
            "func_name": "validate_forbidden_words", "forbidden_words": ["forbidden"],
        }}
        self.assertEqual(await score_response(row, "<think>forbidden</think>safe", self.functions), 1.0)
        self.assertEqual(await score_response(row, "forbidden", self.functions), 0.0)

    async def test_empty_outputs_do_not_pass_vacuous_constraints(self):
        row = {"task": "if", "if_label": {"func_name": "validate_uppercase"}}
        for text in ["", "  \n", "<think>YES</think>", "<think>YES"]:
            with self.subTest(text=text):
                self.assertEqual(await score_response(row, text, self.functions), 0.0)

    async def test_exact_if_checks_do_not_strip_answer_whitespace(self):
        row = {"task": "if", "if_label": {"func_name": "validate_end", "end_phrase": "DONE"}}
        self.assertEqual(await score_response(row, "DONE", self.functions), 1.0)
        self.assertEqual(await score_response(row, "DONE ", self.functions), 0.0)

    async def test_options_and_json_format_are_correctness_checks(self):
        choice = {"task": "if", "if_label": {"func_name": "validate_choice", "options": "yes or no"}}
        self.assertEqual(await score_response(choice, "yes", self.functions), 1.0)
        self.assertEqual(await score_response(choice, "maybe", self.functions), 0.0)
        structured = {"task": "if", "if_label": {"func_name": "validate_json_format"}}
        self.assertEqual(await score_response(structured, '{"ok": true}', self.functions), 1.0)
        self.assertEqual(await score_response(structured, '```json\n{"ok": true}\n```', self.functions), 0.0)

    async def test_undetectable_language_is_an_ordinary_failure(self):
        row = {"task": "if", "if_label": {"func_name": "validate_response_language", "language": "en"}}
        self.assertEqual(await score_response(row, "123456", self.functions), 0.0)

    async def test_malformed_labels_raise_even_for_empty_completions(self):
        row = {"task": "if", "if_label": {"func_name": "unknown"}}
        with self.assertRaises(ValueError):
            await score_response(row, "", self.functions)

    async def test_mathematical_equivalence_for_both_math_domains(self):
        for task in ["gsm", "math"]:
            with self.subTest(task=task):
                row = {"task": task, "answer": "0.5"}
                self.assertEqual(await score_response(row, r"ANSWER: \tfrac{1}{2}", self.functions), 1.0)
                self.assertEqual(await score_response(row, "ANSWER: 0.6", self.functions), 0.0)
        row = {"task": "math", "answer": "90"}
        self.assertEqual(await score_response(row, "Final Answer: 90 feet", self.functions), 1.0)

    async def test_thinking_and_scalar_alternatives_cannot_supply_math_success(self):
        row = {"task": "math", "answer": "42"}
        for text in ["<think>ANSWER: 42</think>ANSWER: 17", "<think>ANSWER: 42", "ANSWER: 42 or 17"]:
            with self.subTest(text=text):
                self.assertEqual(await score_response(row, text, self.functions), 0.0)

    async def test_unknown_tasks_and_missing_math_labels_raise(self):
        for row in [{"task": "coding"}, {"task": "gsm"}, {"task": "math", "answer": ""}]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                await score_response(row, "ANSWER: 1", self.functions)


if __name__ == "__main__":
    unittest.main()
