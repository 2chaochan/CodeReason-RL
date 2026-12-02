"""Regression checks for data leakage, interface ambiguity and bound overlap review."""
import copy
import unittest

from scripts.prepare_mbpp_grpo import (
    code_key, compare, decision_for, entity, inspect_task, prompt_for,
)


def task(code="def add(a, b):\n    return a + b", tests=None):
    return {"code": code, "test_list": tests if tests is not None else ["assert add(1, 2) == 3"],
            "test_setup_code": "", "text": "Add two numbers."}


class PreparationTests(unittest.TestCase):
    def test_interface_comes_from_tested_function_not_first_helper(self):
        row = task("def helper(x):\n    return x\ndef add(a,b):\n    return helper(a)+b")
        interface, reasons = inspect_task(row)
        self.assertEqual(reasons, [])
        self.assertEqual(interface["signature"], "def add(a, b):")

    def test_prompt_contains_no_solution_tests_or_setup(self):
        row = task()
        row["test_setup_code"] = "SECRET_SETUP = 987654321"
        interface, _ = inspect_task(row)
        prompt = prompt_for(row["text"], interface["signature"])
        self.assertIn("def add(a, b):", prompt)
        for private in (row["code"], row["test_list"][0], "987654321"):
            self.assertNotIn(private, prompt)
        self.assertTrue(prompt.endswith("### Answer\n"))

    def test_custom_class_requires_adapter(self):
        row = task("class Pair:\n    pass\ndef add(a,b):\n    return a+b")
        self.assertIn("custom_class_requires_fixture_adapter", inspect_task(row)[1])

    def test_nested_generator_helper_is_not_generator_entry(self):
        row = task("def add(a,b):\n    def parts():\n        yield a\n        yield b\n    return sum(parts())")
        self.assertEqual(inspect_task(row)[1], [])
        row = task("def add(a,b):\n    yield a+b")
        self.assertIn("generator_entry_requires_adapter", inspect_task(row)[1])

    def test_ambiguous_function_mapping_rejected(self):
        row = task("def a():\n    return 1\ndef b():\n    return 2", ["assert a() + b() == 3"])
        self.assertIn("ambiguous_test_entry_point", inspect_task(row)[1])

    def test_no_tests_and_invalid_syntax_rejected(self):
        self.assertIn("no_tests", inspect_task(task(tests=[]))[1])
        self.assertEqual(inspect_task(task("def broken("))[1], ["invalid_python_syntax"])

    def test_non_assert_test_rejected(self):
        self.assertIn("unsupported_test_statement", inspect_task(task(tests=["add(1, 2)"]))[1])

    def test_reference_is_only_parsed_not_executed(self):
        row = task("raise RuntimeError('must not execute')\ndef add(a,b):\n    return a+b")
        original = copy.deepcopy(row)
        self.assertEqual(inspect_task(row)[1], [])
        self.assertEqual(row, original)

    def test_structural_key_preserves_semantic_changes(self):
        self.assertEqual(code_key("def add(a,b): return a+b"), code_key("def renamed(a,b):\n return a+b"))
        self.assertNotEqual(code_key("def add(a,b): return a+b"), code_key("def add(a,b): return a-b"))
        self.assertNotEqual(code_key("def f(a): return a+1"), code_key("def f(a): return a+2"))

    def test_near_opposites_need_review_not_automatic_duplicate(self):
        a = entity("a", "Write a python function to find the maximum element in a list.", "def f(x): return max(x)")
        b = entity("b", "Write a python function to find the minimum element in a list.", "def f(x): return min(x)")
        pair = compare(a, b)
        self.assertEqual(pair["evidence"], ["near_text"])
        self.assertEqual(decision_for(pair, {})[0], "quarantine_unreviewed_near_match")
        review = {pair["pair_id"]: {"binding_sha256": pair["binding_sha256"],
                                   "decision": "distinct_task", "reason": "maximum versus minimum"}}
        self.assertEqual(decision_for(pair, review)[0], "distinct_task")
        review[pair["pair_id"]]["binding_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "Stale"):
            decision_for(pair, review)

    def test_exact_overlap_cannot_be_whitelisted(self):
        pair = compare(entity("a", "Same task.", "def f(): return 1"),
                       entity("b", "same TASK", "def f(): return 2"))
        self.assertEqual(decision_for(pair, {})[0], "exclude_exact_overlap")


if __name__ == "__main__":
    unittest.main()
