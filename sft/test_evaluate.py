import unittest
from evaluate_sft import extract_code, summarize, syntax_valid


class EvaluationTests(unittest.TestCase):
    def test_fenced_code(self):
        self.assertEqual(extract_code("Here:\n```python\ndef f():\n    return 1\n```"), "def f():\n    return 1")

    def test_multiple_blocks_rejected(self):
        self.assertFalse(syntax_valid("```python\nx=1\n```\n```python\ny=2\n```"))

    def test_syntax_does_not_execute(self):
        self.assertTrue(syntax_valid("raise RuntimeError('must not execute')"))
        self.assertFalse(syntax_valid("def f(:"))
        self.assertFalse(syntax_valid("# comment only"))

    def test_weighted_denominators(self):
        result = summarize([{"loss": 1.0, "target_tokens": 1, "completion": "pass", "syntax_valid": True,
                             "length_limit_reached": False}, {"loss": 3.0, "target_tokens": 3}])
        self.assertEqual(result["token_weighted_completion_loss"], 2.5)
        self.assertEqual(result["mean_sample_completion_loss"], 2.0)
        self.assertEqual(result["generation_rows"], 1)
        self.assertEqual(result["syntax_valid_rate"], 1)

    def test_nonfinite_loss_fails(self):
        with self.assertRaises(ValueError):
            summarize([{"loss": float("nan"), "target_tokens": 1}])


if __name__ == "__main__":
    unittest.main()
