import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from data_utils import CompletionCollator, encode_rows, prompt_for, read_data


class Tokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 1 for c in text]


class DataTests(unittest.TestCase):
    def setUp(self):
        self.row = {"instruction": "Generate Python.", "input": "x = 1", "output": "print(x)\n"}

    def test_completion_boundary_and_eos(self):
        rows, _ = encode_rows([self.row], Tokenizer(), 1024)
        row = rows[0]
        boundary = len(Tokenizer().encode(prompt_for(self.row)))
        self.assertEqual(row["labels"][:boundary], [-100] * boundary)
        self.assertEqual(row["labels"][boundary:], Tokenizer().encode(self.row["output"]) + [0])
        self.assertEqual(row["input_ids"][-1], 0)

    def test_overflow_is_excluded_never_truncated(self):
        rows, stats = encode_rows([self.row], Tokenizer(), 5)
        self.assertEqual(rows, [])
        self.assertEqual(stats["excluded"][0]["line"], 1)
        self.assertGreater(stats["excluded"][0]["tokens"], 5)

    def test_exact_boundary_retained(self):
        n = len(prompt_for(self.row)) + len(self.row["output"]) + 1
        rows, _ = encode_rows([self.row], Tokenizer(), n)
        self.assertEqual(len(rows[0]["input_ids"]), n)

    def test_padding_does_not_mask_real_eos(self):
        rows, _ = encode_rows([self.row, {**self.row, "output": "pass"}], Tokenizer(), 1024)
        # Inspect collator lists without importing a local CUDA/PyTorch installation.
        fake_torch = types.SimpleNamespace(tensor=lambda value, dtype: value, long="long")
        with patch.dict(sys.modules, {"torch": fake_torch}):
            batch = CompletionCollator(Tokenizer())(rows)
        real_end = len(rows[1]["input_ids"]) - 1
        self.assertEqual(batch["labels"][1][real_end], 0)
        self.assertEqual(batch["labels"][1][real_end + 1:], [-100] * (len(rows[0]["input_ids"]) - real_end - 1))
        self.assertEqual(batch["attention_mask"][1][real_end + 1:], [0] * (len(rows[0]["input_ids"]) - real_end - 1))

    def test_mutated_data_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            path.write_text(json.dumps(self.row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                read_data(path, "train")

    def test_empty_input_omits_section(self):
        self.assertNotIn("### Input", prompt_for({**self.row, "input": ""}))


if __name__ == "__main__":
    unittest.main()
