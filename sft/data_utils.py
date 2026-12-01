"""Pure Python data checks. Never execute dataset code."""
import hashlib
import json
from pathlib import Path

EXPECTED = {
    "train": (2916, "bfc64c11a85d48242fb9fc04e4025dc2974b1101637dea33e4a58fc151fbe625"),
    "validation": (153, "53de20b89adc38b5743f81b7bbebbcaff11c22b5d9eb61a3e7ff051beb3a8171"),
}
PROMPT_VERSION = "codealpaca-plain-v1"


def prompt_for(row):
    prompt = "### Problem\n" + row["instruction"].strip() + "\n"
    if row["input"].strip():
        prompt += "### Input\n" + row["input"].strip() + "\n"
    return prompt + "### Answer\n"


def read_data(path, split):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    count, expected_hash = EXPECTED[split]
    if digest != expected_hash:
        raise ValueError(f"{split}: SHA256 mismatch; review data before training")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(rows) != count:
        raise ValueError(f"{split}: unexpected row count")
    for row in rows:
        if set(row) != {"instruction", "input", "output"} or not all(
            isinstance(v, str) for v in row.values()
        ) or not row["instruction"].strip() or not row["output"].strip():
            raise ValueError(f"{split}: invalid schema")
    return rows, {"path": str(path), "rows": count, "sha256": digest}


def encode_rows(rows, tokenizer, max_length):
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token")
    examples, excluded, lengths = [], [], []
    for line, row in enumerate(rows, 1):
        # Separate encoding defines an unambiguous supervised boundary.
        prompt = tokenizer.encode(prompt_for(row), add_special_tokens=False)
        answer = tokenizer.encode(row["output"], add_special_tokens=False)
        if not answer or answer[-1] != tokenizer.eos_token_id:
            answer.append(tokenizer.eos_token_id)
        length = len(prompt) + len(answer)
        lengths.append(length)
        if length > max_length:
            excluded.append({"line": line, "tokens": length})
            continue
        examples.append({"input_ids": prompt + answer,
                         "attention_mask": [1] * length,
                         "labels": [-100] * len(prompt) + answer})
    ordered = sorted(lengths)
    stats = {"total": len(rows), "retained": len(examples), "excluded": excluded,
             "max_tokens": max(lengths, default=0),
             "p95_tokens": ordered[min(len(ordered)-1, int(len(ordered)*0.95))] if ordered else 0}
    return examples, stats


class CompletionCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, rows):
        import torch
        width = max(len(row["input_ids"]) for row in rows)
        batch = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        for row in rows:
            extra = width - len(row["input_ids"])
            batch["input_ids"].append(row["input_ids"] + [self.tokenizer.pad_token_id] * extra)
            batch["attention_mask"].append(row["attention_mask"] + [0] * extra)
            batch["labels"].append(row["labels"] + [-100] * extra)
        return {key: torch.tensor(values, dtype=torch.long) for key, values in batch.items()}
