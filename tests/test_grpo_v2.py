from collections import Counter
import json
import unittest

from grpo.common import ROOT, digest, load_data, training_schedule
from grpo.curation import additional_cases
from scripts.prepare_grpo_v2 import select


class CurriculumChecks(unittest.TestCase):
    def test_frozen_validation_and_weighted_schedule(self):
        v1, _ = load_data()
        v2, _ = load_data("v2")
        self.assertEqual(v1["validation"], v2["validation"])
        original = ROOT / "data/processed/MBPP-GRPO-Verified/validation.jsonl"
        revised = ROOT / "data/processed/MBPP-GRPO-v2/validation.jsonl"
        self.assertEqual(digest(original), digest(revised))
        self.assertEqual(len(v2["train"]), 220)
        schedule = training_schedule(v2["train"])
        counts = Counter(r["task_id"] for r in schedule)
        self.assertEqual(len(schedule), 457)
        for row in v2["train"]:
            self.assertEqual(counts[row["task_id"]], row["sampling_weight"])
        self.assertNotIn("mbpp_train_743", counts)

    def test_original_assertions_and_prompts_preserved(self):
        v1 = {r["task_id"]:r for r in load_data()[0]["train"]}
        augmented = set()
        for row in load_data("v2")[0]["train"]:
            parent = v1[row["task_id"]]
            self.assertEqual(parent["tests"], row["tests"][:len(parent["tests"])])
            self.assertEqual(parent["prompt"], row["prompt"])
            if len(row["tests"]) > len(parent["tests"]):
                augmented.add(row["source_task_id"])
        self.assertEqual(augmented, set(additional_cases()))

    def test_nontraining_observation_rejected(self):
        rows = load_data()[0]["train"]
        with self.assertRaises(ValueError):
            select(rows, [{"task_id":"mbpp_validation_593"}])
        for weight in (0, -1, True, 1.5, 9):
            with self.assertRaises(ValueError):
                training_schedule([{"sampling_weight":weight}])

    def test_selection_reproducible_from_training_observations(self):
        prior = ROOT / "reports/experiments/grpo4090-20261202/dense/rollouts.jsonl"
        observed = [json.loads(line) for line in prior.read_text(encoding="utf-8").splitlines()]
        actual = select(load_data()[0]["train"], observed)
        expected = ROOT / "data/processed/MBPP-GRPO-v2/selection.jsonl"
        self.assertEqual(actual, [json.loads(line) for line in expected.read_text(encoding="utf-8").splitlines()])


if __name__ == "__main__":
    unittest.main()
