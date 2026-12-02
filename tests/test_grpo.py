import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from grpo.common import ROOT, digest, load_config, load_data, resolve_adapter, write_json
from grpo.train import ExecutionReward
from grpo.compare import compare_runs
from grpo.backend import SSHJudge
from codereason.sandbox.client import InfrastructureError


class GrpoChecks(unittest.TestCase):
    def test_verified_data_and_groups(self):
        data, _ = load_data()
        self.assertEqual([len(data[s]) for s in ("train", "validation")], [342, 87])
        cfg = load_config(ROOT / "grpo/configs/default.json")
        self.assertEqual(cfg["generation_batch_size"], cfg["num_generations"])

    def test_configuration_rejects_partial_groups_and_unknown_keys(self):
        original = json.loads((ROOT / "grpo/configs/default.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for key, value in (("num_generations", 7), ("beta", float("nan")), ("unknown", 1), ("temperature", 0)):
                cfg = {**original, key: value}
                write_json(path, cfg)
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_reward_alignment_and_both_mappings(self):
        row = {"task_id": "one", "prompt": "problem"}
        backend = Mock()
        backend.batch.return_value = [{"task_id": "one", "syntax_valid": True, "total_tests": 3,
                                       "passed_tests": p, "status": "pass" if p == 3 else "wrong_answer"} for p in (1,3)]
        with tempfile.TemporaryDirectory() as tmp:
            bridge = ExecutionReward([row], backend, "dense", 2, tmp, 1)
            values = bridge(["problem"]*2, ["code1", "code2"], ["one"]*2, [[3,1],[4]])
            self.assertAlmostEqual(values[0], 1/3)
            self.assertEqual(values[1], 1)
            self.assertEqual(bridge.nonzero_groups, 1)
            records = [json.loads(l) for l in (Path(tmp)/"rollouts.jsonl").read_text().splitlines()]
            self.assertEqual(records[0]["rewards"]["binary"], 0)
            self.assertFalse(records[0]["truncated"])
            self.assertTrue(records[1]["truncated"])
            with self.assertRaises(ValueError):
                bridge(["wrong"]*2, ["a","b"], ["one"]*2)
            with self.assertRaises(ValueError):
                bridge(["problem"], ["a"], ["one"])
            with self.assertRaises(ValueError):
                bridge(["problem"]*2, ["a","b"], ["one","two"])

    def test_infrastructure_failure_never_becomes_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = Mock()
            backend.batch.side_effect = InfrastructureError("down")
            bridge = ExecutionReward([{"task_id":"one","prompt":"p"}], backend, "binary", 2, tmp, 1)
            with self.assertRaises(InfrastructureError):
                bridge(["p"]*2,["a","b"],["one"]*2)
            self.assertFalse((Path(tmp)/"rollouts.jsonl").exists())

    def test_comparison_accepts_only_reward_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"binary", Path(tmp)/"dense"
            for path, reward in ((a,"binary"),(b,"dense")):
                write_json(path/"run.json", {"identity":{"reward":reward,"config":{"seed":42}}})
                write_json(path/"metrics.json", {"value":1})
            self.assertEqual(set(compare_runs(a,b)), {"binary","dense"})
            write_json(b/"run.json", {"identity":{"reward":"dense","config":{"seed":43}}})
            with self.assertRaises(ValueError):
                compare_runs(a,b)

    def test_ssh_rejects_shell_in_target_before_connecting(self):
        with self.assertRaises(ValueError):
            SSHJudge("host;whoami", "/repo", "python3")

    def test_best_pointer_is_bounded_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "best_adapter/step-000050-attempt-0"
            adapter.mkdir(parents=True)
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            write_json(root / "best.json", {"adapter_directory":"best_adapter/step-000050-attempt-0", "adapter_sha256":digest(weights)})
            self.assertEqual(resolve_adapter(root/"best_adapter"), (adapter.resolve(), root.resolve()))
            weights.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                resolve_adapter(root/"best_adapter")


if __name__ == "__main__":
    unittest.main()
