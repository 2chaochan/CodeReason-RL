import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from grpo.common import fingerprint, load_data, read_json, write_json
from grpo.sample_diagnostic import (check_generation, check_judgement, compare, evaluate_task,
                                    make_judgement, summarize, task_paths, task_seed)
from codereason.sandbox.client import InfrastructureError


class SamplingDiagnosticChecks(unittest.TestCase):
    def setUp(self):
        self.splits, self.data = load_data("v2")
        self.row = self.splits["validation"][0]
        self.candidates = [dict(kind="greedy", sample_index=None, completion="greedy code", generated_tokens=3, truncated=False),
                           dict(kind="sampled", sample_index=0, completion="sample code 0", generated_tokens=4, truncated=False),
                           dict(kind="sampled", sample_index=1, completion="sample code 1", generated_tokens=5, truncated=True)]

    def results(self):
        return [dict(task_id=self.row["task_id"], tests_sha256=fingerprint(self.row["tests"]),
                     syntax_valid=True, total_tests=3, passed_tests=p, status="pass" if p==3 else "wrong_answer")
                for p in (0, 3, 1)]

    def run_info(self, out, adapter=None):
        identity = {"protocol":"unit-fixture", "data_version":"v2", "data":self.data,
                    "task_ids":[self.row["task_id"]], "debug_subset":True,
                    "sampling":{"samples":2, "seed":42}, "adapter":adapter}
        run = {"identity":identity, "fingerprint":fingerprint(identity)}
        write_json(Path(out)/"run.json",run)
        return run

    def test_judge_outage_persists_candidates_and_resume_never_resamples(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.run_info(d)
            gen = Mock(return_value=self.candidates)
            backend = Mock()
            backend.batch.side_effect = InfrastructureError("offline")
            with self.assertRaises(InfrastructureError):
                evaluate_task(self.row,d,run["fingerprint"],2,42,gen,backend)
            gp,jp = task_paths(d,self.row["task_id"])
            self.assertTrue(gp.exists()); self.assertFalse(jp.exists())
            self.assertEqual(summarize(d)["judged_tasks"],0)
            self.assertFalse(summarize(d)["complete"])
            backend.batch.side_effect=None;backend.batch.return_value=self.results()
            no_regeneration=Mock(side_effect=AssertionError("resampled"))
            evaluate_task(self.row,d,run["fingerprint"],2,42,no_regeneration,backend)
            evaluate_task(self.row,d,run["fingerprint"],2,42,no_regeneration,backend)
            no_regeneration.assert_not_called()
            self.assertEqual(backend.batch.call_count,2)  # One failure, one successful judgement.
            metrics=summarize(d)
            self.assertTrue(metrics["complete"])
            self.assertEqual(metrics["greedy_passed"],0)
            self.assertEqual(metrics["sampled_passed"],1)
            self.assertEqual(metrics["tasks_with_any_sample_pass"],1)
            self.assertEqual(metrics["sampled_candidate_accuracy"],.5)

    def test_generation_identity_seed_count_and_text_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            g=evaluate_task(self.row,d,"binding",2,42,Mock(return_value=self.candidates))
            for key,value in (("binding","other"),("task_seed",g["task_seed"]+1),("task_id","another")):
                bad={**g,key:value}
                with self.assertRaises(ValueError):check_generation(bad,self.row,"binding",2,42)
            bad=copy.deepcopy(g);bad["candidates"][1]["completion"]="modified"
            with self.assertRaises(ValueError):check_generation(bad,self.row,"binding",2,42)
            with self.assertRaises(ValueError):check_generation(g,self.row,"binding",8,42)
            self.assertEqual(task_seed(42,self.row["task_id"]),g["task_seed"])
            self.assertNotEqual(task_seed(43,self.row["task_id"]),g["task_seed"])

    def test_wrong_task_tests_and_stale_response_cannot_assign_rewards(self):
        with tempfile.TemporaryDirectory() as d:
            g=evaluate_task(self.row,d,"binding",2,42,Mock(return_value=self.candidates))
            for field,value in (("task_id","wrong"),("tests_sha256","wrong"),("total_tests",2)):
                rs=self.results();rs[0][field]=value
                with self.assertRaises(ValueError):make_judgement(g,self.row,rs)
            judged=make_judgement(g,self.row,self.results())
            judged["generation_sha256"]="stale"
            with self.assertRaises(ValueError):check_judgement(judged,g,self.row)

    def test_comparison_requires_complete_matched_runs_and_primary_greedy(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"sft",Path(d)/"rl"
            for out,adapter in ((a,None),(b,{"weights_sha256":"fixture"})):
                run=self.run_info(out,adapter)
                backend=Mock();backend.batch.return_value=self.results()
                evaluate_task(self.row,out,run["fingerprint"],2,42,Mock(return_value=self.candidates),backend)
            result=compare(a,b,Path(d)/"comparison.json")
            self.assertEqual(result["sft"]["greedy_pass_at_1"],0)
            self.assertEqual(result["rl"]["empirical_any_success_at_n"],1)
            run=read_json(b/"run.json");run["identity"]["sampling"]["seed"]=123
            write_json(b/"run.json",run)
            with self.assertRaises(ValueError):compare(a,b,Path(d)/"bad.json")


if __name__ == "__main__":
    unittest.main()
