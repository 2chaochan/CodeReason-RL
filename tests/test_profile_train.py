import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

from grpo.common import fingerprint,read_json,write_json
from grpo.profile_train import (difficulty,load_pool,check_generation,evaluate_task,
                                summarize,merge_shards,task_result)
from grpo.sample_diagnostic import task_paths,make_judgement
from codereason.sandbox.client import InfrastructureError


class TrainingProfileChecks(unittest.TestCase):
    def setUp(self):
        self.rows,self.info=load_pool();self.row=self.rows[0]
        self.cs=[dict(kind="sampled",sample_index=i,completion=f"candidate {i}",generated_tokens=4,truncated=False) for i in range(8)]

    def results(self,row,counts):
        n=len(row["tests"])
        return [dict(task_id=row["task_id"],tests_sha256=fingerprint(row["tests"]),total_tests=n,
                     passed_tests=c,syntax_valid=True,status="pass" if c==n else "wrong_answer") for c in counts]

    def identity(self,out,rows,shard=0):
        ident={"pool":self.info,"task_ids":[r["task_id"] for r in rows],"sampling":{"samples":8,"seed":42},
               "debug_subset":False,"shard":{"count":2,"index":shard},"model":"unit-fixture"}
        run={"identity":ident,"fingerprint":fingerprint(ident)};write_json(Path(out)/"run.json",run)
        return run

    def test_all_nine_category_boundaries(self):
        self.assertEqual([difficulty(i) for i in range(9)],
                         ["Extreme Hard","Hard","Hard","Medium","Medium","Medium","Easy","Easy","Mastered"])
        for bad in (-1,9,True,1.5):
            with self.assertRaises(ValueError):difficulty(bad)

    def test_pool_is_unique_train_only_and_keeps_quarantine(self):
        self.assertEqual(len(self.rows),342)
        self.assertEqual(len({r["task_id"] for r in self.rows}),342)
        self.assertTrue(all(r["split"]=="train" and r["task_id"].startswith("mbpp_train_") for r in self.rows))
        self.assertEqual(len(self.info["v2_tasks"]),220)
        self.assertIn("mbpp_train_743",self.info["quarantined"])

    def test_outage_keeps_eight_candidates_and_resume_does_not_regenerate(self):
        with tempfile.TemporaryDirectory() as d:
            run=self.identity(d,[self.row]);backend=Mock();backend.batch.side_effect=InfrastructureError("offline")
            with self.assertRaises(InfrastructureError):evaluate_task(self.row,d,run["fingerprint"],42,Mock(return_value=self.cs),backend)
            before=task_paths(d,self.row["task_id"])[0].read_bytes()
            self.assertEqual(summarize(d)["judged_tasks"],0)
            backend.batch.side_effect=None;backend.batch.return_value=self.results(self.row,[len(self.row["tests"])]+[0]*7)
            generate=Mock(side_effect=AssertionError("resampled"))
            evaluate_task(self.row,d,run["fingerprint"],42,generate,backend)
            evaluate_task(self.row,d,run["fingerprint"],42,generate,backend)
            generate.assert_not_called();self.assertEqual(task_paths(d,self.row["task_id"])[0].read_bytes(),before)
            m=summarize(d);self.assertTrue(m["complete"]);self.assertEqual(m["tasks"][0]["difficulty"],"Hard")

    def test_candidate_corruption_and_seven_draws_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            g=evaluate_task(self.row,d,"binding",42,Mock(return_value=self.cs))
            for field,value in (("task_seed",0),("task_id","mbpp_validation_511"),("binding","wrong")):
                bad={**g,field:value}
                with self.assertRaises(ValueError):check_generation(bad,self.row,"binding",42)
            bad=copy.deepcopy(g);bad["candidates"]=bad["candidates"][:7]
            with self.assertRaises(ValueError):check_generation(bad,self.row,"binding",42)

    def test_zero_full_pass_can_still_have_dense_signal_and_quarantine_has_no_priority(self):
        with tempfile.TemporaryDirectory() as d:
            g=evaluate_task(self.row,d,"binding",42,Mock(return_value=self.cs))
            j=make_judgement(g,self.row,self.results(self.row,[0,1,0,1,0,1,0,1]))
            r=task_result(self.row,g,j,self.info)
            self.assertEqual(r["difficulty"],"Extreme Hard");self.assertFalse(r["binary_has_relative_signal"])
            self.assertFalse(r["dense_group"]["zero_variance"])
            j=make_judgement(g,self.row,self.results(self.row,[len(self.row["tests"])]+[0]*7))
            info={**self.info,"quarantined":{self.row["task_id"]:"fixture"}}
            self.assertFalse(task_result(self.row,g,j,info)["priority_grpo"])

    def test_merge_requires_complete_nonoverlapping_matched_shards(self):
        rows=self.rows[:2]
        with tempfile.TemporaryDirectory() as d,patch('grpo.profile_train.load_pool',return_value=(rows,self.info)):
            dirs=[Path(d)/str(i) for i in range(2)]
            for i,(out,row) in enumerate(zip(dirs,rows)):
                run=self.identity(out,[row],i);backend=Mock();backend.batch.return_value=self.results(row,[len(row["tests"])]*8)
                evaluate_task(row,out,run["fingerprint"],42,Mock(return_value=self.cs),backend)
            m=merge_shards(dirs,Path(d)/"combined")
            self.assertTrue(m["complete"]);self.assertEqual(m["sampled_candidates"],16)
            self.assertEqual(m["difficulty_counts_eligible"]["Mastered"],2)
            with self.assertRaises(ValueError):merge_shards([dirs[0],dirs[0]],Path(d)/"overlap")
            with self.assertRaises(ValueError):merge_shards([dirs[0]],Path(d)/"missing")
            task_paths(dirs[1],rows[1]["task_id"])[1].unlink()
            with self.assertRaises(ValueError):merge_shards(dirs,Path(d)/"incomplete")


if __name__=="__main__":unittest.main()
