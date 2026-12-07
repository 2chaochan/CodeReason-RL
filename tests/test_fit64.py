import unittest
from grpo.common import ROOT,read_json,load_data
from grpo.fit64 import select64
class StageTwoChecks(unittest.TestCase):
    def test_fixed64_training_only_contains_previous16_and_mixed_success(self):
        rows=load_data('v4')[0]['train'];profile=read_json(ROOT/'reports/experiments/grpo-train-profile-20261204/combined/metrics.json')
        ids=select64(profile,rows);tasks={t['task_id']:t for t in profile['tasks']}
        previous=read_json(ROOT/'reports/experiments/grpo-fit16-20261207/fit/selection.json')['task_ids']
        self.assertEqual(len(set(ids)),64);self.assertTrue(set(previous).issubset(ids))
        self.assertTrue(all(t.startswith('mbpp_train_') and 1<=tasks[t]['fully_passed']<=7 for t in ids))
        self.assertTrue(set(ids).isdisjoint({r['task_id'] for r in load_data('v4')[0]['validation']}))
    def test_eight_epochs_and_matched_evaluation_cadence(self):
        cfg=read_json(ROOT/'grpo/configs/fit64.json')
        self.assertEqual(cfg['max_steps'],64*8);self.assertEqual(cfg['eval_steps'],64)
        self.assertEqual(cfg['num_generations'],8);self.assertEqual(cfg['save_steps'],16)
if __name__=='__main__':unittest.main()
