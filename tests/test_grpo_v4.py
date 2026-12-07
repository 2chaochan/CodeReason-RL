import unittest
from grpo.common import ROOT,load_data,training_schedule,digest
from grpo.profile_train import load_pool
class FullPoolChecks(unittest.TestCase):
    def test_full_usable_pool_and_unmodified_validation(self):
        splits,_=load_data('v4');rows,pool=load_pool()
        expected={r['task_id'] for r in rows if r['task_id'] not in pool['quarantined']}
        self.assertEqual({r['task_id'] for r in splits['train']},expected)
        self.assertEqual(len(splits['train']),341);self.assertEqual(len(training_schedule(splits['train'])),341)
        self.assertEqual(digest(ROOT/'data/processed/MBPP-GRPO-v4/validation.jsonl'),digest(ROOT/'data/processed/MBPP-GRPO-Verified/validation.jsonl'))
    def test_parent_tests_and_uniform_weights(self):
        parents={r['task_id']:r for r in load_pool()[0]}
        for row in load_data('v4')[0]['train']:
            self.assertEqual(row['sampling_weight'],1)
            for key in ('prompt','reference_code','tests'):self.assertEqual(row[key],parents[row['task_id']][key])
if __name__=='__main__':unittest.main()
