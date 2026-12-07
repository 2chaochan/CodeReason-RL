import unittest
from grpo.common import ROOT,load_data,read_json
from grpo.fit16 import candidate_ids,fit_assessment

class FitDiagnosticChecks(unittest.TestCase):
    def test_candidates_are_train_only_mixed_success_and_deterministic(self):
        rows=load_data('v4')[0]['train'];profile=read_json(ROOT/'reports/experiments/grpo-train-profile-20261204/combined/metrics.json')
        ids=candidate_ids(profile,rows);tasks={t['task_id']:t for t in profile['tasks']}
        self.assertEqual(ids,candidate_ids(profile,list(reversed(rows))))
        self.assertGreaterEqual(len(ids),16)
        self.assertTrue(all(t.startswith('mbpp_train_') and 1<=tasks[t]['fully_passed']<=7 for t in ids))
        self.assertTrue(all(3<=tasks[t]['fully_passed']<=5 for t in ids[:16]))
        self.assertNotIn('mbpp_train_743',ids)
    def test_stable_gain_requires_last_three_and_independent_seed(self):
        base={'candidate_accuracy':.4}
        curve=[{'sampled':{'candidate_accuracy':x}} for x in (.6,.55,.56,.57)]
        self.assertTrue(fit_assessment(base,curve,base,{'candidate_accuracy':.55})['stable_fit_demonstrated'])
        curve[-2]['sampled']['candidate_accuracy']=.45
        self.assertFalse(fit_assessment(base,curve,base,{'candidate_accuracy':.55})['stable_fit_demonstrated'])
        self.assertFalse(fit_assessment(base,curve[:2],base,{'candidate_accuracy':.8})['stable_fit_demonstrated'])
if __name__=='__main__':unittest.main()
