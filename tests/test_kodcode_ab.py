"""Real matched dataset checks and offline resumption of a monitor cache."""
import ast
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from grpo.common import fingerprint
from grpo.kodcode_ab import evaluate_monitor, load_experiment
from scripts.prepare_kodcode_ab import convert, plain_signature


class ExampleContrast(unittest.TestCase):
    def test_remove_both_calls_including_duplicates(self):
        task=dict(signature='def f(xs: List[int], n: int=2):', entry_point='f',
                  task_id='fixture',public_example='assert f([]) == []',public_test_name='test_empty',
                  prompt='P\n### Interface\n...',original_pytest=(
                    'from solution import f\n'
                    'def test_empty(): assert f([])==[]\n'
                    'def test_doubled(): assert f([1,2])==[2,4]\n'
                    'def test_duplicate(): assert f([1, 2]) == [2, 4]\n'
                    'def test_a():\n    x=[5]\n    assert f(x)==[10]\n'
                    'def test_b():\n    assert len(f([8]))==1\n'))
        pair=convert(task)
        self.assertEqual(pair['b'],'assert f([1, 2]) == [2, 4]')
        self.assertEqual(pair['signature'],'def f(xs, n=2):')
        self.assertEqual(pair['removed'],['test_doubled','test_duplicate','test_empty'])
        self.assertEqual(pair['hidden_test_function_count'],2)
        task['original_pytest'] = task['original_pytest'].split('def test_b()')[0]
        self.assertIsNone(convert(task))

    def test_plain_interface_keeps_calling_convention(self):
        self.assertEqual(plain_signature('def f(a: int, /, *xs: str, k: bool=False, **opts: Dict):'),
                         'def f(a, /, *xs, k=False, **opts):')

    def test_schedule_and_holdout(self):
        a,s,pa,ma=load_experiment('a')
        b,t,pb,mb=load_experiment('b')
        self.assertEqual(s,t)
        self.assertNotEqual(pa,pb)
        self.assertEqual(ma,mb)
        self.assertFalse({x['task_id'] for x in ma} & {x['task_id'] for x in s})
        for x,y in zip(a,b,strict=True):
            self.assertEqual({**x,'prompt':y['prompt']},y)
            self.assertNotEqual(x['prompt'],y['prompt'])
            self.assertEqual(x['prompt'].rsplit('### Example',1)[0],y['prompt'].rsplit('### Example',1)[0])
            args=ast.parse(y['prompt'].rsplit('### Example\n',1)[1].split('\n### Answer')[0]).body[0].test.left
            for node in args.args+[k.value for k in args.keywords]:
                value=ast.literal_eval(node)
                self.assertIsNotNone(value)
                if isinstance(value,(str,list,tuple,dict,set,bytes)):
                    self.assertTrue(value.strip() if isinstance(value,str) else value)

    def test_monitor_retries_judge_only_and_preserves_rng(self):
        class Policy:
            eval_cfg={'seed':42}
            calls=0
            def sample(self,row,seed,evaluation):
                if set(row)!={'task_id','prompt'}: raise AssertionError('private data exposed')
                random.seed(seed)
                self.calls+=1
                return [{'completion':'stub'}]*8
        class Judge:
            identity={'mock':True}
            fail=True
            def batch(self,requests):
                if self.fail:raise ConnectionError()
                return [dict(task_id=t['task_id'],tests_sha256=fingerprint(t['hidden_pytest']),reward=int(i==0))
                        for i,(_,t) in enumerate(requests)]
        monitor=[dict(task_id='fixture',prompt='question',split='monitor',hidden_pytest='hidden')]
        with TemporaryDirectory() as tmp:
            policy=Policy(); judge=Judge()
            before=random.getstate()
            with self.assertRaises(ConnectionError):
                evaluate_monitor(policy,judge,monitor,Path(tmp),'policy_a')
            self.assertEqual(random.getstate(),before)
            judge.fail=False
            self.assertEqual(evaluate_monitor(policy,judge,monitor,Path(tmp),'policy_a')['pass1'],.125)
            self.assertEqual(policy.calls,1)
            with self.assertRaises(ValueError):
                evaluate_monitor(policy,judge,monitor,Path(tmp),'policy_b')
            with self.assertRaises(ValueError):
                evaluate_monitor(policy,judge,[{**monitor[0],'split':'train'}],Path(tmp),'policy_a')


if __name__=='__main__':
    unittest.main()
