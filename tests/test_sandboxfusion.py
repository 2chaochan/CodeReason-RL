import os,unittest
from unittest.mock import Mock
import test_rlvr_judge as legacy
from codereason.sandbox.factory import function_sandbox,stdio_sandbox
from codereason.sandbox.client import InfrastructureError

@unittest.skipUnless(os.environ.get('RLVR_FUSION_TESTS')=='1','explicit SandboxFusion acceptance required')
class FusionChecks(legacy.DockerChecks):
    __unittest_skip__=os.environ.get('RLVR_FUSION_TESTS')!='1'
    __unittest_skip_why__='explicit SandboxFusion acceptance required'
    expected_uid=1000
    @classmethod
    def setUpClass(cls):
        cls.backend=function_sandbox(backend='sandboxfusion');cls.backend.preflight()
    def test_stdio_positive_negative_timeout(self):
        s=stdio_sandbox(backend='sandboxfusion');s.preflight()
        tests=[{'input':'3 4\n','output':'7'},{'input':'-3 5\n','output':'2'}]
        self.assertEqual(s.judge('print(sum(map(int,input().split())))',tests)['status'],'pass')
        self.assertEqual(s.judge('print(7)',tests)['passed'],1)
        self.assertEqual(s.judge('print("PASS")',tests)['passed'],0)
        self.assertEqual(s.judge('while True: pass',tests,stop_on_failure=True)['status'],'timeout')
    def test_public_pair_fixture(self):
        from codereason.sandbox.judge import evaluate
        t={'task_id':'pair','entry_point':'f','fixture_types':['Pair'],'tests':['assert f([Pair(1,2),Pair(3,4)]) == 10']}
        self.assertEqual(evaluate('def f(xs): return sum(x.a+x.b for x in xs)',t,self.backend)['status'],'pass')
        self.assertEqual(evaluate('def f(xs): return 0',t,self.backend)['status'],'wrong_answer')
    def test_public_node_fixture(self):
        from codereason.sandbox.judge import evaluate
        t={'task_id':'node','entry_point':'f','fixture_types':['Node'],'test_setup_code':'root=Node(1)\nroot.left=Node(2)\nroot.left.right=Node(3)',
           'tests':['assert f(root) == 3']}
        self.assertEqual(evaluate('def f(n): return 0 if n is None else 1+max(f(n.left),f(n.right))',t,self.backend)['status'],'pass')
        self.assertEqual(evaluate('def f(n): return 0',t,self.backend)['status'],'wrong_answer')
    def test_disconnected_service_is_not_zero_reward(self):
        s=function_sandbox(backend='sandboxfusion',url='http://127.0.0.1:1')
        with self.assertRaises(InfrastructureError):s.call('def add(a,b):return a+b','add',(1,2),{})
    def test_sandbox_error_and_bad_schema_are_infrastructure(self):
        s=function_sandbox(backend='sandboxfusion')
        for body in [b'{"status":"SandboxError","run_result":null}',b'{}',b'[]',b'not json']:
            response=Mock();response.read.return_value=body
            context=Mock();context.__enter__=Mock(return_value=response);context.__exit__=Mock(return_value=False)
            s.opener.open=Mock(return_value=context)
            with self.assertRaises(InfrastructureError):s.call('def f():return 1','f',(),{})

if __name__=='__main__':unittest.main()
