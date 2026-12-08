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
