import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from codereason.sandbox.stdio import StdioSandbox

class StdioIntegration(unittest.TestCase):
    def test_real_docker_stdio_and_wrong_answer(self):
        s=StdioSandbox();t=[{'input':'3 4\n','output':'7\n'},{'input':'2 5\n','output':'7\n'}]
        self.assertEqual(s.judge('import sys\nif __name__=="__main__":\n print(sum(map(int,sys.stdin.buffer.read().split())))',t)['status'],'pass')
        self.assertEqual(s.judge('print(0)',t)['passed'],0)
    def test_timeout_and_output_limit(self):
        s=StdioSandbox();t=[{'input':'','output':'1'}]
        self.assertEqual(s.judge('while True: pass',t)['status'],'timeout')
        self.assertEqual(s.judge('print("x"*100000)',t)['status'],'output_limit')
if __name__=='__main__':unittest.main()
