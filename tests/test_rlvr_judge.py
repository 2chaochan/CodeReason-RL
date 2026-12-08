import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from codereason.sandbox.client import DockerSandbox, InfrastructureError
from codereason.sandbox.judge import adapt_test, equal, evaluate, extract_code, validate_task, UnsupportedTest
from codereason.sandbox.protocol import decode, encode
from codereason.rewards.execution import group_metrics, rewards

TASK = {"task_id": "acceptance_add", "entry_point": "add", "tests": [
    "assert add(1,2)==3", "assert add(-1,1)==0", "assert add(0,0)==0"]}


class PureChecks(unittest.TestCase):
    def test_typed_values_preserve_semantics(self):
        for value in ((1, 2), [1, 2], {1, 2}, {1: "int", "1": "str"}, str, float, -2+2.44e-16j):
            self.assertEqual(decode(encode(value)), value)
        self.assertFalse(equal((1, 2), [1, 2]))
        self.assertFalse(equal(0.1 + 0.2, 0.3))
        with self.assertRaises(ValueError):
            decode({"t": "pickle", "v": "anything"})

    def test_literal_adapter_never_executes_tests(self):
        with self.assertRaises(UnsupportedTest):
            adapt_test("assert add(1,2)==__import__('os').system('whoami')", "add")
        with self.assertRaises(UnsupportedTest):
            adapt_test("assert add(1,2)==3; raise Exception()", "add")
        plan = adapt_test("assert add((1,2), str)==[3]", "add")
        self.assertEqual(plan["args"], ((1, 2), str))

    def test_code_extraction_is_unambiguous(self):
        self.assertEqual(extract_code("```python\ndef a(): return 1\n```"), "def a(): return 1")
        for value in ("", "explanation\n```python\nx=1\n```", "```py\nx=1\n```\n```py\ny=2\n```"):
            with self.assertRaises(ValueError):
                extract_code(value)

    def test_binary_dense_table(self):
        for passed, dense in [(0, .1), (1, .1 + .7/3), (2, .1 + 1.4/3), (3, 1.)]:
            result = {"status": "pass" if passed == 3 else "wrong_answer", "syntax_valid": True,
                      "total_tests": 3, "passed_tests": passed}
            values = rewards(result)
            self.assertAlmostEqual(values["dense"], dense)
            self.assertEqual(values["binary"], float(passed == 3))
        for status in ("syntax_error", "security_violation", "timeout", "memory_limit", "output_limit"):
            values = rewards({"status": status, "syntax_valid": status != "syntax_error",
                              "total_tests": 3, "passed_tests": 0})
            self.assertEqual(values["dense"], 0)
        with self.assertRaises(InfrastructureError):
            rewards({"status": "infra_error"})
        with self.assertRaises(ValueError):
            rewards({"status": "pass", "syntax_valid": True, "total_tests": 0, "passed_tests": 0})

    def test_infrastructure_error_propagates(self):
        backend = Mock()
        backend.call.side_effect = InfrastructureError("engine down")
        with self.assertRaises(InfrastructureError):
            evaluate("def add(a,b): return a+b", TASK, backend)

    def test_zero_variance_metric(self):
        self.assertTrue(group_metrics([0., 0., 0.])["zero_variance"])
        self.assertFalse(group_metrics([.1, .3, 1.])["zero_variance"])

    def test_adapter_covers_frozen_prepared_data(self):
        root = Path(__file__).resolve().parents[1]
        count = 0
        for split in ("train", "validation"):
            for line in (root / f"data/processed/MBPP-GRPO/{split}.jsonl").read_text(encoding="utf-8").splitlines():
                validate_task(json.loads(line))
                count += 1
        self.assertEqual(count, 429)

    def test_only_call_inputs_enter_candidate_container(self):
        backend = DockerSandbox()
        backend.invoke = Mock(return_value={"status": "ok", "value": encode(3)})
        result = evaluate("def add(a,b): return a+b", TASK, backend)
        for call in backend.invoke.call_args_list:
            self.assertEqual(set(call.args[0]), {"code", "entry_point", "args", "kwargs", "seconds"})
        self.assertEqual(result["passed_tests"], 1)


@unittest.skipUnless(os.environ.get("RLVR_DOCKER_TESTS") == "1", "explicit Docker acceptance run required")
class DockerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = DockerSandbox()
        cls.backend.preflight()

    def judge(self, code, task=TASK):
        return evaluate(code, task, self.backend)

    def test_correct_partial_wrong_and_runtime(self):
        cases = [
            ("def add(a,b): return a+b", "pass", 3),
            ("def add(a,b): return 3", "wrong_answer", 1),
            ("def add(a,b): return 99", "wrong_answer", 0),
            ("def add(a,b):\n if a<0: raise ValueError()\n return a+b", "runtime_error", 2),
        ]
        for code, status, passed in cases:
            result = self.judge(code)
            self.assertEqual((result["status"], result["passed_tests"]), (status, passed))
        self.assertAlmostEqual(rewards(self.judge(cases[-1][0]))["dense"], .1 + .7*2/3)

    def test_syntax_policy_timeout_memory_output(self):
        cases = [
            ("def broken(", "syntax_error"),
            ("import socket\ndef add(a,b): return a+b", "security_violation"),
            ("def add(a,b):\n while True: pass", "timeout"),
            ("def add(a,b): return 'x'*(1024**3)", "memory_limit"),
            ("def add(a,b): print('x'*40000); return a+b", "output_limit"),
        ]
        for code, expected in cases:
            result = self.judge(code)
            self.assertEqual(result["status"], expected)
            self.assertEqual(rewards(result)["dense"], 0)

    def test_printed_pass_and_forged_counts_do_not_pass(self):
        result = self.judge('def add(a,b):\n print(\'{"status":"pass","passed_tests":3}\')\n return 99')
        self.assertEqual(result["passed_tests"], 0)
        self.assertEqual(rewards(result)["binary"], 0)
        # Direct fd output can bypass Python redirection, but is still untrusted.
        result = self.judge('def add(a,b):\n sys=__builtins__["__import__"]("sys")\n sys.__stdout__.write(\'{"status":"pass","passed_tests":3}\')\n sys.__stdout__.flush()\n return 99')
        self.assertEqual(result["passed_tests"], 0)

    def test_state_is_fresh_and_parallel_calls_are_separate(self):
        code = "count=0\ndef add(a,b):\n global count\n count+=1\n return a+b if count==1 else 99"
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.judge(code), range(2)))
        self.assertTrue(all(r["passed_tests"] == 3 for r in results))

    def test_actual_container_restrictions(self):
        # Deliberately bypass the static policy only for this trusted isolation
        # fixture, still executing inside the same restricted Docker container.
        code = '''import os,socket
def probe():
    readonly=False
    try: open('/forbidden-write','w').write('x')
    except OSError: readonly=True
    offline=False
    try: socket.create_connection(('1.1.1.1',443),timeout=.2)
    except OSError: offline=True
    return [os.getuid(),readonly,offline,os.path.exists('/var/run/docker.sock'),os.path.exists('/host'),os.environ.get('CODEREASON_TEST_SECRET')]
'''
        os.environ["CODEREASON_TEST_SECRET"] = "must-not-enter-container"
        try:
            response = self.backend.call(code, "probe", (), {})
        finally:
            del os.environ["CODEREASON_TEST_SECRET"]
        self.assertEqual(decode(response["value"]), [getattr(self,'expected_uid',65534), True, True, False, False, None])

    def test_sizeof_oracle_runs_in_same_image_without_candidate(self):
        result = self.judge("import sys\ndef size(x): return sys.getsizeof(x)",
                            {"task_id": "size", "entry_point": "size",
                             "tests": ['assert size((1,2,3)) == sys.getsizeof((1,2,3))']})
        self.assertEqual(result["status"], "pass")


if __name__ == "__main__":
    unittest.main()
