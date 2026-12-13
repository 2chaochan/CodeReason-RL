"""Hidden-pytest binary reward. Candidate code runs only inside SandboxFusion."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json

from grpo.common import ROOT, digest, fingerprint, read_json
from grpo.kodcode_pool import RUNNER
from codereason.sandbox.client import InfrastructureError
from codereason.sandbox.fusion import FusionTransport
from codereason.sandbox.judge import extract_code


def candidate_code(completion):
    code = extract_code(completion)
    tree = ast.parse(code)
    # Keep ordinary Python/stdlib task semantics, including the pool's file tasks.
    # Reject explicit judge manipulation before running it. Container isolation is
    # still required; this is not a general Python security boundary.
    forbidden_imports = {'pytest', '_pytest', 'unittest', 'inspect', 'ctypes', 'resource', 'signal', 'builtins'}
    forbidden_calls = {'exit', 'quit', '__import__', 'globals', 'locals', 'vars', 'setattr', 'delattr'}
    forbidden_attrs = {'_exit', 'system', 'popen', 'kill', 'execv', 'execve', '_getframe', 'settrace', 'setprofile',
                       '__dict__', '__subclasses__', '__mro__', '__globals__', '__code__', '__closure__', '__getattribute__'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split('.')[0] in forbidden_imports for a in node.names):
            raise ValueError('judge manipulation import')
        if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in forbidden_imports:
            raise ValueError('judge manipulation import')
        if isinstance(node, ast.Name) and node.id == '__builtins__':
            raise ValueError('process escape')
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            raise ValueError('judge manipulation attribute')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
            raise ValueError('judge manipulation call')
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr=='import_module'
                and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value in forbidden_imports):
            raise ValueError('judge manipulation dynamic import')
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and any(
                x in node.value for x in ('result.json', 'test_candidate.py', '_pytest', '__builtins__')):
            raise ValueError('judge internals')
    return code


class KodCodeJudge:
    def __init__(self, url=None, workers=2, *, example_split=None):
        self.url, self.workers = url, workers
        self.example_split = example_split
        if example_split is None:
            manifest=read_json(ROOT/'data/processed/KodCode-RL-Pool-v1/manifest.json')
            reference=ROOT/'reports/experiments/kodcode-rl-pool-v1/reference-results.jsonl'
            reference_hash=manifest['reference_results_sha256']
        else:
            if example_split not in ('train','monitor'):
                raise ValueError('Unknown experiment split')
            from grpo.kodcode_ab import FOLDER, verified_manifest, read_rows
            manifest=verified_manifest()
            reference=FOLDER/'reference-results.jsonl'
            reference_hash=manifest['artifacts'][reference.name]
            self.allowed={r['task_id']:fingerprint(r['hidden_pytest'])
                          for r in read_rows(FOLDER/'tasks.private.jsonl') if r['split']==example_split}
        if digest(reference)!=reference_hash:raise InfrastructureError('Frozen hidden case evidence changed')
        checked=[json.loads(line) for line in reference.read_text(encoding='utf8').splitlines()]
        self.expected_cases={r['task_id']:r['hidden']['collected'] for r in checked if r['accepted']}
        transport = FusionTransport(); transport.configure(url)
        probe = transport.request('import sys,json; sys.path.insert(0,"/tmp/codereason-pytest"); '
                                  'import pytest,numpy; print(json.dumps({"pytest":pytest.__version__,"numpy":numpy.__version__,"python":sys.version}))')
        if probe['run_result'].get('return_code') != 0:
            raise InfrastructureError('Install sandbox pytest with scripts/setup_kodcode_pytest.py')
        self.identity = {'engine': 'sandboxfusion-hidden-pytest-v1', 'runtime': json.loads(probe['run_result']['stdout']),
                         'runner_sha256': fingerprint(RUNNER), 'binary': 'all hidden cases pass; public test absent',
                         'workers':workers,'reference_cases_sha256':reference_hash}
        if example_split is not None:
            if any(self.identity[k]!=manifest['judge'][k] for k in ('engine','runtime','runner_sha256')):
                raise InfrastructureError('Example experiment judge runtime changed')
            self.identity['example_split']=example_split
        if self.identity['runtime']['pytest'] != '8.3.5': raise InfrastructureError('Wrong sandbox pytest version')

    def one(self, completion, task):
        if self.example_split is None:
            if task.get('format') != 'kodcode_pytest_public_example_v1' or task.get('split') != 'train':
                raise ValueError('KodCode training task required')
        elif (task.get('format')!='kodcode_example_ab_v2' or task.get('split')!=self.example_split
              or self.allowed.get(task['task_id'])!=fingerprint(task['hidden_pytest'])
              or task['task_id'] not in self.expected_cases):
            raise ValueError('Wrong split or hidden tests for example experiment')
        tests = task['hidden_pytest']
        if task['hidden_test_function_count'] < 2: raise ValueError('Missing hidden tests')
        expected=self.expected_cases.get(task['task_id'], task.get('expected_hidden_cases'))
        if type(expected) is not int or expected<2:raise ValueError('Missing frozen hidden case count')
        base = {'task_id': task['task_id'], 'tests_sha256': fingerprint(tests)}
        try: code = candidate_code(completion)
        except (SyntaxError, ValueError, RecursionError):
            return {**base, 'reward': 0, 'status': 'invalid_code_or_policy', 'collected': 0, 'passed': 0}
        for attempt in range(3):
            try:
                transport = FusionTransport(); transport.configure(self.url)
                reply = transport.request(RUNNER, json.dumps({'code': code, 'tests': tests}), timeout=20)
                run = reply['run_result']
                if run.get('return_code') != 0 or run['status'] != 'Finished':
                    raise InfrastructureError('Pytest supervisor failed; no reward assigned')
                result = json.loads(run['stdout'])
                if ('No module named' in result.get('stderr_tail', '') and 'pytest' in result.get('stderr_tail', '')):
                    raise InfrastructureError('Sandbox pytest missing; no reward assigned')
                collected, passed = result['collected'], result.get('passed', 0)
                if type(collected) is not int or type(passed) is not int or not 0 <= passed <= collected:
                    raise InfrastructureError('Invalid pytest counts; no reward assigned')
                success = (result['exit_code'] == 0 and collected == expected and collected == passed
                           and not result.get('skipped') and not result.get('failed'))
                return {**base, 'reward': int(success), 'status': 'pass' if success else 'fail',
                        'collected': collected, 'passed': passed, 'expected_cases':expected, 'execution': result}
            except (InfrastructureError, ValueError, KeyError, TypeError):
                if attempt == 2: raise InfrastructureError('Hidden pytest unavailable/invalid; no reward assigned') from None

    def batch(self, requests):
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            return list(executor.map(lambda item: self.one(*item), requests))
