"""CPU-only KodCode curation helpers. Dataset code executes only in SandboxFusion.

This pytest adapter is for reference gates, not a replacement for the frozen MBPP
judge. Production GRPO wiring and adversarial reward acceptance are separate work.
"""
import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from codereason.sandbox.fusion import FusionTransport
from codereason.sandbox.client import InfrastructureError


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def canon(node):
    return ast.dump(node, include_attributes=False)


def convert(row):
    """Extract a literal example, retain original pytest context for hidden cases."""
    solution = ast.parse(row['solution'])
    tests = ast.parse(row['test'])
    info = row['test_info'] or []
    if len(info) != 1:
        raise ValueError('multiple_interfaces')
    entry = info[0]['function_name']
    functions = [n for n in solution.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(functions) != 1 or any(isinstance(n, ast.ClassDef) for n in solution.body):
        raise ValueError('not_ordinary_function')
    function = functions[0]
    if function.decorator_list or any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(function)):
        raise ValueError('decorated_or_generator_interface')
    if any(isinstance(n, ast.ImportFrom) and n.module == 'solution' and
           any(a.name != entry or a.asname for a in n.names) for n in tests.body):
        raise ValueError('extra_solution_imports')
    if not any(isinstance(n, ast.ImportFrom) and n.module == 'solution' and
               any(a.name == entry for a in n.names) for n in tests.body):
        raise ValueError('unsupported_solution_import')
    # Imports/fixtures/helpers stay unchanged. Never expose fixture/reference code.
    test_functions = [n for n in tests.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test')]
    if len({n.name for n in test_functions}) != len(test_functions):
        raise ValueError('duplicate_test_function_names')
    examples = []
    for n in test_functions:
        if n.decorator_list or n.args.args or n.args.kwonlyargs or n.args.vararg or n.args.kwarg:
            continue
        if len(n.body) != 1 or not isinstance(n.body[0], ast.Assert):
            continue
        assertion = n.body[0]
        expr = assertion.test
        if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)
                and isinstance(expr.left, ast.Call) and isinstance(expr.left.func, ast.Name)
                and expr.left.func.id == entry):
            continue
        try:
            for arg in expr.left.args: ast.literal_eval(arg)
            for kw in expr.left.keywords:
                if kw.arg is None: raise ValueError()
                ast.literal_eval(kw.value)
            ast.literal_eval(expr.comparators[0])
        except (ValueError, TypeError):
            continue
        shown = ast.Assert(test=copy.deepcopy(expr), msg=None)
        examples.append((len(ast.unparse(shown)), n.name, shown))
    if not examples:
        raise ValueError('no_literal_public_assert')
    _, public_name, shown = min(examples, key=lambda item: item[:2])
    public_key = canon(shown.test)
    removed = []
    for n in test_functions:
        duplicate = [x for x in ast.walk(n) if isinstance(x, ast.Assert) and canon(x.test) == public_key]
        if not duplicate: continue
        if len(n.body) != 1 or not isinstance(n.body[0], ast.Assert):
            raise ValueError('public_assert_in_complex_test')
        removed.append(n.name)
    hidden = copy.deepcopy(tests)
    hidden.body = [n for n in hidden.body if not isinstance(n, ast.FunctionDef) or n.name not in removed]
    hidden_functions = [n for n in hidden.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test')]
    if len(hidden_functions) < 2:
        raise ValueError('fewer_than_two_hidden_tests')
    # Also reject duplicates in helper bodies or module scope.
    if any(isinstance(x, ast.Assert) and canon(x.test) == public_key for x in ast.walk(hidden)):
        raise ValueError('public_assert_in_hidden_context')
    signature = f'def {entry}({ast.unparse(function.args)}):'
    example = ast.unparse(shown)
    prompt = ('### Problem\n' + row['question'].strip() + '\n\n'
              'Write a complete Python solution using the required function interface. '
              'Include any necessary imports and helper functions. Return only Python code; '
              'do not include examples, explanations, or test calls.\n'
              '### Interface\n' + signature + '\n    ...\n'
              '### Example\n' + example + '\n### Answer\n')
    return {'task_id': 'kodcode_' + hashlib.sha256(row['question_id'].encode()).hexdigest()[:24], 'split': 'train',
            'source_question_id': row['question_id'], 'text': row['question'],
            'entry_point': entry, 'signature': signature, 'prompt': prompt,
            'public_example': example, 'public_test_name': public_name,
            'removed_public_duplicate_tests': removed,
            'hidden_test_function_count': len(hidden_functions),
            'original_test_function_count': len(test_functions),
            'original_pytest': row['test'], 'hidden_pytest': ast.unparse(hidden) + '\n',
            'reference_code': row['solution'], 'source_record_sha256': fingerprint(row),
            'format': 'kodcode_pytest_public_example_v1', 'max_exposures': 2}


# This program runs in the existing isolated, network-disabled SandboxFusion
# container. Child pytest receives local resource limits and no host filesystem.
RUNNER = r'''
import json,sys,tempfile,pathlib,subprocess,os,resource
payload=json.load(sys.stdin)
bootstrap="""
import sys,json,os
sys.path.insert(0,'/tmp/codereason-pytest')
sys.path.insert(0,os.getcwd())
import pytest
class Report:
 def __init__(self): self.collected=0; self.passed=0; self.failed=0; self.skipped=0; self.errors=[]; self.by_suite={}
 def suite(self,name):
  return self.by_suite.setdefault(name,{'collected':0,'passed':0,'failed':0,'skipped':0})
 def pytest_collection_finish(self,session):
  self.collected=len(session.items)
  for item in session.items:self.suite(item.path.name)['collected']+=1
 def pytest_runtest_logreport(self,report):
  s=self.suite(report.nodeid.split('::')[0])
  if report.when=='call' and report.passed:self.passed+=1;s['passed']+=1
  if report.skipped:self.skipped+=1;s['skipped']+=1
  if report.failed:
   self.failed+=1;s['failed']+=1;self.errors.append(str(report.longrepr)[-3000:])
r=Report()
code=pytest.main(['-q','--tb=short','--disable-warnings','--maxfail=1','-p','no:cacheprovider']+json.loads(sys.argv[1]),plugins=[r])
with open('result.json','w') as f:json.dump({'exit_code':int(code),'collected':r.collected,'passed':r.passed,'failed':r.failed,'skipped':r.skipped,'errors':r.errors,'by_suite':r.by_suite},f)
sys.exit(int(code))
"""
def limits():
 resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
 resource.setrlimit(resource.RLIMIT_CPU,(12,12))
 resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
with tempfile.TemporaryDirectory(prefix='kodcode-') as folder:
 p=pathlib.Path(folder);(p/'solution.py').write_text(payload['code'])
 suites=payload.get('suites') or {'test_candidate.py':payload['tests']}
 for name,tests in suites.items():(p/name).write_text(tests)
 env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HOME=folder,TMPDIR=folder,TEMP=folder,TMP=folder)
 with (p/'stdout').open('w') as out,(p/'stderr').open('w') as err:
  try:
   r=subprocess.run([sys.executable,'-I','-c',bootstrap,json.dumps(list(suites))],cwd=folder,env=env,stdout=out,stderr=err,timeout=15,preexec_fn=limits)
   result=json.loads((p/'result.json').read_text()) if (p/'result.json').exists() else {'exit_code':r.returncode,'collected':0,'errors':['pytest_worker_exit']}
  except subprocess.TimeoutExpired:result={'exit_code':124,'collected':0,'errors':['timeout']}
 result['stdout_tail']=(p/'stdout').read_text(errors='replace')[-1500:]
 result['stderr_tail']=(p/'stderr').read_text(errors='replace')[-1500:]
 print(json.dumps(result))
'''


def judge(code, tests, minimum=2):
    transport = FusionTransport()
    transport.configure(None)
    reply = transport.request(RUNNER, json.dumps({'code': code, 'tests': tests}), timeout=20)
    run = reply['run_result']
    if run.get('return_code') != 0 or run['status'] != 'Finished':
        raise InfrastructureError('KodCode pytest wrapper failed; no score assigned')
    try: result = json.loads(run['stdout'])
    except ValueError: raise InfrastructureError('Invalid pytest wrapper response') from None
    if 'No module named' in result.get('stderr_tail', '') and 'pytest' in result.get('stderr_tail', ''):
        raise InfrastructureError('Sandbox pytest installation missing')
    result['all_pass'] = (result['exit_code'] == 0 and result['collected'] >= minimum
                          and result.get('passed') == result['collected'] and not result.get('skipped'))
    return result


def judge_pair(code, original, hidden):
    transport = FusionTransport(); transport.configure(None)
    reply = transport.request(RUNNER, json.dumps({'code': code, 'suites': {
        'test_original.py': original, 'test_hidden.py': hidden}}), timeout=20)
    run = reply['run_result']
    if run.get('return_code') != 0 or run['status'] != 'Finished':
        raise InfrastructureError('KodCode paired pytest wrapper failed; no score assigned')
    try: result = json.loads(run['stdout'])
    except ValueError: raise InfrastructureError('Invalid paired pytest response') from None
    if 'No module named' in result.get('stderr_tail', '') and 'pytest' in result.get('stderr_tail', ''):
        raise InfrastructureError('Sandbox pytest installation missing')
    suites = []
    for name, minimum in [('test_original.py', 3), ('test_hidden.py', 2)]:
        suite = result.get('by_suite', {}).get(name, {'collected': 0, 'passed': 0, 'failed': 0, 'skipped': 0}).copy()
        suite['all_pass'] = (result['exit_code'] == 0 and suite['collected'] >= minimum
                             and suite['passed'] == suite['collected'] and not suite['skipped'])
        suites.append(suite)
    return suites[0], suites[1], result


def exposure_schedule(tasks, seed=42):
    import random
    result = []
    for epoch in range(2):
        ids = [t['task_id'] for t in tasks]
        random.Random(seed + epoch).shuffle(ids)
        result.extend({'task_id': tid, 'exposure': epoch + 1} for tid in ids)
    return result
