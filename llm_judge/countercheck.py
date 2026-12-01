"""Execute parseable LLM counterexamples in the existing restricted Docker runner.

Only ast.literal_eval is used on model-supplied inputs on the host. Generated
code/calls are never eval/exec'd on the host. Unsupported cases remain review.
"""
import ast
import json
import re
from datetime import datetime, timezone


def literal(text):
    if not isinstance(text, str) or len(text) > 5000:
        raise ValueError('Counterexample literal too large')
    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text)


def make_task(index, row, judgment):
    functions = [n for n in ast.parse(row['output']).body if isinstance(n, ast.FunctionDef)]
    for issue in judgment['issues']:
        counter = issue['counterexample']
        if not counter:
            continue
        try:
            expected = literal(counter['expected'].strip())
            text = counter['input'].strip()
            if len(text) > 5000:
                continue
            tree = ast.parse(text)
            called, positional, named = None, None, None
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Call):
                call = tree.body[0].value
                if not isinstance(call.func, ast.Name) or call.keywords:
                    continue
                called = call.func.id
                positional = [ast.literal_eval(a) for a in call.args]
            elif tree.body and all(isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) for n in tree.body):
                named = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body}
            else:
                value = literal(text)
                positional = [value]
            candidates = []
            for fn in functions:
                if called and fn.name != called:
                    continue
                params = fn.args.posonlyargs + fn.args.args
                if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or any(p.arg in ('self', 'cls') for p in params):
                    continue
                required = len(params)-len(fn.args.defaults)
                args = positional
                if named is not None:
                    args = []
                    for param in params:
                        if param.arg in named:
                            args.append(named[param.arg])
                        else:
                            break
                    if len(args) < required and len(params)==1 and len(named)==1:
                        args = [next(iter(named.values()))]
                if args is not None and required <= len(args) <= len(params):
                    candidates.append((fn.name, args))
            if len(candidates) != 1:
                continue
            entry, args = candidates[0]
            task_text=row['instruction'].lower()
            if re.search(r'positive (?:integer|number)',task_text) and any(isinstance(v,(int,float)) and v<=0 for v in args):
                continue
            if re.search(r'factorial|fibonacci|nth|n-th',task_text) and any(isinstance(v,(int,float)) and v<0 for v in args):
                continue
            if len(args)==1 and isinstance(args[0],list):
                value=args[0]
                if re.search(r'positive (?:numbers|integers)',task_text) and any(isinstance(v,(int,float)) and v<=0 for v in value):
                    continue
                if re.search(r'matrix|2.?d|two.dimensional',task_text) and any(not isinstance(v,list) for v in value):
                    continue
                if re.search(r'(?:list|array) of (?:strings|words)',task_text) and any(not isinstance(v,str) for v in value):
                    continue
                if not value and re.search(r'maximum|minimum|largest|smallest|mean|average|median',task_text) and not re.search(r'empty',task_text):
                    continue
                if len(value)<2 and re.search(r'difference.*two|two.*difference',task_text):
                    continue
            if (len(args)==1 and isinstance(args[0],str) and 'palindrome' in task_text
                    and not re.search(r'ignor|case.insensitive|alphanumeric|spaces',task_text)
                    and isinstance(expected,bool) and expected!=(args[0]==args[0][::-1])
                    and (any(c.isspace() for c in args[0]) or any(c.isupper() for c in args[0]))):
                continue
            # Reject non-JSON literals (sets, bytes, complex numbers) instead of
            # silently changing their types before crossing the process boundary.
            json.dumps([args, expected], allow_nan=False)
            return {'index': index, 'code': row['output'], 'entry': entry,
                    'kind': 'llm_counterexample', 'mode': 'boolean' if type(expected) is bool else 'matrix' if isinstance(expected,list) and expected and isinstance(expected[0],list) else 'exact',
                    'require_return': False, 'in_place': False, 'no_mutation': False, 'string_output': False,
                    'cases': [{'args': args, 'expected': expected}]}
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            continue
    return None


def run_checks(source, latest, log_path, source_hash, run_id, model):
    from .batch_review import exclusion, VERSION
    from .judge import digest
    from scripts.clean_code_alpaca_case5_logic import run_container
    tasks, records = [], []
    for i, row in enumerate(source):
        first, second = latest.get(('initial',i)), latest.get(('audit',i))
        if not first or not second or not exclusion(first,second) or ('countercheck',i) in latest:
            continue
        task = make_task(i,row,second['review'])
        if task:
            tasks.append(task)
        else:
            records.append({'source_index':i,'status':'unverifiable','completed':True,'execution_verified':False,
                            'reason':'No unambiguous literal input/function/expected-result mapping'})
    print(json.dumps({'counterexamples_to_execute':len(tasks),'unparseable_kept_for_review':len(records)}),flush=True)
    if tasks:
        for result in run_container(tasks):
            result['execution_verified'] = result['status'] in ('passed','failed')
            result['status'] = ('unverifiable' if result.get('reason')=='runtime_MemoryError'
                                else {'passed':'refuted','failed':'corroborated'}.get(result['status'],'unverifiable'))
            result['completed'] = True
            result['source_index'] = result.pop('index')
            records.append(result)
    with log_path.open('a',encoding='utf-8',newline='\n') as stream:
        for result in records:
            i=result['source_index']
            result.update(tool='codereason_batch_judge',stage='countercheck',source_number=i+1,
                          source_sha256=source_hash,record_sha256=digest(source[i]),run_id=run_id,version=VERSION,
                          model=model,timestamp_utc=datetime.now(timezone.utc).isoformat())
            latest[('countercheck',i)]=result
            stream.write(json.dumps(result,ensure_ascii=False)+'\n')
    return latest
