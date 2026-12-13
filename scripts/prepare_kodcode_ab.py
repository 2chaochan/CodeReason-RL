"""Prepare matched KodCode example arms from the frozen, decontaminated pool."""
import ast
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grpo.common import read_json, write_json, digest, fingerprint
from grpo.kodcode_pool import RUNNER, judge_pair
from grpo.kodcode_judge import KodCodeJudge, candidate_code
from codereason.sandbox.client import InfrastructureError

BASE = ROOT / 'data/processed/KodCode-RL-Pool-v1'
OUT = ROOT / 'data/processed/KodCode-Example-AB-v2'
CACHE = ROOT / 'outputs/kodcode-example-ab-v2/reference'
SOURCE = '6d0554367b461a071fb2eca90a688af1c055a402f6f322d5f0285554ea5abd2f'


def plain_signature(signature):
    fn = ast.parse(signature + '\n    pass').body[0]
    for node in ast.walk(fn.args):
        if isinstance(node, ast.arg):
            node.annotation = None
    return f'def {fn.name}({ast.unparse(fn.args)}):'


def literal_case(node, entry):
    if not isinstance(node, ast.FunctionDef) or not node.name.startswith('test'):
        return None
    if (node.decorator_list or ast.unparse(node.args) or len(node.body) != 1
            or not isinstance(node.body[0], ast.Assert)):
        return None
    expr = node.body[0].test
    if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)
            and isinstance(expr.left, ast.Call) and isinstance(expr.left.func, ast.Name)
            and expr.left.func.id == entry and all(k.arg for k in expr.left.keywords)):
        return None
    try:
        args = [ast.literal_eval(a) for a in expr.left.args] + [ast.literal_eval(k.value) for k in expr.left.keywords]
        answer = ast.literal_eval(expr.comparators[0])
    except (ValueError, TypeError):
        return None
    def empty(x):
        return x is None or (isinstance(x, str) and not x.strip()) or (
            isinstance(x, (list, tuple, set, dict, bytes)) and not x)
    shown = 'assert ' + ast.unparse(expr)
    # Prefer a short example showing an actual transformation of a nontrivial input.
    substantial = any((isinstance(x, (str, list, tuple, set, dict)) and len(x) >= 2)
                      or (type(x) in (int, float) and abs(x) > 1) for x in args)
    score = (not empty(answer), all(type(x) != type(answer) or x != answer for x in args),
             substantial, -abs(len(shown) - 52))
    return dict(name=node.name, shown=shown, key=ast.dump(expr.left), score=score,
                usable=bool(args) and not any(map(empty,args)) and len(shown)<=180)


def convert(t):
    tree = ast.parse(t['original_pytest'])
    cases = [c for n in tree.body if (c := literal_case(n,t['entry_point']))]
    a = next((c for c in cases if c['name']==t['public_test_name']),None)
    if not a or a['shown'] != t['public_example']:
        return None
    options = [c for c in cases if c['usable'] and c['key']!=a['key'] and c['score']>a['score']]
    if not a['usable']:
        options = [c for c in cases if c['usable'] and c['key']!=a['key']]
    for b in sorted(options,key=lambda c:c['score'],reverse=True):
        keys = {a['key'], b['key']}
        removed = {c['name'] for c in cases if c['key'] in keys}
        body = [n for n in tree.body if not (isinstance(n,ast.FunctionDef) and n.name in removed)]
        tests = [n for n in body if isinstance(n,ast.FunctionDef) and n.name.startswith('test')]
        hidden = ast.Module(body=body,type_ignores=[])
        if len(tests)<2 or any(isinstance(n,ast.Call) and ast.dump(n) in keys for n in ast.walk(hidden)):
            continue
        signature = plain_signature(t['signature'])
        head = t['prompt'].rsplit('### Interface\n',1)[0]+'### Interface\n'+signature+'\n    ...\n### Example\n'
        return dict(task_id=t['task_id'], entry_point=t['entry_point'], signature=signature,
                    normalized=signature!=t['signature'], a_empty=not a['usable'],
                    a=a['shown'], b=b['shown'], head=head, removed=sorted(removed),
                    hidden_pytest=ast.unparse(hidden)+'\n', hidden_test_function_count=len(tests))
    return None


def verify(item):
    t, pair = item
    key = fingerprint([t['source_record_sha256'],t['reference_code'],t['original_pytest'],pair['hidden_pytest'],RUNNER])
    path = CACHE/(key+'.json')
    if path.exists():
        record = read_json(path)
        if record['binding'] != key:
            raise ValueError('Unexpected reference cache')
        return record
    candidate_code(t['reference_code'])
    for attempt in range(3):
        try:
            original, hidden, execution = judge_pair(t['reference_code'],t['original_pytest'],pair['hidden_pytest'])
            if execution['exit_code'] not in (0,1):
                raise InfrastructureError('Abnormal reference process exit')
            record = dict(task_id=t['task_id'],binding=key,original=original,hidden=hidden,
                          accepted=original['all_pass'] and hidden['all_pass'],
                          tests_sha256=fingerprint(pair['hidden_pytest']))
            write_json(path,record)
            return record
        except InfrastructureError:
            if attempt==2:
                raise
            time.sleep(2)


def build():
    if digest(BASE/'manifest.json')!=SOURCE:
        raise ValueError('Source manifest changed')
    for name,info in read_json(BASE/'manifest.json')['artifacts'].items():
        if digest(BASE/name)!=info['sha256']:
            raise ValueError(name)
    if (OUT/'manifest.json').exists():
        raise FileExistsError('Already frozen. Use the preflight to verify.')
    runtime = KodCodeJudge().identity
    tasks = {r['task_id']:r for r in map(json.loads,(BASE/'tasks.private.jsonl').read_text(encoding='utf8').splitlines())}
    order = [r['task_id'] for r in map(json.loads,(BASE/'schedule.jsonl').read_text().splitlines()) if r['exposure']==1]
    eligible = [(tasks[k],pair) for k in order if (pair:=convert(tasks[k]))]
    # Never use a pilot training task for monitoring. Reserve from the end of the schedule.
    previous = set(order[:800])
    monitor = [x for x in reversed(eligible) if x[0]['task_id'] not in previous][:220]
    reserved = {x[0]['task_id'] for x in monitor}
    training = [x for x in eligible if x[0]['task_id'] not in reserved]
    print('ELIGIBLE',len(eligible),'TRAIN',len(training),'MONITOR',len(monitor),flush=True)
    selected=[]; records=[]; summary={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split,items,limit in [('train',training,800),('monitor',monitor,200)]:
            chosen=[]; offset=0
            while len(chosen)<limit:
                batch = items[offset:offset+min(32,limit-len(chosen))]
                if not batch:
                    raise ValueError('Not enough verified tasks')
                for (_,pair),rec in zip(batch,pool.map(verify,batch)):
                    if rec['accepted']:
                        chosen.append(dict(pair,split=split))
                        records.append(rec)
                offset+=len(batch)
                print(split,len(chosen),flush=True)
            summary[split] = dict(tasks=len(chosen),checked=offset,
                normalized_signatures=sum(x['normalized'] for x in chosen),
                shortest_not_usable=sum(x['a_empty'] for x in chosen),
                hidden_functions=sum(x['hidden_test_function_count'] for x in chosen))
            selected.extend(chosen)
    OUT.mkdir(parents=True,exist_ok=True)
    def save(name,rows):
        (OUT/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8',newline='\n')
    save('tasks.private.jsonl',selected)
    save('reference-results.jsonl',records)
    for arm in ('a','b'):
        save(arm+'.public.jsonl',[dict(task_id=x['task_id'],split=x['split'],
            prompt=x['head']+x[arm if x['split']=='train' else 'b']+'\n### Answer\n') for x in selected])
    save('schedule.jsonl',[dict(task_id=x['task_id'],exposure=1) for x in selected if x['split']=='train'])
    artifacts={n:digest(OUT/n) for n in ('tasks.private.jsonl','reference-results.jsonl','a.public.jsonl','b.public.jsonl','schedule.jsonl')}
    manifest=dict(schema='kodcode-example-ab-v2',source_sha256=SOURCE,license='CC-BY-NC-4.0',
        summary=summary,eligible=len(eligible),artifacts=artifacts,judge=runtime,
        design='A shortest vs B nonempty; identical plain signatures, hidden pytest, order, monitor B and MBPP protocol',
        hidden_cases=sum(r['hidden']['collected'] for r in records),
        protocol_sha256=digest(ROOT/'reports/experiments/public-example-protocol-v1/protocol.json'))
    write_json(OUT/'manifest.json',manifest)
    print('FROZEN',digest(OUT/'manifest.json'),summary,flush=True)


if __name__=='__main__':
    build()
