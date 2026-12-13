"""Versioned paired example experiment. This module never executes model code."""
import ast
import json
from pathlib import Path

from grpo.common import ROOT, digest, fingerprint, read_json, write_json
from grpo.public_example_protocol import DEFAULT

FOLDER = ROOT/'data/processed/KodCode-Example-AB-v2'
MANIFEST_SHA = 'e12a98f99634a42f5c911aa55ee7ac2129d1d0ffffef4961c056f588659210f6'


def read_rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]


def verified_manifest(folder=FOLDER):
    path = Path(folder)/'manifest.json'
    if digest(path) != MANIFEST_SHA:
        raise ValueError('Unexpected KodCode example experiment manifest')
    m = read_json(path)
    if m['schema'] != 'kodcode-example-ab-v2' or digest(DEFAULT/'protocol.json') != m['protocol_sha256']:
        raise ValueError('Wrong experiment or MBPP protocol')
    for name, expected in m['artifacts'].items():
        if digest(path.parent/name) != expected:
            raise ValueError('Damaged example experiment artifact: '+name)
    return m


def load_experiment(arm, folder=FOLDER):
    if arm not in ('a','b'):
        raise ValueError('Expected example arm a or b')
    m = verified_manifest(folder)
    raw = read_rows(folder/'tasks.private.jsonl')
    prompts = {key:read_rows(folder/(key+'.public.jsonl')) for key in ('a','b')}
    refs = read_rows(folder/'reference-results.jsonl')
    schedule = read_rows(folder/'schedule.jsonl')
    if len(raw)!=1000 or len({r['task_id'] for r in raw})!=1000:
        raise ValueError('Duplicate/missing experiment task')
    parts = {'train':[], 'monitor':[]}
    for task,ref,a,b in zip(raw,refs,prompts['a'],prompts['b'],strict=True):
        tid = task['task_id']
        split = task['split']
        if (ref['task_id']!=tid or not ref['accepted'] or ref['tests_sha256']!=fingerprint(task['hidden_pytest'])
                or task['hidden_test_function_count']<2 or ref['hidden']['collected']<2
                or not ref['hidden']['all_pass'] or not ref['original']['all_pass']):
            raise ValueError('Unverified tests: '+tid)
        if task['a']==task['b']:
            raise ValueError('Missing example contrast')
        for key,public in [('a',a),('b',b)]:
            example = task[key if split=='train' else 'b']
            if public != dict(task_id=tid,split=split,prompt=task['head']+example+'\n### Answer\n'):
                raise ValueError('Invalid public/private routing')
        shown = {ast.dump(ast.parse(task[k]).body[0].test.left) for k in ('a','b')}
        if len(shown)!=2 or any(isinstance(n,ast.Call) and ast.dump(n) in shown
                              for n in ast.walk(ast.parse(task['hidden_pytest']))):
            raise ValueError('Public call in common hidden tests: '+tid)
        parts[split].append(dict(task_id=tid,split=split,prompt=(a if arm=='a' else b)['prompt'],
            hidden_pytest=task['hidden_pytest'],hidden_test_function_count=task['hidden_test_function_count'],
            format='kodcode_example_ab_v2'))
    if len(parts['train'])!=800 or len(parts['monitor'])!=200 or schedule!=[
            {'task_id':r['task_id'],'exposure':1} for r in parts['train']]:
        raise ValueError('Wrong train/monitor partition or visit order')
    return parts['train'],schedule,dict(arm=arm,manifest_sha256=MANIFEST_SHA,artifacts=m['artifacts']),parts['monitor']


def evaluate_monitor(policy, backend, tasks, output, policy_hash):
    """A single shared B-prompt holdout. Only candidate correctness is cached."""
    from grpo.recovery import preserved_rng
    if not tasks or any(t['split']!='monitor' for t in tasks):
        raise ValueError('Only independent monitor tasks are allowed')
    out = Path(output)
    key = fingerprint(dict(model=policy_hash,manifest=MANIFEST_SHA,judge=backend.identity,
                           ids=[t['task_id'] for t in tasks],decoder=policy.eval_cfg))
    points=[]
    with preserved_rng():
        for t in tasks:
            tid=t['task_id']
            gp=out/'samples'/(tid+'.json')
            jp=out/'judgements'/(tid+'.json')
            if not gp.exists():
                seed=int(fingerprint({'seed':42,'task_id':tid,'block':0})[:8],16)%(2**31)
                cs=policy.sample({'task_id':tid,'prompt':t['prompt']},seed=seed,evaluation=True)
                write_json(gp,dict(binding=key,task_id=tid,candidates=cs,sha256=fingerprint(cs)))
            g=read_json(gp)
            if (g['binding']!=key or g['task_id']!=tid or len(g['candidates'])!=8
                    or g['sha256']!=fingerprint(g['candidates'])):
                raise ValueError('Monitor samples differ')
            if not jp.exists():
                rr=backend.batch([(c['completion'],t) for c in g['candidates']])
                write_json(jp,dict(generation=fingerprint(g),results=rr,sha256=fingerprint(rr)))
            j=read_json(jp)
            rr=j['results']
            if (j['generation']!=fingerprint(g) or j['sha256']!=fingerprint(rr) or len(rr)!=8 or
                any(r['task_id']!=tid or r['tests_sha256']!=fingerprint(t['hidden_pytest'])
                    or type(r['reward']) is not int or r['reward'] not in (0,1) for r in rr)):
                raise ValueError('Monitor judgements differ')
            points.append(dict(task_id=tid,passed=sum(r['reward'] for r in rr)))
    result=dict(binding=key,tasks=len(points),pass1=sum(x['passed'] for x in points)/(8*len(points)),
                pass8=sum(x['passed']>0 for x in points)/len(points),zero8=sum(x['passed']==0 for x in points))
    write_json(out/'per-task.json',points)
    write_json(out/'metrics.json',result)
    return result
