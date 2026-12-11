"""Pure contract checks for frozen public-example / hidden-test evaluation."""
import csv,hashlib,json,math,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
DEFAULT=ROOT/'reports/experiments/public-example-protocol-v1'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def pass_at_k(n,c,k):
    if not 0<=c<=n or not 1<=k<=n:raise ValueError('Invalid counts')
    return 1. if n-c<k else 1-math.comb(n-c,k)/math.comb(n,k)

def load_contract(folder=DEFAULT):
    folder=Path(folder);p=folder/'protocol.json'
    if digest(p)!=(folder/'protocol.sha256').read_text().strip():raise ValueError('Frozen protocol changed')
    protocol=read(p)
    for name,expected in protocol['artifacts'].items():
        if digest(folder/name)!=expected['sha256']:raise ValueError('Frozen artifact changed: '+name)
    private=[json.loads(x) for x in (folder/'hidden-tasks.jsonl').read_text(encoding='utf8').splitlines()]
    public=[json.loads(x) for x in (folder/'public-prompts.jsonl').read_text(encoding='utf8').splitlines()]
    baseline=list(csv.DictReader((folder/'sft-baseline-per-task.csv').open(encoding='utf-8-sig')))
    ids=[r['task_id'] for r in private]
    if len(ids)!=461 or len(set(ids))!=461 or ids!=[r['task_id'] for r in public] or ids!=[r['task_id'] for r in baseline]:raise ValueError('Unpaired/incomplete tasks')
    for r,pr in zip(private,public):
        if not r['tests'] or pr!={'task_id':r['task_id'],'split':r['split'],'prompt':r['prompt']}:raise ValueError('Bad public/private routing')
    return protocol,private,public,baseline

def hidden_reward(completion,task,backend,*,training=False):
    # All tasks loaded above already have only hidden assertions in tests.
    # Never pass original all-test records to a training/evaluation reward path.
    if task.get('protocol_version')!='public_example_hidden_v1' or not task['tests'] or digest_tests(task['tests'])!=task['hidden_tests_sha256']:raise ValueError('Unbound hidden task')
    if training and task['split']!='train':raise ValueError('Validation gradients forbidden')
    from codereason.sandbox.judge import evaluate
    from codereason.rewards.execution import rewards
    result=evaluate(completion,task,backend)
    return {'reward':rewards(result)['binary'],'judgement':result}

def summarize_paired(rl_rows,folder=DEFAULT):
    """No generation/judging: summarize exactly8 hidden results per frozen task."""
    import numpy as np
    protocol,tasks,_,base=load_contract(folder)
    if len(rl_rows)!=461 or len({r['task_id'] for r in rl_rows})!=461:raise ValueError('Need exactly461 RL tasks')
    rl={r['task_id']:r for r in rl_rows};points=[]
    for t,b in zip(tasks,base):
        r=rl[t['task_id']]
        if r.get('protocol_sha256')!=digest(Path(folder)/'protocol.json') or r.get('tests_sha256')!=digest_tests(t['tests']):raise ValueError('Wrong RL protocol/tests')
        outcomes=r['hidden_pass']
        if len(outcomes)!=8 or any(type(x) is not bool for x in outcomes):raise ValueError('Need8 actual bool outcomes; infra failures cannot be zero')
        c=sum(outcomes)
        points.append({'task_id':t['task_id'],'split':t['split'],'rl_pass1':c/8,'sft_pass1':float(b['hidden_pass_at_1_32']),'rl_pass8':int(c>0),'sft_pass8':float(b['hidden_pass_at_8_est32']),'rl_zero8':int(c==0),'sft_expected_zero8':float(b['hidden_zero8_probability_est32'])})
    summaries={}
    for scope in ('development461','train','validation'):
        rows=points if scope=='development461' else [r for r in points if r['split']==scope]
        delta=np.array([r['rl_pass1']-r['sft_pass1'] for r in rows]);n=len(rows);rng=np.random.default_rng(42);boot=np.empty(200000)
        for i in range(0,len(boot),1000):boot[i:i+1000]=delta[rng.integers(0,n,size=(1000,n))].mean(axis=1)
        summaries[scope]={'tasks':n,'rl_hidden_pass1':sum(r['rl_pass1'] for r in rows)/n,'sft_hidden_pass1':sum(r['sft_pass1'] for r in rows)/n,'rl_minus_sft_pp':float(delta.mean()*100),'paired_bootstrap95_pp':(np.quantile(boot,[.025,.975])*100).tolist(),'rl_pass8':sum(r['rl_pass8'] for r in rows)/n,'sft_pass8_est32':sum(r['sft_pass8'] for r in rows)/n,'rl_zero8_tasks':sum(r['rl_zero8'] for r in rows),'sft_expected_zero8_est32':sum(r['sft_expected_zero8'] for r in rows)}
    return {'protocol_sha256':digest(Path(folder)/'protocol.json'),'summary':summaries,'per_task':points}

def digest_tests(tests):
    return hashlib.sha256(json.dumps(tests,ensure_ascii=False).encode()).hexdigest()
