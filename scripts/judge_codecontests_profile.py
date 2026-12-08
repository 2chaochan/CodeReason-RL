"""Score saved CodeContests generations using the default SandboxFusion backend."""
import argparse,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import write_json,read_json,fingerprint,digest
from codereason.sandbox.factory import stdio_sandbox

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tasks',required=True,type=Path)
    p.add_argument('--generations',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    rows=[json.loads(x) for x in a.tasks.read_text(encoding='utf8').splitlines()]
    sandbox=stdio_sandbox();runtime=sandbox.preflight()
    files={r['task_id']:digest(a.generations/(r['task_id']+'.json')) for r in rows}
    identity={'runtime':runtime,'tasks_sha256':fingerprint(rows),'generations_sha256':files,'comparison':'exact whitespace tokens'}
    run=a.output/'run.json'
    if run.exists():
        if read_json(run)!=identity:raise ValueError('Output belongs to another dataset/runtime/generation; use a fresh directory')
    elif a.output.exists() and any(a.output.iterdir()):raise ValueError('Nonempty output without identity')
    else:write_json(run,identity)
    records=[]
    for row in rows:
        target=a.output/'judgements'/(row['task_id']+'.json')
        if target.exists():records.append(read_json(target));continue
        g=read_json(a.generations/(row['task_id']+'.json'))
        if g['task_id']!=row['task_id']:raise ValueError('Task alignment')
        if 'error' in g:
            result={'task_id':row['task_id'],'excluded':g['error']};write_json(target,result);records.append(result);continue
        cs=g['candidates']
        if len(cs)!=9 or [c['kind'] for c in cs]!=['greedy']+['sample']*8:raise ValueError('Expected one greedy and eight samples')
        with ThreadPoolExecutor(max_workers=4) as pool:
            scores=list(pool.map(lambda c:stdio_sandbox().judge(c['completion'],row['tests'],stop_on_failure=True),cs))
        result={'task_id':row['task_id'],'rating':row['rating'],'results':scores,'greedy_passed':scores[0]['status']=='pass',
                'sample_passed':sum(s['status']=='pass' for s in scores[1:]),'sample_tokens':sum(c['tokens'] for c in cs[1:]),
                'truncated_samples':sum(c['truncated'] for c in cs[1:])}
        write_json(target,result);records.append(result);print(row['task_id'],result['sample_passed'],flush=True)
    valid=[r for r in records if 'results' in r]
    write_json(a.output/'metrics.json',{'complete':True,'requested_tasks':len(rows),'profiled_tasks':len(valid),'excluded':len(rows)-len(valid),
      'greedy_passed':sum(r['greedy_passed'] for r in valid),'any_success_in_8':sum(r['sample_passed']>0 for r in valid),
      'zero_of_8':sum(r['sample_passed']==0 for r in valid),'mixed_success_groups':sum(0<r['sample_passed']<8 for r in valid),
      'sample_passed':sum(r['sample_passed'] for r in valid),'sample_candidates':8*len(valid),
      'truncated_samples':sum(r['truncated_samples'] for r in valid),'runtime':runtime})
if __name__=='__main__':main()
