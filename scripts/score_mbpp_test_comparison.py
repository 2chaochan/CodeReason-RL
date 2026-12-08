"""Score fixed blinded generations; reference controls gate all benchmark scoring."""
import argparse,json,sys,time,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from codereason.sandbox.factory import function_sandbox
from codereason.sandbox.client import Limits
from codereason.sandbox.judge import evaluate

def aggregate(rows):
    from collections import Counter
    return {'tasks':len(rows),'passed':sum(r['result']['status']=='pass' for r in rows),
      'greedy_pass_at_1':sum(r['result']['status']=='pass' for r in rows)/len(rows),
      'statuses':dict(Counter(r['result']['status'] for r in rows)),
      'truncated':sum(r['generation']['truncated'] for r in rows)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--remote-root',required=True);a=p.parse_args();out=a.output
    root=ROOT/'data/processed/MBPP-Test-Comparison';protocol=read_json(root/'protocol.json')
    tasks=[json.loads(x) for x in (root/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
    if fingerprint(tasks)!=protocol['tasks_sha256']:raise ValueError('Frozen test tasks changed')
    limits=protocol['judging'];backend=function_sandbox(Limits(test_seconds=limits['test_seconds'],container_seconds=limits['container_seconds']),backend='sandboxfusion')
    identity={'protocol_sha256':digest(root/'protocol.json'),'runtime':backend.preflight(),'validator_sha256':digest(Path(__file__))}
    if (out/'run.json').exists():
        if read_json(out/'run.json')!=identity:raise ValueError('Changed scoring identity')
    else:write_json(out/'run.json',identity)
    def control(t):
        path=out/'references'/(t['task_id']+'.json')
        if path.exists():r=read_json(path)
        else:r=evaluate(t['reference_code'],t,backend);write_json(path,r)
        return r
    with ThreadPoolExecutor(max_workers=4) as pool:refs=list(pool.map(control,tasks))
    if any(r['status']!='pass' for r in refs):
        write_json(out/'reference-failures.json',[r for r in refs if r['status']!='pass'])
        raise RuntimeError('Reference gate failed; do not score models or silently remove failed tasks')
    write_json(out/'reference-gate.json',{'passed':True,'tasks':len(refs)})
    # Only this desktop process can access private tasks and expected outputs.
    sys.path.insert(0,str(ROOT/'outputs/corex-control'))
    from jupyter_files import get_json
    from urllib.error import HTTPError
    allresults={}
    for label in ('sft','grpo'):
        while True:
            try:generation_run=get_json(a.remote_root+'/'+label+'/run.json');break
            except HTTPError as e:
                if e.code!=404:raise
                if get_json(a.remote_root+'/job.json')['state'] in ('failed','stopped_by_user'):raise RuntimeError('GPU generation stopped or failed')
                time.sleep(5)
        if generation_run['protocol_sha256']!=identity['protocol_sha256'] or generation_run['label']!=label or generation_run['model']!=protocol['models'][label]:
            raise ValueError('Generation used a different frozen protocol/model')
        write_json(out/label/'generation-run.json',generation_run)
        def one(t):
            target=out/label/'judgements'/(t['task_id']+'.json')
            if target.exists():return read_json(target)
            gp=out/label/'generations'/(t['task_id']+'.json')
            if gp.exists():g=read_json(gp)
            else:
                deadline=time.monotonic()+24*3600
                while True:
                    try:g=get_json(a.remote_root+'/'+label+'/'+t['task_id']+'.json');break
                    except HTTPError as e:
                        if e.code!=404:raise
                        if get_json(a.remote_root+'/job.json')['state'] in ('failed','stopped_by_user'):raise RuntimeError('GPU generation stopped or failed')
                        if time.monotonic()>deadline:raise TimeoutError('Generation did not arrive')
                        time.sleep(5)
                write_json(gp,g)
            if g['task_id']!=t['task_id'] or g['prompt_sha256']!=fingerprint(t['prompt']):raise ValueError('Unaligned generated answer')
            r=evaluate(g['completion'],t,backend)
            result={'task_id':t['task_id'],'strict_clean':t['strict_clean'],'generation':g,'result':r};write_json(target,result);return result
        results=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(one,t) for t in tasks]
            for f in as_completed(futures):
                results.append(f.result())
                if len(results)%25==0 or len(results)==len(tasks):
                    write_json(out/'progress.json',{'stage':label,'judged':len(results),'total':len(tasks)})
                    print(label,len(results),flush=True)
        allresults[label]={r['task_id']:r for r in results}
    summary={'complete':True,'models_preselected':protocol['models'],'protocol_sha256':identity['protocol_sha256'],'reference_gate_passed':True,
      'metrics':{label:{'official500_secondary':aggregate(list(rs.values())),'strict_clean_primary':aggregate([r for r in rs.values() if r['strict_clean']])} for label,rs in allresults.items()}}
    pairs=[]
    for t in tasks:
        before=allresults['sft'][t['task_id']];after=allresults['grpo'][t['task_id']]
        pairs.append({'task_id':t['task_id'],'strict_clean':t['strict_clean'],'sft_passed':before['result']['status']=='pass','grpo_passed':after['result']['status']=='pass'})
    for label,rs in [('all',pairs),('strict_clean',[r for r in pairs if r['strict_clean']])]:
        summary[label+'_paired']={'improved':sum(not r['sft_passed'] and r['grpo_passed'] for r in rs),'regressed':sum(r['sft_passed'] and not r['grpo_passed'] for r in rs),'both_pass':sum(r['sft_passed'] and r['grpo_passed'] for r in rs),'both_fail':sum(not r['sft_passed'] and not r['grpo_passed'] for r in rs)}
    with (out/'paired-results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n');w.writeheader();w.writerows(pairs)
    write_json(out/'summary.json',summary)
    lines=['# Frozen SFT versus fit64-final MBPP test comparison','','Primary endpoint: predeclared strict-clean subset; all500 is secondary and contains known/possible overlap. Same greedy decoding, same SandboxFusion limits, no optimizer updates or test-score checkpoint selection.','','| Model | Strict-clean pass | Official500 secondary |','|---|---|---|']
    for label,m in summary['metrics'].items():
        x=m['strict_clean_primary'];y=m['official500_secondary'];lines.append(f"|{label}|{x['passed']}/{x['tasks']} ({100*x['greedy_pass_at_1']:.2f}%)|{y['passed']}/{y['tasks']} ({100*y['greedy_pass_at_1']:.2f}%)|")
    lines+=['','See paired-results.csv and summary.json for improvements/regressions. The strict exclusions use all known SFT training and checkpoint-selection data and all MBPP train/development tasks, including conservative near matches. Unknown foundation-model pretraining contamination is not certified absent. Both models were fixed before these scores were observed. Further tuning must not reuse observed test scores as unseen final validation.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
