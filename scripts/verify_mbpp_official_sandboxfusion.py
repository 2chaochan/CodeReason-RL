"""Read-only official MBPP reference audit: raw asserts and production judge."""
import argparse,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grpo.common import ROOT,read_json,write_json,fingerprint,digest
from codereason.sandbox.factory import function_sandbox
from codereason.sandbox.judge import evaluate,validate_task,UnsupportedTest
from prepare_mbpp_grpo import inspect_task

def audit(row,split):
    backend=function_sandbox(backend='sandboxfusion');primary=[];challenge=[]
    for partition,tests,target in [('primary',row['test_list'],primary),('challenge',row['challenge_test_list'],challenge)]:
        for index,test in enumerate(tests):
            marker='MBPP_REFERENCE_DONE_'+fingerprint({'row':row,'test':test})[:20]
            # Test text and official code execute ONLY in SandboxFusion, never on host.
            prefix='import resource\nresource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))\nassert __debug__\n'
            code=prefix+row['code']+'\n'+row['test_setup_code']+'\n'+test+'\nprint('+repr(marker)+')\n'
            reply=backend.request(code,timeout=3);run=reply['run_result']
            passed=reply['status']=='Success' and run['return_code']==0 and marker in run['stdout'].splitlines()
            target.append({'index':index,'passed':passed,'status':run['status'],'return_code':run.get('return_code'),
              'stderr':run.get('stderr','')[-2000:] if not passed else ''})
    interface,reasons=inspect_task(row)
    adapted={'status':'unsupported_test','reasons':reasons}
    if interface and not reasons:
        task={'task_id':f'mbpp_{split}_{row["task_id"]}','entry_point':interface['entry_point'],'tests':row['test_list'],'test_setup_code':row['test_setup_code']}
        try:validate_task(task)
        except UnsupportedTest as e:adapted={'status':'unsupported_test','reasons':[str(e)]}
        else:adapted=evaluate(row['code'],task,backend)
    raw_pass=bool(primary) and all(x['passed'] for x in primary)
    return {'task_id':row['task_id'],'split':split,'official_record_sha256':fingerprint(row),'primary_passed':raw_pass,
      'primary_tests':primary,'challenge_tests':challenge,'production_judge':adapted,
      'raw_pass_but_production_fail':raw_pass and adapted['status'] not in ('pass','unsupported_test')}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    paths=sorted((ROOT/'data/raw/mbpp/full').glob('*.parquet'));rows=[]
    for path in paths:
        split=path.name.split('-')[0];rows.extend((r,split) for r in pq.read_table(path).to_pylist())
    if len(rows)!=974:raise ValueError('Expected complete official full split, 974 tasks')
    backend=function_sandbox(backend='sandboxfusion');runtime=backend.preflight()
    identity={'runtime':runtime,'sources':{p.relative_to(ROOT).as_posix():digest(p) for p in paths},'validator':digest(Path(__file__)),
      'scope':'Official references only, full train/validation/test/prompt; no model generation, training or dataset edits; primary/challenge separate'}
    if (out/'run.json').exists():
        if read_json(out/'run.json')!=identity:raise ValueError('Changed source/runtime; use a new output')
    elif out.exists() and any(out.iterdir()):raise ValueError('Unbound output directory')
    else:write_json(out/'run.json',identity)
    results=[];pending=[]
    for row,split in rows:
        path=out/'tasks'/f'{split}-{row["task_id"]}.json'
        if path.exists():results.append(read_json(path))
        else:pending.append((row,split))
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fs={pool.submit(audit,row,split):(row,split) for row,split in pending}
        for f in as_completed(fs):
            result=f.result();write_json(out/'tasks'/f'{result["split"]}-{result["task_id"]}.json',result);results.append(result)
            if len(results)%25==0 or len(results)==len(rows):
                progress={'completed':len(results),'total':len(rows),'raw_primary_passed':sum(r['primary_passed'] for r in results),
                  'production_statuses':dict(Counter(r['production_judge']['status'] for r in results)),'seconds':round(time.monotonic()-started,1)}
                write_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    summary={'complete':True,'total_tasks':len(results),'primary_passed':sum(r['primary_passed'] for r in results),
      'primary_test_cases':sum(len(r['primary_tests']) for r in results),'primary_tests_passed':sum(t['passed'] for r in results for t in r['primary_tests']),
      'challenge_test_cases':sum(len(r['challenge_tests']) for r in results),'challenge_tests_passed':sum(t['passed'] for r in results for t in r['challenge_tests']),
      'production_statuses':dict(Counter(r['production_judge']['status'] for r in results)),
      'raw_pass_but_production_fail':[{'split':r['split'],'task_id':r['task_id'],'status':r['production_judge']['status']} for r in results if r['raw_pass_but_production_fail']],
      'raw_failures':[{'split':r['split'],'task_id':r['task_id']} for r in results if not r['primary_passed']],
      'by_split':{},'current_invocation_seconds':round(time.monotonic()-started,2)}
    for split in ('train','validation','test','prompt'):
        rs=[r for r in results if r['split']==split]
        summary['by_split'][split]={'tasks':len(rs),'raw_primary_passed':sum(r['primary_passed'] for r in rs),'production_statuses':dict(Counter(r['production_judge']['status'] for r in rs))}
    write_json(out/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
