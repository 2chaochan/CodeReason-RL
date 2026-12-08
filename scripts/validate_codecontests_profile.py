"""Resumeable reference verification and frozen stratified Profile100 selection."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,write_json,read_json,fingerprint
from codereason.sandbox.factory import stdio_sandbox

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,default=ROOT/'data/processed/CodeContests-Profile100/candidates.jsonl')
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'data/processed/CodeContests-Profile100-SandboxFusion')
    p.add_argument('--output-dir',type=Path,default=ROOT/'reports/experiments/codecontests-profile100-sandboxfusion')
    a=p.parse_args();root=a.dataset_dir;out=a.output_dir;out.mkdir(parents=True,exist_ok=True);root.mkdir(parents=True,exist_ok=True)
    records=[json.loads(x) for x in a.candidates.read_text(encoding='utf8').splitlines()]
    selected=[];quotas={800:40,900:25,1000:20,1100:10,1200:5};counts={k:0 for k in quotas};sandbox=stdio_sandbox()
    runtime=sandbox.preflight()
    for row in records:
        if counts[row['rating']]>=quotas[row['rating']]:continue
        target=out/'reference-checks'/(row['task_id']+'.json')
        if target.exists():check=read_json(target)
        else:
            good=[]
            for code in row['references']:
                result=sandbox.judge(code,row['tests']);good.append(result)
                if result['status']=='pass':break
            bad=[sandbox.judge(code,row['tests']) for code in row['incorrect_solutions'][:1]] if good[-1]['status']=='pass' else []
            check={'task_id':row['task_id'],'record_sha256':fingerprint(row),'runtime':runtime,'references':good,'incorrect_controls':bad,
              'accepted':good[-1]['status']=='pass' and (not bad or any(x['status']!='pass' for x in bad))}
            write_json(target,check)
        assert check['record_sha256']==fingerprint(row)
        if check.get('runtime')!=runtime:raise RuntimeError('Cached judgement uses another execution backend; choose a fresh output directory')
        if check['accepted']:selected.append(row);counts[row['rating']]+=1
        write_json(out/'preparation-progress.json',{'state':'validating_references','accepted':len(selected),'rating_counts':counts,'last_task':row['task_id']})
        print(row['task_id'],check['accepted'],len(selected),flush=True)
        if len(selected)==100:break
    if counts!=quotas:raise RuntimeError('Insufficient verified tasks: '+str(counts))
    (root/'profile100.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf8')
    write_json(root/'manifest.json',{'ready':True,'runtime':runtime,'counts':counts,'records_sha256':fingerprint(selected),'comparator':'whitespace tokens; exact; no float or special checkers',
      'selection':'fixed hash order within predeclared rating quotas; no model outputs or heldout scores used','tests':'all deduplicated public/private/generated tests; expected outputs withheld from model and candidate runtime'})
    write_json(out/'preparation-progress.json',{'state':'references_verified','accepted':100,'rating_counts':counts})
if __name__=='__main__':main()
