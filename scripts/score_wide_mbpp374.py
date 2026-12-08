"""Pair old/new SFT candidates on all official MBPP train tasks; no training."""
import argparse,csv,json,sys,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from grpo.backend import LocalJudge
from grpo.profile_train import difficulty
from codereason.rewards.execution import rewards,group_metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);p.add_argument('--remote-root',required=True);a=p.parse_args();out=a.output
    protocol=read_json(out/'protocol.json');catalog=ROOT/'data/processed/MBPP374/catalog.jsonl'
    if digest(catalog)!=protocol['catalog_sha256']:raise ValueError('Catalog changed')
    items=[json.loads(x) for x in catalog.read_text(encoding='utf8').splitlines()]
    backend=LocalJudge(execution_backend='sandboxfusion')
    if backend.identity!=protocol['judge_identity']:raise ValueError('Judge changed')
    identity={'protocol_sha256':digest(out/'protocol.json'),'judge':backend.identity,'scorer':digest(__file__)}
    if (out/'run.json').exists() and read_json(out/'run.json')!=identity:raise ValueError('Scoring identity changed')
    write_json(out/'run.json',identity)
    sys.path.insert(0,str(ROOT/'outputs/corex-control'))
    from jupyter_files import get_json
    from urllib.error import HTTPError
    def wait(path):
        for _ in range(24*3600//5):
            try:return get_json(a.remote_root+'/'+path)
            except HTTPError as e:
                if e.code!=404:raise
                if get_json(a.remote_root+'/job.json')['state']=='failed':raise RuntimeError('Generation failed')
                time.sleep(5)
        raise TimeoutError('Generation timed out')
    refs=[]
    for i,item in enumerate(items):
        row=item['record'];target=out/'references'/(row['task_id']+'.json')
        if target.exists():r=read_json(target)
        else:r=backend.batch([(row['reference_code'],row)])[0];write_json(target,r)
        if r['status']!='pass':raise RuntimeError('Reference failed: '+row['task_id'])
        refs.append(r)
        if (i+1)%50==0:print('REFERENCE',i+1,flush=True)
    write_json(out/'reference-gate.json',{'passed':True,'tasks':len(refs)})
    gr=wait('generations/run.json')
    if gr['protocol_sha256']!=identity['protocol_sha256'] or gr['model']!=protocol['model']:raise ValueError('Different generator')
    write_json(out/'generation-run.json',gr)
    oldpaths={r['task_id']:r for r in protocol['old_generations']};results=[]
    for item in items:
        row=item['record'];tid=row['task_id'];pair={'task_id':tid,'known_eval_overlap':bool(item['known_overlap_reasons']),'quarantined':item['quarantined']}
        for label in ('old','new'):
            if label=='old':
                gp=ROOT/oldpaths[tid]['path']
                if digest(gp)!=oldpaths[tid]['sha256']:raise ValueError('Old answers changed')
                g=read_json(gp)
            else:
                gp=out/'new/generations'/(tid+'.json')
                if gp.exists():g=read_json(gp)
                else:g=wait('generations/'+tid+'.json');write_json(gp,g)
                if g['prompt_sha256']!=fingerprint(row['prompt']):raise ValueError('Wrong new prompt')
            cs=g['candidates']
            if len(cs)!=8 or fingerprint(cs)!=g['candidates_sha256']:raise ValueError('Bad candidates')
            target=out/label/'judgements'/(tid+'.json');binding={'record':fingerprint(row),'candidates':g['candidates_sha256'],'runtime':backend.identity}
            if target.exists():
                j=read_json(target)
                if j['binding']!=binding:raise ValueError('Stale judgement')
                rs=j['results']
            else:
                rs=backend.batch([(c['completion'],row) for c in cs]);write_json(target,{'binding':binding,'results':rs})
            rr=[rewards(r) for r in rs];k=sum(x['all_pass'] for x in rr);dense=[x['dense'] for x in rr]
            pair[label]={'fully_passed':k,'difficulty':difficulty(k),'dense_rewards':dense,'mean_dense_reward':sum(dense)/8,'dense_has_relative_signal':not group_metrics(dense)['zero_variance'],'truncated':sum(c['truncated'] for c in cs)}
        results.append(pair);write_json(out/'progress.json',{'stage':'scoring','judged_tasks':len(results),'total':374,'new_passed_so_far':sum(x['new']['fully_passed'] for x in results)})
        if len(results)%10==0:print('PAIRED',len(results),flush=True)
    def aggregate(rows,label):
        rs=[r[label] for r in rows];return {'tasks':len(rs),'candidates':8*len(rs),'fully_passed_candidates':sum(r['fully_passed'] for r in rs),'candidate_accuracy':sum(r['fully_passed'] for r in rs)/(8*len(rs)),
          'at_least_one_pass_tasks':sum(r['fully_passed']>0 for r in rs),'difficulty_counts':dict(Counter(r['difficulty'] for r in rs)),'binary_mixed_tasks':sum(0<r['fully_passed']<8 for r in rs),
          'dense_mixed_tasks':sum(r['dense_has_relative_signal'] for r in rs),'mean_dense_reward':sum(r['mean_dense_reward'] for r in rs)/len(rs),'truncated_candidates':sum(r['truncated'] for r in rs)}
    summary={'complete':True,'scope':protocol['scope'],'models':protocol['model'],'metrics':{l:aggregate(results,l) for l in ('old','new')},
      'paired':{'improved_tasks':sum(r['new']['fully_passed']>r['old']['fully_passed'] for r in results),'regressed_tasks':sum(r['new']['fully_passed']<r['old']['fully_passed'] for r in results),'unchanged_tasks':sum(r['new']['fully_passed']==r['old']['fully_passed'] for r in results)},
      'difficulty_transitions':dict(Counter(r['old']['difficulty']+' -> '+r['new']['difficulty'] for r in results)),
      'limits':['Single sampling seed; 0/8 does not prove inability.','Training-pool diagnostic, not unseen generalization. Broad SFT may contain MBPP-train overlaps.','Hardware/precision recipe differs from the original SFT training.','Old archived candidates rescored on the identical current SandboxFusion backend; old models were not resampled.']}
    write_json(out/'tasks.json',results);write_json(out/'summary.json',summary)
    with (out/'paired-results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['task_id','old_passed_of_8','new_passed_of_8','old_difficulty','new_difficulty','old_dense_mean','new_dense_mean','known_eval_overlap','quarantined'])
        for r in results:w.writerow([r['task_id'],r['old']['fully_passed'],r['new']['fully_passed'],r['old']['difficulty'],r['new']['difficulty'],r['old']['mean_dense_reward'],r['new']['mean_dense_reward'],r['known_eval_overlap'],r['quarantined']])
    candidate_label=protocol.get('candidate_label','新 SFT')
    lines=[f'# 旧 SFT 与 {candidate_label}：MBPP 训练集 374 × 8 对照','','同一提示词、逐题种子、temperature=.8/top_p=.95/top_k=0/max_new_tokens=512；旧候选复判与新候选使用同一 SandboxFusion。','',f'| 难度 | 旧 SFT | {candidate_label} |','|---|---:|---:|']
    for d in ('Extreme Hard','Hard','Medium','Easy','Mastered'):lines.append(f"|{d}|{summary['metrics']['old']['difficulty_counts'].get(d,0)}|{summary['metrics']['new']['difficulty_counts'].get(d,0)}|")
    lines+=['','详细见 summary.json、paired-results.csv、逐条候选和 judgements。此为训练题池诊断，不能作为未见题泛化结论；宽版 SFT 数据与 MBPP train 的静态重叠见 sft-training-overlaps.json。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
