"""Paired SandboxFusion rejudging of archived SFT samples, full pool or 93 hard tasks."""
import argparse,csv,json,sys,time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from grpo.profile_train import load_pool,check_generation
from grpo.sample_diagnostic import check_judgement
from grpo.backend import LocalJudge
from codereason.rewards.execution import rewards,group_metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scope',choices=('extreme93','all'),default='extreme93');a=p.parse_args();out=a.output
    archive=ROOT/'reports/experiments/grpo-train-profile-20261204'
    profile=read_json(archive/'combined/metrics.json')
    tasks=profile['tasks'] if a.scope=='all' else [t for t in profile['tasks'] if not t['quarantined'] and t['fully_passed']==0]
    count=342 if a.scope=='all' else 93
    if len(tasks)!=count:raise ValueError('Unexpected historical task count')
    pool,info=load_pool();lookup={r['task_id']:r for r in pool};inputs=[]
    for t in tasks:
        tid=t['task_id'];row=lookup[tid];found=[]
        for shard in ('shard-0','shard-1'):
            path=archive/shard
            gp=path/'generations'/(tid+'.json');jp=path/'judgements'/(tid+'.json')
            if not gp.exists():continue
            run=read_json(path/'run.json');g=read_json(gp);j=read_json(jp)
            check_generation(g,row,run['fingerprint'],run['identity']['sampling']['seed']);check_judgement(j,g,row)
            if sum(rewards(r)['binary'] for r in j['results'])!=t['fully_passed']:raise ValueError('Historical profile/judgement mismatch')
            found.append({'row':row,'generation':g,'old':j,'paths':{'generation':gp.relative_to(ROOT).as_posix(),'judgement':jp.relative_to(ROOT).as_posix()},
                          'hashes':{'generation':digest(gp),'judgement':digest(jp)}})
        if len(found)!=1:raise ValueError('Missing or ambiguous archived task '+tid)
        inputs.append(found[0])
    backend=LocalJudge(execution_backend='sandboxfusion')
    identity={'protocol':'paired-old-candidates-v2','scope':a.scope,'runtime':backend.runtime,'judge_identity':backend.identity,
      'profile_sha256':digest(archive/'combined/metrics.json'),'validator_sha256':digest(Path(__file__)),
      'task_ids':[x['row']['task_id'] for x in inputs],'records_sha256':fingerprint([x['row'] for x in inputs]),
      'archives':{x['row']['task_id']:x['hashes'] for x in inputs},'generation':f'No resampling; original {count*8} completions unchanged',
      'tests':'Identical frozen tests and reference rows as original profile',
      'quarantine':'743 included for audit only, never restored to training' if a.scope=='all' else '743 excluded'}
    if (out/'run.json').exists():
        if read_json(out/'run.json')!=identity:raise ValueError('Changed archives, runtime or code; use a new output directory')
    elif out.exists() and any(out.iterdir()):raise ValueError('Unbound existing output')
    else:write_json(out/'run.json',identity)
    started=time.monotonic();records=[];candidate_rows=[]
    for item in inputs:
        row=item['row'];tid=row['task_id'];target=out/'tasks'/(tid+'.json');g=item['generation'];old=item['old']['results']
        if target.exists():record=read_json(target)
        else:
            new=backend.batch([(c['completion'],row) for c in g['candidates']])
            if len(new)!=8:raise ValueError('Incomplete candidate group')
            for previous,current in zip(old,new):
                if previous['tests_sha256']!=current['tests_sha256'] or previous['task_id']!=current['task_id']:raise ValueError('Test/task mismatch')
            record={'task_id':tid,'problem':row['text'],'archive_paths':item['paths'],'candidates_sha256':g['candidates_sha256'],
              'old_results':old,'new_results':new,'old_rewards':[rewards(r) for r in old],'new_rewards':[rewards(r) for r in new]}
            write_json(target,record)
        records.append(record)
        for i,(previous,current,old_r,new_r) in enumerate(zip(record['old_results'],record['new_results'],record['old_rewards'],record['new_rewards'])):
            candidate_rows.append({'task_id':tid,'sample_index':i,'old_status':previous['status'],'new_status':current['status'],
              'old_passed_tests':previous['passed_tests'],'new_passed_tests':current['passed_tests'],'total_tests':current['total_tests'],
              'old_binary':old_r['binary'],'new_binary':new_r['binary'],'old_dense':old_r['dense'],'new_dense':new_r['dense'],
              'truncated':g['candidates'][i]['truncated']})
        progress={'completed_tasks':len(records),'total_tasks':count,'new_binary_positive_tasks':sum(any(r['binary']>0 for r in x['new_rewards']) for x in records),'seconds':round(time.monotonic()-started,1)}
        write_json(out/'progress.json',progress)
        if len(records)%10==0 or len(records)==count:print(json.dumps(progress),flush=True)
    task_rows=[]
    for r in records:
        task_rows.append({'task_id':r['task_id'],'quarantined':r['task_id'] in info['quarantined'],'old_full_passes':sum(x['binary']>0 for x in r['old_rewards']),
          'new_full_passes':sum(x['binary']>0 for x in r['new_rewards']),
          'old_dense_positive':sum(x['dense']>0 for x in r['old_rewards']),'new_dense_positive':sum(x['dense']>0 for x in r['new_rewards']),
          'old_dense_mean':group_metrics([x['dense'] for x in r['old_rewards']])['mean'],
          'new_dense_mean':group_metrics([x['dense'] for x in r['new_rewards']])['mean'],
          'new_binary_nonzero_variance':group_metrics([x['binary'] for x in r['new_rewards']])['zero_variance']==False,
          'problem':r['problem']})
    for name,rs in [('per-task.csv',task_rows),('per-candidate.csv',candidate_rows)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
    summary={'complete':True,'scope':a.scope,'tasks':count,'candidates':len(candidate_rows),'resampled':False,
      'old_binary_positive_tasks':sum(r['old_full_passes']>0 for r in task_rows),'new_binary_positive_tasks':sum(r['new_full_passes']>0 for r in task_rows),
      'old_binary_positive_candidates':sum(r['old_binary']>0 for r in candidate_rows),
      'new_binary_positive_candidates':sum(r['new_binary']>0 for r in candidate_rows),
      'still_zero_of_8':sum(r['new_full_passes']==0 for r in task_rows),
      'new_binary_mixed_groups':sum(r['new_binary_nonzero_variance'] for r in task_rows),
      'old_dense_positive_tasks':sum(r['old_dense_positive']>0 for r in task_rows),'new_dense_positive_tasks':sum(r['new_dense_positive']>0 for r in task_rows),
      'old_dense_positive_candidates':sum(r['old_dense']>0 for r in candidate_rows),'new_dense_positive_candidates':sum(r['new_dense']>0 for r in candidate_rows),
      'old_statuses':dict(Counter(r['old_status'] for r in candidate_rows)),'new_statuses':dict(Counter(r['new_status'] for r in candidate_rows)),
      'status_transitions':dict(Counter(r['old_status']+' -> '+r['new_status'] for r in candidate_rows)),
      'changed_binary_candidates':sum(r['old_binary']!=r['new_binary'] for r in candidate_rows),
      'changed_dense_candidates':sum(abs(r['old_dense']-r['new_dense'])>1e-12 for r in candidate_rows),
      'changed_status_candidates':sum(r['old_status']!=r['new_status'] for r in candidate_rows),
      'changed_passed_test_candidates':sum(r['old_passed_tests']!=r['new_passed_tests'] for r in candidate_rows),
      'changed_per_test_candidates':sum([t['status'] for t in x['per_test_status']]!=[t['status'] for t in y['per_test_status']] for r in records for x,y in zip(r['old_results'],r['new_results'])),
      'changed_task_ids':[r['task_id'] for r in task_rows if r['old_full_passes']!=r['new_full_passes'] or abs(r['old_dense_mean']-r['new_dense_mean'])>1e-12],
      'recovered_tasks':[r for r in task_rows if r['old_full_passes']==0 and r['new_full_passes']>0],
      'positive_meaning':'Binary positive = all frozen tests pass. Dense positive may reward valid syntax or partially passing tests; not equivalent to a correct solution.',
      'seconds':round(time.monotonic()-started,1)}
    from grpo.profile_train import difficulty
    summary['difficulty_counts']={version:{scope:dict(Counter(difficulty(r[version+'_full_passes']) for r in task_rows if scope=='all' or not r['quarantined'])) for scope in ('all','eligible')} for version in ('old','new')}
    summary['eligible']={'tasks':sum(not r['quarantined'] for r in task_rows),'candidates':sum(not r['quarantined'] for r in task_rows)*8,
      'old_correct':sum(r['old_full_passes'] for r in task_rows if not r['quarantined']),'new_correct':sum(r['new_full_passes'] for r in task_rows if not r['quarantined'])}
    write_json(out/'summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
