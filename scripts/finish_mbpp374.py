"""Reuse 342 completed profiles; judge only missing tasks and freeze middle pool."""
import json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint,load_data
from grpo.backend import LocalJudge
from grpo.profile_train import difficulty
from codereason.rewards.execution import rewards

def main():
    root=ROOT/'data/processed/MBPP374';out=ROOT/'reports/experiments/mbpp374-20261208';out.mkdir(parents=True,exist_ok=True)
    catalog=[json.loads(x) for x in (root/'catalog.jsonl').read_text(encoding='utf8').splitlines()]
    reused=ROOT/'reports/experiments/mbpp-full-profile-sandboxfusion-20261208'
    old=read_json(ROOT/'reports/experiments/grpo-train-profile-20261204/combined/metrics.json')
    if read_json(out/'generations/run.json')['model']!=old['identity']['model']:raise ValueError('Different SFT model')
    if read_json(reused/'summary.json')['tasks']!=342:raise ValueError('Incomplete reusable profiles')
    backend=LocalJudge(execution_backend='sandboxfusion');profiles=[];training=[];blocked=[]
    for item in catalog:
        row=item['record'];tid=row['task_id'];jp=out/'judgements'/(tid+'.json')
        if item['previously_profiled']:
            source=reused/'tasks'/(tid+'.json');r=read_json(source)
            if r['candidates_sha256']!=read_json(ROOT/r['archive_paths']['generation'])['candidates_sha256']:raise ValueError('Inherited candidates changed')
            results=r['new_results'];provenance={'type':'inherited_completed_sandboxfusion_profile','path':source.relative_to(ROOT).as_posix(),'sha256':digest(source)}
        else:
            gp=out/'generations'/(tid+'.json');g=read_json(gp)
            if g['prompt_sha256']!=fingerprint(row['prompt']) or g['candidates_sha256']!=fingerprint(g['candidates']) or len(g['candidates'])!=8:raise ValueError('Invalid new profile')
            binding={'runtime':backend.runtime,'record':fingerprint(row),'generation':digest(gp)}
            if jp.exists():
                cached=read_json(jp)
                if cached['binding']!=binding:raise ValueError('Changed judge or candidates')
                results=cached['results']
            else:
                results=backend.batch([(c['completion'],row) for c in g['candidates']]);write_json(jp,{'binding':binding,'results':results})
            provenance={'type':'new_sandboxfusion_profile','path':jp.relative_to(ROOT).as_posix(),'sha256':digest(jp)}
        if len(results)!=8:raise ValueError('Not eight candidates')
        k=sum(rewards(r)['binary']>0 for r in results)
        exclude=bool(item['quarantined'] or item['known_overlap_reasons'])
        record={**row,'dataset_version':'v5','sft_profile_successes':k,'sampling_weight':1,'ready_for_training':True}
        profiles.append({'task_id':tid,'fully_passed':k,'samples':8,'difficulty':difficulty(k),'excluded_from_training':exclude,
          'known_overlap_reasons':item['known_overlap_reasons'],'quarantined':item['quarantined'],
          'training_record_sha256':fingerprint(record),'provenance':provenance})
        if 1<=k<=7:
            if exclude:blocked.append(tid)
            else:training.append(record)
        if not item['previously_profiled']:print(tid,k,flush=True)
    assert len(profiles)==374
    destination=ROOT/'data/processed/MBPP374-Middle';destination.mkdir(parents=True,exist_ok=True)
    validation=load_data('v4')[0]['validation']
    for split,rs in [('train',training),('validation',validation)]:
        (destination/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf8',newline='\n')
    summary={'complete':True,'reused_profiles':342,'new_profiles':32,'all_candidates':374*8,
      'difficulty_counts_all':dict(Counter(r['difficulty'] for r in profiles)),
      'training_tasks':len(training),'training_difficulty_counts':dict(Counter(difficulty(r['sft_profile_successes']) for r in training)),
      'middle_tasks_blocked_for_overlap_or_quarantine':blocked,'overlap_policy':'isolate known evaluation overlaps; retain frozen87 validation',
      'model':old['identity']['model'],'runtime_for_new_profiles':backend.runtime,'tasks':profiles}
    # Keep total numeric coverage separate from the full task records.
    summary['total_tasks']=374
    write_json(destination/'profile.json',summary);write_json(out/'profile.json',summary)
    artifacts={s:digest(destination/(s+'.jsonl')) for s in ('train','validation')};artifacts['profile']=digest(destination/'profile.json')
    binding={'artifacts':artifacts,'model':old['identity']['model'],'catalog_sha256':digest(root/'catalog.jsonl'),'selection':'all 1..7/8, uniform, excluding confirmed overlaps and quarantine'}
    write_json(destination/'manifest.json',{'ready':True,'binding':binding,'fingerprint':fingerprint(binding),'artifacts':artifacts,'counts':{'train':len(training),'validation':87}})
    load_data('v5');print('MBPP374_PROFILE_AND_CURRICULUM_READY',len(training),flush=True)
if __name__=='__main__':main()
