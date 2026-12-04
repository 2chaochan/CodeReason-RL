"""Freeze uniform Hard/Medium/Easy training tasks from the stationary SFT profile."""
from collections import Counter
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from grpo.common import digest,fingerprint,load_data,read_json,write_json
from grpo.profile_train import load_pool,merge_shards
from scripts.prepare_grpo_v2 import write_jsonl

PROFILE = ROOT/'reports/experiments/grpo-train-profile-20261204'
DEST = ROOT/'data/processed/MBPP-GRPO-v3'
REPORT = ROOT/'reports/experiments/grpo-data-v3-20261204'


def select_middle(rows,tasks):
    lookup={r['task_id']:r for r in rows}
    if len(tasks)!=len(rows) or {t['task_id'] for t in tasks}!=set(lookup):
        raise ValueError('Profile must cover each unique training task exactly once')
    selected=[]
    for t in tasks:
        k=t['fully_passed']
        if type(k) is not int or not 0<=k<=8 or t['samples']!=8:
            raise ValueError('Invalid eight-draw profile')
        expected='Extreme Hard' if k==0 else 'Hard' if k<=2 else 'Medium' if k<=5 else 'Easy' if k<=7 else 'Mastered'
        if t['difficulty']!=expected:raise ValueError('Profile category/count mismatch')
        if not t['quarantined'] and 1<=k<=7:selected.append(t)
    return selected


def main():
    if (ROOT/'data/manifests/mbpp_grpo.v3.json').exists():
        load_data('v3');print('Existing frozen v3 verified; not rewritten');return
    rows,pool=load_pool()
    verified=merge_shards([PROFILE/'shard-0',PROFILE/'shard-1'],REPORT/'profile-verification')
    published=read_json(PROFILE/'combined/metrics.json')
    if verified!=published:raise ValueError('Published profile differs from bound candidates/judgements')
    selected=select_middle(rows,verified['tasks']);lookup={r['task_id']:r for r in rows}
    if len(selected)!=128 or Counter(t['difficulty'] for t in selected)!={'Hard':47,'Medium':36,'Easy':45}:
        raise ValueError('Unexpected frozen middle subset')
    binding={'parent_pool':pool,'profile_metrics_sha256':digest(PROFILE/'combined/metrics.json'),
             'profile_model_manifest_sha256':verified['identity']['model']['manifest_sha256'],
             'profile_shard_fingerprints':verified['shard_fingerprints'],
             'selection_rule':'nonquarantined training tasks with 1..7 fully passing samples of eight',
             'selected_task_ids':[t['task_id'] for t in selected],
             'parent_records':{t['task_id']:fingerprint(lookup[t['task_id']]) for t in selected},
             'validation_fingerprint':pool['v1']['split_hashes']['validation'],
             'builder_sha256':digest(Path(__file__)),
             'reference_evidence':'inherit exact reference code/tests from Docker-verified v1/v2 parent records',
             'sampling':'one uniform slot per independent task'}
    bound=fingerprint(binding);train=[]
    for t in selected:
        r=copy.deepcopy(lookup[t['task_id']])
        r.update(dataset_version='v3',sampling_weight=1,curriculum_stratum=t['difficulty'],sft_profile_successes=t['fully_passed'],
                 parent_record_sha256=fingerprint(lookup[t['task_id']]),reference_validation='inherited_verified_training_tests',
                 reference_validation_fingerprint=bound)
        train.append(r)
    write_jsonl(DEST/'train.jsonl',train)
    (DEST/'validation.jsonl').write_bytes((ROOT/'data/processed/MBPP-GRPO-Verified/validation.jsonl').read_bytes())
    write_jsonl(DEST/'selection.jsonl',selected)
    manifest={'dataset_version':'v3','ready_for_training':True,'fingerprint':bound,'binding':binding,
              'counts':{'train':128,'validation':87},'sampling_slots':128,
              'selected_strata':dict(Counter(t['difficulty'] for t in selected)),
              'validation_reference_fingerprint':pool['v1']['reference_fingerprint'],
              'artifacts':[{'path':p.relative_to(ROOT).as_posix(),'sha256':digest(p)} for p in
                           (DEST/'train.jsonl',DEST/'validation.jsonl',DEST/'selection.jsonl')],
              'limitations':'Single-seed model-relative selection, not guaranteed future advantage or validation improvement; tests/reference code unchanged.'}
    write_json(ROOT/'data/manifests/mbpp_grpo.v3.json',manifest)
    print({'counts':manifest['counts'],'strata':manifest['selected_strata'],'fingerprint':bound})


if __name__=='__main__':main()
