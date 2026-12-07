"""Freeze every usable verified MBPP training task, without difficulty filtering."""
from pathlib import Path
import copy,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from grpo.common import load_data,digest,fingerprint,write_json
from grpo.profile_train import load_pool
from scripts.prepare_grpo_v2 import write_jsonl

def main():
    if (ROOT/'data/manifests/mbpp_grpo.v4.json').exists():load_data('v4');return
    rows,pool=load_pool();selected=[r for r in rows if r['task_id'] not in pool['quarantined']]
    assert len(selected)==341
    binding={'parent_pool':pool,'selected_task_ids':[r['task_id'] for r in selected],
      'parent_records':{r['task_id']:fingerprint(r) for r in selected},
      'validation_fingerprint':pool['v1']['split_hashes']['validation'],'builder_sha256':digest(Path(__file__)),
      'selection_rule':'all verified training tasks except pre-existing contract quarantine; no difficulty filtering',
      'reference_evidence':'unchanged Docker-verified parent code and tests','sampling':'one uniform slot per independent task'}
    bound=fingerprint(binding);train=[]
    for parent in selected:
        row=copy.deepcopy(parent);row.update(dataset_version='v4',sampling_weight=1,curriculum_stratum='full_pool',
          parent_record_sha256=fingerprint(parent),reference_validation='inherited_verified_training_tests',reference_validation_fingerprint=bound)
        train.append(row)
    dest=ROOT/'data/processed/MBPP-GRPO-v4';write_jsonl(dest/'train.jsonl',train)
    (dest/'validation.jsonl').write_bytes((ROOT/'data/processed/MBPP-GRPO-Verified/validation.jsonl').read_bytes())
    manifest={'dataset_version':'v4','ready_for_training':True,'fingerprint':bound,'binding':binding,
      'counts':{'train':341,'validation':87},'sampling_slots':341,'validation_reference_fingerprint':pool['v1']['reference_fingerprint'],
      'artifacts':[{'path':p.relative_to(ROOT).as_posix(),'sha256':digest(p)} for p in (dest/'train.jsonl',dest/'validation.jsonl')],
      'limitations':'Full usable audited training split; raw exclusions are retained. Official test split is excluded from training.'}
    write_json(ROOT/'data/manifests/mbpp_grpo.v4.json',manifest);print(manifest['counts'])
if __name__=='__main__':main()
