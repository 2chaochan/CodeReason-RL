"""Frozen middle-only curriculum from complete official MBPP train coverage."""
import json
from grpo.common import ROOT,read_json,digest,fingerprint,load_data

def load_middle():
    root=ROOT/'data/processed/MBPP374-Middle';m=read_json(root/'manifest.json')
    if not m['ready'] or fingerprint(m['binding'])!=m['fingerprint']:raise ValueError('Unfrozen middle curriculum')
    rows={}
    for split in ('train','validation'):
        path=root/(split+'.jsonl')
        if digest(path)!=m['artifacts'][split]:raise ValueError('Middle data changed')
        rows[split]=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
    profile_path=root/'profile.json'
    if digest(profile_path)!=m['artifacts']['profile']:raise ValueError('Profile changed')
    profile=read_json(profile_path);lookup={r['task_id']:r for r in profile['tasks']}
    train=rows['train']
    if len(lookup)!=374 or len({r['task_id'] for r in train})!=len(train):raise ValueError('Incomplete profile or duplicates')
    expected={tid for tid,t in lookup.items() if 1<=t['fully_passed']<=7 and not t['excluded_from_training']}
    if {r['task_id'] for r in train}!=expected:raise ValueError('Not complete middle-only selection')
    if any(r['sampling_weight']!=1 or r['split']!='train' or fingerprint(r)!=lookup[r['task_id']]['training_record_sha256'] for r in train):raise ValueError('Changed task record')
    validation,identity=load_data('v4')
    if fingerprint(rows['validation'])!=fingerprint(validation['validation']):raise ValueError('Frozen validation changed')
    return rows,{'manifest_sha256':digest(root/'manifest.json'),'reference_fingerprint':m['fingerprint'],'split_hashes':{s:fingerprint(r) for s,r in rows.items()}}
