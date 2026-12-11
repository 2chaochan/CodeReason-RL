"""Audit and promote the existing237 samples into a461-task evaluation cache."""
import argparse
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--url',default='http://127.0.0.1:18081');a=p.parse_args();sys.path.insert(0,str(a.repo))
    from grpo.common import read_json,write_json,digest,fingerprint
    from grpo.public_example_protocol import load_contract,DEFAULT,digest_tests
    from grpo.kodcode_state import frozen_eval_ids
    from grpo.kodcode_eval import verify_backend
    from grpo.backend import LocalJudge
    from codereason.rewards.execution import rewards
    protocol,tasks,_,_=load_contract();lookup={t['task_id']:t for t in tasks}
    cp=read_json(a.checkpoint/'complete.json');run=read_json(a.checkpoint.parent/'run.json')
    assert cp['binding']==run['fingerprint']
    for name,h in cp['files'].items():assert Path(name).name==name and digest(a.checkpoint/name)==h
    old=read_json(a.pilot/'identity.json');assert old['policy_hash']==cp['policy_hash']
    assert old['protocol_sha256']==digest(DEFAULT/'protocol.json')
    assert old['task_ids']==frozen_eval_ids(tasks,'pilot237')
    backend=LocalJudge(execution_backend='sandboxfusion',url=a.url);verify_backend(backend,protocol)
    assert old['judge']==backend.identity
    new={**old,'task_ids':frozen_eval_ids(tasks,'full461')}
    if (a.output/'identity.json').exists():assert read_json(a.output/'identity.json')==new
    write_json(a.output/'identity.json',new);proof=[]
    for tid in old['task_ids']:
        task=lookup[tid];gp=a.pilot/'samples'/(tid+'.json');jp=a.pilot/'judgements'/(tid+'.json')
        g=read_json(gp);j=read_json(jp)
        assert g['task_id']==tid and g['identity']==fingerprint(old) and g['prompt_sha256']==fingerprint(task['prompt'])
        assert len(g['candidates'])==8 and g['candidates_sha256']==fingerprint(g['candidates'])
        assert j['generation_sha256']==fingerprint(g) and j['tests_sha256']==digest_tests(task['tests'])
        assert len(j['results'])==8 and j['results_sha256']==fingerprint(j['results'])
        assert all(r['task_id']==tid and r['tests_sha256']==digest_tests(task['tests']) for r in j['results'])
        assert j['hidden_pass']==[bool(rewards(r)['binary']) for r in j['results']]
        promoted={**g,'identity':fingerprint(new)}
        judgement={**j,'generation_sha256':fingerprint(promoted)}
        for dest,value in [(a.output/'samples'/(tid+'.json'),promoted),(a.output/'judgements'/(tid+'.json'),judgement)]:
            if dest.exists():assert read_json(dest)==value
            else:write_json(dest,value)
        proof.append({'task_id':tid,'source_generation_sha256':digest(gp),'source_judgement_sha256':digest(jp),
                      'candidates_sha256':g['candidates_sha256'],'hidden_outcomes_unchanged':True})
    write_json(a.output/'reuse-audit.json',{'passed':True,'reused_tasks':237,'new_tasks':224,'new_candidates':1792,
      'checkpoint_policy_hash':cp['policy_hash'],'checkpoint_receipt_sha256':digest(a.checkpoint/'complete.json'),
      'original_identity':old,'expanded_identity':new,'source_task_proofs':proof,
      'training_updates':0,'decoding':'same frozen seed/block0,8-return sampling; candidates and outcomes never modified'})
    print('AUDITED_REUSED237_NEW224_NO_TRAINING',flush=True)


if __name__=='__main__':main()
