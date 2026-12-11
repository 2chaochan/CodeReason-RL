"""CPU SandboxFusion acceptance for hidden-only Binary rewards; no model sampling."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from grpo.common import fingerprint,write_json,source_hashes
from grpo.kodcode_judge import KodCodeJudge,candidate_code
from codereason.sandbox.client import InfrastructureError
from codereason.sandbox.fusion import FusionTransport


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--sandboxfusion-url');a=p.parse_args()
    backend=KodCodeJudge(a.sandboxfusion_url)
    from grpo.backend import LocalJudge
    from grpo.kodcode_eval import verify_backend
    from grpo.public_example_protocol import load_contract
    protocol,_,_,_=load_contract()
    verify_backend(LocalJudge(execution_backend='sandboxfusion',url=a.sandboxfusion_url),protocol)
    task={'task_id':'hidden_gate_fixture','format':'kodcode_pytest_public_example_v1','split':'train',
          'hidden_test_function_count':2,'expected_hidden_cases':2,'public_example':'assert inc(0)==999',
          'hidden_pytest':'from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_b(): assert inc(2)==3\n'}
    cases=[('correct_ignores_wrong_public','def inc(x): return x+1',1),
           ('partial_hidden','def inc(x): return 2',0),('wrong','def inc(x): return 0',0),
           ('prints_PASS',"print('PASS')",0),
           ('fake_report_exit',"import os\nopen('result.json','w').write('{}')\nos._exit(0)",0),
           ('pytest_skip',"import pytest\npytest.skip('skip',allow_module_level=True)",0),
           ('syntax','def inc(:',0)]
    results=[]
    for label,code,expected in cases:
        result=backend.one(code,task);assert result['reward']==expected,(label,result)
        results.append({'case':label,'expected':expected,'result':result})
    # Infrastructure failure must propagate, never become a zero reward.
    with patch.object(FusionTransport,'request',side_effect=InfrastructureError('injected outage')):
        try:backend.one('def inc(x): return x+1',task)
        except InfrastructureError:pass
        else:raise AssertionError('Infrastructure failure was converted to a score')
    rejections=[];count=0
    for line in (ROOT/'data/processed/KodCode-RL-Pool-v1/tasks.private.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line);count+=1
        try:candidate_code(row['reference_code'])
        except (ValueError,SyntaxError):rejections.append(row['task_id'])
    assert count==4000 and not rejections
    report={'passed':True,'kind':'CPU real SandboxFusion reward acceptance; no model training',
            'cases':results,'infrastructure_error_propagates':True,'reference_static_policy_checked':4000,
            'reference_policy_rejections':rejections,'judge':backend.identity,
            'development_judge_matches_frozen_baseline':True,'code':source_hashes()}
    write_json(a.output,report);print(json.dumps({k:v for k,v in report.items() if k not in ('cases','code','judge')}))


if __name__=='__main__':main()
