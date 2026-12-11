import shutil
import pytest
from grpo.public_example_protocol import DEFAULT,load_contract,hidden_reward,pass_at_k

def test_frozen_contract_rejects_tampered_public_prompts(tmp_path):
    shutil.copytree(DEFAULT,tmp_path/'contract')
    p=tmp_path/'contract'/'public-prompts.jsonl';p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='artifact changed'):load_contract(tmp_path/'contract')

def test_reward_routes_hidden_only_and_rejects_validation_training(monkeypatch):
    _,tasks,_,_=load_contract();train=next(r for r in tasks if r['task_id']=='mbpp_train_713');val=next(r for r in tasks if r['split']=='validation')
    import codereason.sandbox.judge as judge
    seen=[]
    def evaluate(code,task,backend):
        seen.append(task['tests'])
        return {'status':'pass','syntax_valid':True,'total_tests':len(task['tests']),'passed_tests':len(task['tests'])}
    monkeypatch.setattr(judge,'evaluate',evaluate)
    assert hidden_reward('unused',train,object(),training=True)['reward']==1
    assert len(seen[0])==1 and train['public_example'] not in seen[0]
    with pytest.raises(ValueError,match='Validation gradients'):hidden_reward('unused',val,object(),training=True)
    with pytest.raises(ValueError,match='Unbound'):hidden_reward('unused',{**train,'tests':[train['public_example']]},object())

def test_baseline32_to8_estimator():
    assert pass_at_k(32,0,8)==0
    assert pass_at_k(32,32,8)==1
    assert pass_at_k(32,1,8)==.25
    with pytest.raises(ValueError):pass_at_k(7,1,8)
