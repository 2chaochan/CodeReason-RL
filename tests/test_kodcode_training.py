"""Critical gradient normalization, finite schedules and evaluation recovery."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from grpo.kodcode_policy import advantages, token_statistics, update
from grpo.kodcode_state import frozen_eval_ids
from grpo.kodcode_train import run, load_settings
from grpo.common import ROOT, fingerprint


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.embed=torch.nn.Embedding(16,8);self.proj=torch.nn.Linear(8,16)
    def forward(self,input_ids,attention_mask=None,use_cache=False,logits_to_keep=0):
        return SimpleNamespace(logits=self.proj(self.embed(input_ids))[:,-logits_to_keep:])


def groups():
    return {'task_id':'a','prompt_ids':[1,2],
            'candidates':[{'tokens':[3,4] if i<4 else [5,6,7]} for i in range(8)],
            'rewards':[1]*4+[0]*4}


class TrainingChecks(unittest.TestCase):
    def test_groupwise_advantages_do_not_use_batch_statistics(self):
        a,active=advantages([[1]*8,[0]*8,[1]+[0]*7])
        self.assertEqual(active,[2]);self.assertEqual(a[:2],[[0.]*8,[0.]*8])
        self.assertAlmostEqual(sum(a[2]),0)
        expected=(torch.tensor([1.]+[0.]*7)-.125)/(torch.tensor([1.]+[0.]*7).std()+1e-4)
        self.assertTrue(torch.allclose(torch.tensor(a[2]),expected))
        with self.assertRaises(ValueError):advantages([[0]*7])

    def test_invalid_groups_cannot_dilute_valid_group_gradient(self):
        torch.manual_seed(42);first=TinyModel();second=copy.deepcopy(first)
        cfg={'num_generations':8,'prompts_per_microbatch':1,'temperature':.8,'max_grad_norm':1.}
        opt1=torch.optim.AdamW(first.parameters(),lr=1e-3,weight_decay=0.)
        opt2=torch.optim.AdamW(second.parameters(),lr=1e-3,weight_decay=0.)
        g=groups();invalid=copy.deepcopy(g);invalid['rewards']=[0]*8
        one=update(first,opt1,[g],cfg);two=update(second,opt2,[invalid,g,invalid],cfg)
        self.assertEqual(one['effective_groups'],two['effective_groups'])
        for p,q in zip(first.parameters(),second.parameters()):self.assertTrue(torch.equal(p,q))

    def test_teacher_forcing_selects_completion_tokens_only(self):
        model=TinyModel();prompt=[1,2,3];completion=[4,5,6]
        logps,entropy,n=token_statistics(model,prompt,completion,.8)
        logits=model(torch.tensor([prompt+completion[:-1]]),logits_to_keep=3).logits[0].float()/.8
        expected=logits.log_softmax(-1).gather(1,torch.tensor(completion)[:,None]).squeeze()
        self.assertTrue(torch.allclose(logps,expected,atol=1e-6));self.assertEqual(n,3);self.assertGreater(entropy,0)

    def test_string_stop_eos_padding_is_not_an_action_in_training_loss(self):
        from grpo.kodcode_train import decode_candidate
        tok=SimpleNamespace(eos_token_id=1,decode=lambda ids,**k:''.join({1:'',2:'return 1',3:'\n### Problem'}[i] for i in ids))
        train=decode_candidate([2,3,1,1],tok,['\n### Problem'],mask_stop_padding=True)
        evaluation=decode_candidate([2,3,1,1],tok,['\n### Problem'])
        self.assertEqual(train['tokens'],[2,3]);self.assertEqual(evaluation['tokens'],[2,3,1])
        self.assertEqual(train['completion'],'return 1');self.assertFalse(train['truncated'])
        natural=decode_candidate([2,1,1],tok,['\n### Problem'],mask_stop_padding=True)
        self.assertEqual(natural['tokens'],[2,1])

    def test_configs_and_pilot_selection_are_fixed_and_separate(self):
        for name in ('kodcode16.json','kodcode8-accum2.json'):
            c=load_settings(ROOT/'grpo/configs'/name)
            self.assertEqual(c['prompts_per_microbatch']*c['gradient_accumulation_steps'],16)
            self.assertEqual(c['learning_rate'],1e-5);self.assertEqual(c['beta'],0.)
        from grpo.public_example_protocol import load_contract
        _,tasks,_,_=load_contract();ids=frozen_eval_ids(tasks,'pilot237')
        self.assertEqual(len(ids),237);self.assertEqual(ids,frozen_eval_ids(tasks,'pilot237'))
        self.assertEqual(sum(t.startswith('mbpp_validation_') for t in ids),87)
        self.assertTrue(all(t.startswith('mbpp_') for t in ids))

    def test_evaluation_decoder_keeps_frozen_numbers_when_training_changes(self):
        from grpo.kodcode_train import Policy
        model=TinyModel();seen=[]
        def generate(**kwargs):
            seen.append(kwargs);return torch.tensor([[2,3,1]]*8)
        model.generate=generate
        tok=SimpleNamespace(encode=lambda *a,**k:[2,3],decode=lambda *a,**k:'code',pad_token_id=0,eos_token_id=1)
        policy=Policy(model,tok,{'temperature':.6,'top_p':.7,'max_completion_length':3,'max_prompt_tokens':1,'generation_batch_size':1},[])
        cs=policy.sample({'task_id':'public','prompt':'plain'},seed=42,evaluation=True)
        self.assertEqual(len(cs),8);gc=seen[0]['generation_config']
        self.assertEqual((gc.temperature,gc.top_p,gc.num_return_sequences,gc.max_new_tokens),(.8,.95,8,512))

    def test_development_cache_survives_judge_outage_without_resampling(self):
        from grpo.kodcode_eval import evaluate
        from grpo.public_example_protocol import load_contract,digest_tests
        from codereason.sandbox.client import InfrastructureError
        _,tasks,_,_=load_contract();ids=frozen_eval_ids(tasks,'pilot237')
        generated=[]
        class PublicOnly:
            def sample(self,row,**kwargs):
                assert set(row)=={'task_id','prompt'}
                generated.append(row['task_id']);return [{'completion':'fixture'} for _ in range(8)]
        class Backend:
            identity={'kind':'controlled CPU evaluation fixture'}
            calls=0
            def batch(self,requests):
                self.calls+=1
                if self.calls==1:raise InfrastructureError('injected outage')
                return [{'task_id':t['task_id'],'status':'pass','syntax_valid':True,
                         'total_tests':len(t['tests']),'passed_tests':len(t['tests']),
                         'tests_sha256':digest_tests(t['tests'])} for c,t in requests]
        with TemporaryDirectory() as temp:
            backend=Backend()
            with self.assertRaises(InfrastructureError):evaluate(PublicOnly(),backend,temp,ids,'mock-policy')
            self.assertEqual(len(generated),1)
            result=evaluate(PublicOnly(),backend,temp,ids,'mock-policy')
            self.assertEqual(len(generated),237)
            self.assertEqual(result['metrics']['validation']['tasks'],87)
            self.assertEqual(result['metrics']['train']['tasks'],150)
            # Valid cached output is idempotent; corruption cannot become a score.
            calls=backend.calls;evaluate(PublicOnly(),backend,temp,ids,'mock-policy')
            self.assertEqual(backend.calls,calls);self.assertEqual(len(generated),237)
            path=Path(temp)/'judgements'/(ids[0]+'.json');record=json.loads(path.read_text())
            record['hidden_pass'][0]=False;path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'binding'):evaluate(PublicOnly(),backend,temp,ids,'mock-policy')

    def test_checkpoint25_evaluation_failure_is_retried_before_new_data(self):
        tasks=[{'task_id':f'f{i}','prompt':'fixture','hidden_pytest':'fixture'} for i in range(104)]
        schedule=[{'task_id':r['task_id'],'exposure':1} for r in tasks]
        model=TinyModel();calls=[];evaluated=[]
        policy=SimpleNamespace(model=model,tokenizer=None,encode=lambda r:[1])
        def sample(row):calls.append(row['task_id']);return [{'tokens':[1],'completion':'fixture'} for _ in range(8)]
        policy.sample=sample
        class Backend:
            identity={'mock':True}
            def batch(self,requests):return [{'task_id':r['task_id'],'reward':0,'tests_sha256':fingerprint(r['hidden_pytest'])} for c,r in requests]
        cfg={'prompts_per_microbatch':4,'gradient_accumulation_steps':1,'checkpoint_steps':25,'max_batches':26}
        stats={'effective_groups':0,'total_groups':4,'optimizer_step_skipped':True,'entropy_nats':1.}
        def evaluate(p,state,cp):
            evaluated.append(state['batch_step'])
            if len(evaluated)==1:raise RuntimeError('injected evaluation outage')
        def checkpoint(self,model,tok,state):return self.out/f'checkpoint-{state["batch_step"]:06d}'
        with TemporaryDirectory() as temp,patch('grpo.kodcode_train.update',return_value=stats),patch('grpo.kodcode_state.Recovery.checkpoint',checkpoint):
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
            with self.assertRaisesRegex(RuntimeError,'evaluation outage'):
                run(policy,optimizer,tasks,schedule,cfg,temp,'fixture',Backend(),evaluate)
            self.assertEqual(len(calls),100);self.assertFalse((Path(temp)/'batches/000026').exists())
            run(policy,optimizer,tasks,schedule,cfg,temp,'fixture',Backend(),evaluate,resume=True)
            self.assertEqual(evaluated,[25,25,26]);self.assertEqual(len(calls),104)
            records=[json.loads(x) for x in (Path(temp)/'steps.jsonl').read_text().splitlines()]
            self.assertEqual([r['batch_step'] for r in records],list(range(1,27)))

    def test_incomplete_sampling_is_not_silently_sampled_again(self):
        from grpo.kodcode_train import batch_samples
        calls=[]
        def fail(row):calls.append(row['task_id']);raise RuntimeError('sampling interruption')
        policy=SimpleNamespace(model=TinyModel(),encode=lambda r:[1],sample=fail)
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError,'sampling interruption'):
                batch_samples(policy,[{'task_id':'f','prompt':'public'}],temp,1,0,'binding')
            with self.assertRaisesRegex(RuntimeError,'Incomplete sampling reservation'):
                batch_samples(policy,[{'task_id':'f','prompt':'public'}],temp,1,0,'binding')
        self.assertEqual(len(calls),1)

    def test_training_judge_outage_reuses_same_current_policy_samples(self):
        from codereason.sandbox.client import InfrastructureError
        calls=[];model=TinyModel()
        def sample(row):
            assert set(row)=={'task_id','prompt'}
            calls.append(row['task_id']);return [{'tokens':[1],'completion':'fixture'} for _ in range(8)]
        policy=SimpleNamespace(model=model,encode=lambda r:[1],sample=sample,tokenizer=None)
        tasks=[{'task_id':f'f{i}','prompt':'public','hidden_pytest':'private'} for i in range(4)]
        schedule=[{'task_id':r['task_id'],'exposure':1} for r in tasks]
        class Backend:
            identity={'mock':'outage'}
            calls=0
            def batch(self,requests):
                self.calls+=1
                if self.calls==1:raise InfrastructureError('outage')
                return [{'task_id':r['task_id'],'reward':0,'tests_sha256':fingerprint(r['hidden_pytest'])} for c,r in requests]
        cfg={'prompts_per_microbatch':4,'gradient_accumulation_steps':1,'checkpoint_steps':25,'max_batches':1}
        stats={'effective_groups':0,'total_groups':4,'optimizer_step_skipped':True}
        with TemporaryDirectory() as temp,patch('grpo.kodcode_train.update',return_value=stats),patch('grpo.kodcode_state.Recovery.checkpoint',return_value=Path('mock')):
            opt=torch.optim.AdamW(model.parameters(),lr=1e-5);backend=Backend()
            with self.assertRaises(InfrastructureError):run(policy,opt,tasks,schedule,cfg,temp,'binding',backend)
            self.assertEqual(len(calls),4)
            state=run(policy,opt,tasks,schedule,cfg,temp,'binding',backend,resume=True)
            self.assertEqual(len(calls),4);self.assertEqual(state['cursor'],4)


if __name__=='__main__':torch.set_num_threads(2);unittest.main()
