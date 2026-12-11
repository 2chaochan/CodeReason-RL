"""CPU-only real autograd/LoRA smoke. Controlled rewards, never a 4B RLVR result."""
import argparse
import copy
from pathlib import Path
import torch
from grpo.common import fingerprint, write_json, source_hashes
from grpo.kodcode_train import Policy, run
from grpo.kodcode_state import policy_hash


class ControlledJudge:
    identity={'kind':'CPU structural fixture; synthetic binary groups'}
    def __init__(self, all_mixed=False): self.calls=0; self.all_mixed=all_mixed
    def batch(self, requests):
        self.calls+=1; result=[]
        for i,(_,task) in enumerate(requests):
            group=i//8
            if self.all_mixed or self.calls!=2:
                reward=int(i%8<4) if self.all_mixed or group%3==0 else int(group%3==2)
            else:reward=group%2  # Both0/8 and8/8, no effective groups.
            result.append({'task_id':task['task_id'],'tests_sha256':fingerprint(task['hidden_pytest']),'reward':reward})
        return result


def make(cfg):
    from transformers import Qwen3Config,Qwen3ForCausalLM,PreTrainedTokenizerFast,set_seed
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from peft import get_peft_model
    from grpo.train import lora_configuration
    set_seed(123)
    tokenizer=Tokenizer(WordLevel({'[PAD]':0,'[EOS]':1,'[UNK]':2,**{f't{i}':i+3 for i in range(61)}},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,pad_token='[PAD]',eos_token='[EOS]',unk_token='[UNK]',padding_side='left')
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=128,eos_token_id=1,pad_token_id=0))
    model=get_peft_model(model,lora_configuration(cfg));model.train()
    policy=Policy(model,tok,cfg,[])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=0.)
    return policy,optimizer


def frozen(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if not p.requires_grad}


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new smoke directory')
    torch.set_num_threads(2)
    cfg={'prompts_per_microbatch':16,'gradient_accumulation_steps':1,'num_generations':8,'generation_batch_size':8,
         'learning_rate':1e-5,'beta':0.,'lora_r':2,'lora_alpha':4,'temperature':.8,'top_p':.95,
         'max_prompt_tokens':16,'max_completion_length':6,'max_grad_norm':1.,'checkpoint_steps':1,'max_batches':3}
    tasks=[{'task_id':f'fixture_{i}','prompt':f't0 t1 t{i%50+2}','hidden_pytest':'CPU fixture only'} for i in range(32)]
    schedule=[{'task_id':t['task_id'],'exposure':epoch} for epoch in (1,2) for t in tasks]
    policy,optimizer=make(cfg);base=frozen(policy.model);initial=policy_hash(policy.model);points=[];moments=[];policies=[]
    def observe(stats,opt):
        points.append(stats);moments.append(copy.deepcopy(opt.state_dict()));policies.append(policy_hash(policy.model))
    state=run(policy,optimizer,tasks,schedule,cfg,args.output/'three-step','cpu-three-step-v1',ControlledJudge(),observer=observe)
    assert [r['effective_groups'] for r in points]==[6,0,6]
    assert [r['optimizer_step_skipped'] for r in points]==[False,True,False]
    assert [r['parameters_changed'] for r in points]==[True,False,True]
    assert policies[0]==policies[1] and policies[2]!=policies[1] and initial!=policies[0]
    assert same(moments[0],moments[1]) and not same(moments[1],moments[2])
    assert same(base,frozen(policy.model)) and state['optimizer_steps']==2
    assert state['cursor']==48 and max(state['exposures'].values())==2
    for row in points:
        assert row['entropy_nats']>0 and row['mean_completion_tokens']>0
    # Non-divisible finite schedule: no padding, no repeats beyond the second visit.
    small=tasks[:7];odd=[{'task_id':t['task_id'],'exposure':epoch} for epoch in (1,2) for t in small]
    tiny={**cfg,'prompts_per_microbatch':4,'max_batches':4}
    full,opt=make(tiny);full_steps=[]
    result=run(full,opt,small,odd,tiny,args.output/'tail-full','tail-v1',ControlledJudge(True),observer=lambda s,o:full_steps.append(s))
    expected=policy_hash(full.model);expected_optimizer=copy.deepcopy(opt.state_dict())
    assert result['cursor']==14 and [r['total_groups'] for r in full_steps]==[4,4,4,2]
    interrupted,opt2=make(tiny)
    run(interrupted,opt2,small,odd,tiny,args.output/'tail-resume','tail-v1',ControlledJudge(True),stop_after=1)
    resumed,opt3=make(tiny)
    continued=run(resumed,opt3,small,odd,tiny,args.output/'tail-resume','tail-v1',ControlledJudge(True),resume=True)
    assert expected==policy_hash(resumed.model) and same(expected_optimizer,opt3.state_dict())
    assert continued==result
    # Same16 effective prompts via8x2 must produce exactly the same update path.
    fallback={**cfg,'prompts_per_microbatch':8,'gradient_accumulation_steps':2}
    alternate,opt4=make(fallback)
    run(alternate,opt4,tasks,schedule,fallback,args.output/'fallback8x2','fallback-v1',ControlledJudge())
    assert policy_hash(alternate.model)==policy_hash(policy.model)
    report={'passed':True,'kind':'CPU random tiny Qwen3 + actual PEFT LoRA/AdamW; controlled binary rewards',
            'batch_steps':3,'prompts_per_batch':16,'samples_per_prompt':8,'candidates':384,'effective_groups':[6,0,6],
            'optimizer_steps':2,'parameter_updates':[True,False,True],'zero_variance_adam_state_unchanged':True,
            'frozen_base_unchanged':True,'new_sampling_each_visit':True,'max_exposures':2,
            'fallback8x2_matches16x1':True,'non_divisible_tail_groups':[4,4,4,2],
            'resume_parameters_and_optimizer_exact_match':True,'source_hashes':source_hashes(),
            'torch':torch.__version__,'device':'cpu','not_tested':'4B GPU memory/throughput or actual RLVR performance gains'}
    write_json(args.output/'report.json',report);print(report)


if __name__=='__main__':main()
