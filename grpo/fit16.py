"""On-policy sixteen-task fit diagnostic; training fit is not generalization."""
import argparse
import json
from pathlib import Path
import time
from grpo.common import (ROOT,read_json,write_json,fingerprint,load_data,load_config,load_model,
                         merged_identity,source_hashes,environment,training_schedule,evaluation_mode)
from grpo.backend import options,create_backend
from grpo.profile_train import evaluate_task,check_generation
from grpo.sample_diagnostic import task_seed
from grpo.recovery import preserved_rng,reliable_trainer_class,verify_checkpoint,rollback_journals

def candidate_ids(profile,rows):
    lookup={r['task_id']:r for r in rows};tasks=profile['tasks']
    eligible=[t for t in tasks if not t['quarantined'] and 1<=t['fully_passed']<=7 and t['task_id'] in lookup]
    # Prefer 3..5/8 to obtain useful binary contrast, without cherry-picking
    # validation outcomes or algorithm families. Tie order is fixed before GPU use.
    return [t['task_id'] for t in sorted(eligible,key=lambda t:(not 3<=t['fully_passed']<=5,fingerprint({'seed':20261207,'task':t['task_id']})))]

def generate_eight(model,tokenizer,row,seed,cfg):
    import torch
    from transformers import GenerationConfig,set_seed
    set_seed(seed)
    inputs=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt').to(model.device)
    config=GenerationConfig(do_sample=True,num_return_sequences=8,temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=0,
                            max_new_tokens=cfg['max_completion_length'],repetition_penalty=1.,use_cache=True,
                            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
    with evaluation_mode(model),torch.inference_mode():
        ids=model.generate(**inputs,generation_config=config)[:,inputs.input_ids.shape[1]:].tolist()
    result=[]
    for i,tokens in enumerate(ids):
        if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
        result.append({'kind':'sampled','sample_index':i,'completion':tokenizer.decode(tokens,skip_special_tokens=True),
                       'generated_tokens':len(tokens),'truncated':not tokens or tokens[-1]!=tokenizer.eos_token_id})
    return result

def evaluate_samples(model,tokenizer,rows,backend,out,binding,seed,cfg):
    out=Path(out);items=[]
    # Evaluation uses common random numbers across policies; training RNG is
    # restored on exit. It never supplies cached answers to the training rollout.
    with preserved_rng():
        for row in rows:
            g=evaluate_task(row,out,binding,seed,lambda r,s:generate_eight(model,tokenizer,r,s,cfg),backend)
            j=read_json(out/'judgements'/(row['task_id']+'.json'))
            count=sum(r['status']=='pass' for r in j['results'])
            items.append({'task_id':row['task_id'],'passed':count,'samples':8})
    result={'tasks':items,'fully_passed':sum(x['passed'] for x in items),'candidates':8*len(items),
            'candidate_accuracy':sum(x['passed'] for x in items)/(8*len(items)),
            'zero_of_eight':sum(x['passed']==0 for x in items),'eight_of_eight':sum(x['passed']==8 for x in items),'seed':seed}
    write_json(out/'metrics.json',result);return result

def fit_assessment(baseline,curve,confirmation_base,confirmation_final):
    tail=curve[-3:]
    deltas=[x['sampled']['candidate_accuracy']-baseline['candidate_accuracy'] for x in tail]
    confirmation_delta=confirmation_final['candidate_accuracy']-confirmation_base['candidate_accuracy']
    return {'stable_fit_demonstrated':len(tail)==3 and all(d>=.10 for d in deltas) and confirmation_delta>=.10,
            'last_three_accuracy_deltas':deltas,'independent_seed_delta':confirmation_delta,
            'criterion':'Last three predeclared checkpoints each >=10 percentage points above SFT; independent-seed final comparison also >=10 points.',
            'scope':'Same sixteen training tasks and tests only. This is a fit diagnostic, not held-out or generalization performance.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'grpo/configs/fit16.json')
    p.add_argument('--resume-from-checkpoint',type=Path);options(p);args=p.parse_args()
    if args.data_version!='v4':p.error('Fit diagnostic requires the frozen v4 training pool')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume_from_checkpoint:raise FileExistsError('Use a new fit diagnostic directory or explicitly resume its complete checkpoint')
    env=environment();cfg=load_config(args.config);splits,data=load_data('v4');lookup={r['task_id']:r for r in splits['train']}
    model_info=merged_identity(args.model)
    profile=read_json(ROOT/'reports/experiments/grpo-train-profile-20261204/combined/metrics.json')
    if profile['identity']['model']!=model_info:raise ValueError('Difficulty profile uses a different SFT model')
    backend=create_backend(args)
    identity={'model':model_info,'data':data,'config':cfg,'judge':backend.identity,'code':source_hashes(),
              'candidate_order':candidate_ids(profile,splits['train']),'calibration_seed':42,'evaluation_seed':1001,'confirmation_seed':2003,
              'reward':'binary','epochs':8,'evaluation_steps':[32,64,96,128],'selection_limit':32,
              'success_criterion':'Last three evaluations and independent final seed each improve full-pass candidate accuracy by >=0.10'}
    binding=fingerprint(identity);resume_step=0
    if args.resume_from_checkpoint:
        checkpoint=args.resume_from_checkpoint.resolve()
        if checkpoint.parent!=out or read_json(out/'run.json')['fingerprint']!=binding:raise ValueError('Resume identity/path differs')
        resume_step=verify_checkpoint(checkpoint,binding);rollback_journals(out,resume_step)
    else:write_json(out/'run.json',{'identity':identity,'fingerprint':binding,'environment':env})
    model,tokenizer=load_model(args.model,cfg['dtype'],require_merge=False)
    selected=[];screened=[]
    if args.resume_from_checkpoint:
        prior_selection=read_json(out/'selection.json')
        selected=[lookup[t] for t in prior_selection['task_ids']];screened=prior_selection['screened']
        if prior_selection['run_fingerprint']!=binding or prior_selection['records_sha256']!=fingerprint(selected):raise ValueError('Frozen sixteen-task selection changed')
    else:
        for task in identity['candidate_order'][:32]:
            row=lookup[task]
            score=evaluate_samples(model,tokenizer,[row],backend,out/'calibration',fingerprint({'run':binding,'phase':'calibration'}),42,cfg)
            k=score['fully_passed'];screened.append({'task_id':task,'passed':k})
            if 1<=k<=7:selected.append(row)
            if len(selected)==16:break
    if len(selected)!=16:raise RuntimeError('Could not freshly confirm sixteen mixed-success tasks within the frozen screening budget')
    selection={'task_ids':[r['task_id'] for r in selected],'screened':screened,'each_selected_has_correct_and_incorrect':True,
               'records_sha256':fingerprint(selected),'run_fingerprint':binding}
    write_json(out/'selection.json',selection)
    base=(read_json(out/'evaluation/step-000000/metrics.json') if args.resume_from_checkpoint else
          evaluate_samples(model,tokenizer,selected,backend,out/'evaluation/step-000000',fingerprint({'run':binding,'step':0}),1001,cfg))
    # The independent seed is frozen now but never used for selection or training.
    confirm_base=(read_json(out/'confirmation/sft/metrics.json') if args.resume_from_checkpoint else
                  evaluate_samples(model,tokenizer,selected,backend,out/'confirmation/sft',fingerprint({'run':binding,'phase':'confirmation-sft'}),2003,cfg))
    from grpo.train import ExecutionReward,training_arguments,lora_configuration,make_monitor
    from grpo.evaluate import evaluate_model
    from transformers import TrainerCallback,set_seed
    from datasets import Dataset
    from trl import GRPOTrainer
    import torch
    set_seed(cfg['seed']);model.config.use_cache=False
    reward=ExecutionReward(selected,backend,'binary',8,out,tokenizer.eos_token_id)
    guard=make_monitor(tokenizer,selected[:1],backend,out,cfg,mock=True)
    curve=[x for x in read_json(out/'curve.json')['checkpoints'] if x['step']<=resume_step] if args.resume_from_checkpoint and (out/'curve.json').exists() else []
    prior_groups=0
    if args.resume_from_checkpoint:
        for line in (out/'groups.jsonl').read_text(encoding='utf8').splitlines():
            g=json.loads(line);reward.groups+=1;reward.nonzero_groups+=not g['zero_variance'];reward.unique_tasks.add(g['task_id'])
        reward.rollouts=sum(1 for _ in (out/'rollouts.jsonl').open(encoding='utf8'));prior_groups=reward.groups
    class FitMonitor(TrainerCallback):
        def on_train_begin(self,args,state,control,model=None,**kwargs):
            if state.global_step and state.global_step%32==0 and not any(x['step']==state.global_step for x in curve):
                self.on_save(args,state,control,model=model)
        def on_save(self,args,state,control,model=None,**kwargs):
            cp=out/f'checkpoint-{state.global_step}';verify_checkpoint(cp,binding)
            from grpo.common import digest
            policy_sha=digest(cp/'adapter_model.safetensors')
            write_json(out/'policies'/f'step-{state.global_step:06d}.json',{'step':state.global_step,'adapter_sha256':policy_sha})
            if state.global_step%32:return
            result=evaluate_samples(model,tokenizer,selected,backend,out/'evaluation'/f'step-{state.global_step:06d}',
                                    fingerprint({'run':binding,'step':state.global_step,'adapter_sha256':policy_sha}),1001,cfg)
            curve.append({'step':state.global_step,'round':state.global_step//16,'adapter_sha256':policy_sha,'sampled':result})
            write_json(out/'curve.json',{'baseline':base,'checkpoints':curve})
            print({'fit_checkpoint':state.global_step,'full_pass_accuracy':result['candidate_accuracy'],'baseline':base['candidate_accuracy']},flush=True)
    trainer=reliable_trainer_class(GRPOTrainer)(model=model,args=training_arguments(cfg,out),reward_funcs=reward,
        train_dataset=Dataset.from_list(training_schedule(selected)),processing_class=tokenizer,
        peft_config=lora_configuration(cfg),callbacks=[guard,FitMonitor()])
    if trainer.ref_model is not None:raise RuntimeError('Unexpected GRPO reference model')
    started=time.monotonic();result=trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint.resolve()) if args.resume_from_checkpoint else None)
    trainer.save_model(out/'adapter');tokenizer.save_pretrained(out/'adapter');trainer.save_state()
    final_confirm=evaluate_samples(trainer.model,tokenizer,selected,backend,out/'confirmation/final',
                                  fingerprint({'run':binding,'phase':'confirmation-final'}),2003,cfg)
    assessment=fit_assessment(base,curve,confirm_base,final_confirm)
    write_json(out/'assessment.json',assessment)
    groups=[json.loads(x) for x in (out/'groups.jsonl').read_text().splitlines()]
    rollouts=[json.loads(x) for x in (out/'rollouts.jsonl').read_text().splitlines()]
    rounds=[]
    for epoch in range(8):
        gs=[g for g in groups if epoch*16<=g['optimizer_step_before_update']<(epoch+1)*16]
        rs=[r for r in rollouts if epoch*16<=r['optimizer_step_before_update']<(epoch+1)*16]
        if len(gs)!=16 or len({g['task_id'] for g in gs})!=16 or len(rs)!=128:raise RuntimeError('Round did not generate one new eight-candidate group per training task')
        rounds.append({'round':epoch+1,'tasks':16,'candidates':128,'passed':sum(r['judgement']['status']=='pass' for r in rs),
                       'nonzero_groups':sum(not g['zero_variance'] for g in gs)})
    changed=guard.updated or (prior_groups>0 and any(torch.count_nonzero(p).item()>0 for n,p in trainer.model.named_parameters() if 'lora_B' in n))
    metrics={**result.metrics,'optimizer_steps':trainer.state.global_step,'training_rounds':rounds,'unique_tasks':len(reward.unique_tasks),
             'rollouts':reward.rollouts,'adapter_parameters_changed':changed,'segment_adapter_parameters_changed':guard.updated,'frozen_sft_reference_unchanged':guard.reference_unchanged,
             'wall_seconds':time.monotonic()-started,'assessment':assessment}
    if not changed or not guard.reference_unchanged:raise RuntimeError('Fit diagnostic failed weight/reference checks')
    write_json(out/'metrics.json',metrics);print(metrics,flush=True)

if __name__=='__main__':main()
