"""Frozen fit64 or full middle-pool training with paired epoch curves."""
import argparse,json
from pathlib import Path
from grpo.common import (ROOT,read_json,write_json,fingerprint,load_data,load_config,merged_identity,
                         environment,source_hashes,load_model,training_schedule,digest)
from grpo.fit16 import candidate_ids
from grpo.backend import options,create_backend
from grpo.recovery import reliable_trainer_class,verify_checkpoint,rollback_journals,preserved_rng

def select64(profile,rows):
    ids=candidate_ids(profile,rows)[:64]
    if len(ids)!=64 or len(set(ids))!=64:raise ValueError('Expected 64 independent mixed-success training tasks')
    return ids

def paired_evaluation(model,tokenizer,training,validation,backend,out,step,cfg):
    from grpo.evaluate import evaluate_model
    folder=Path(out)/'evaluation'/f'step-{step:06d}';results={}
    with preserved_rng():
        for label,rows in (('train',training),('validation',validation)):
            existing=folder/label/'metrics.json'
            if existing.exists():results[label]=read_json(existing);continue
            n=0
            while (folder/label/f'attempt-{n}').exists():n+=1
            result=evaluate_model(model,tokenizer,rows,backend,folder/label/f'attempt-{n}',cfg['max_completion_length'])
            write_json(existing,result);results[label]=result
    return {'step':step,'epoch':step//len(training),**results}

def draw_curves(out,baseline,curve):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    points=[baseline]+curve
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key,title in zip(axes,('train','validation'),(f"Training fit ({baseline['train']['rows']} fixed tasks)",f"Generalization ({baseline['validation']['rows']} validation tasks)")):
        xs=[p['epoch'] for p in points];ys=[100*p[key]['pass_at_1'] for p in points]
        ax.plot(xs,ys,'o-',linewidth=2);ax.axhline(ys[0],linestyle='--',color='gray',label='SFT baseline')
        ax.set(xlabel='Epoch',ylabel='Greedy full-test pass (%)',ylim=(0,105),xticks=list(range(9)),title=title)
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(Path(out)/'training-generalization-curves.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--resume-from-checkpoint',type=Path);p.add_argument('--continue-preparation',action='store_true')
    options(p);a=p.parse_args()
    if a.data_version not in ('v4','v5'):p.error('Requires v4 fit64 or v5 full middle pool')
    out=a.output.resolve();env=environment();cfg=load_config(ROOT/'grpo/configs/fit64.json');splits,data=load_data(a.data_version)
    profile_path=ROOT/('reports/experiments/grpo-train-profile-20261204/combined/metrics.json' if a.data_version=='v4' else 'data/processed/MBPP374-Middle/profile.json')
    profile=read_json(profile_path);mi=merged_identity(a.model)
    if (profile['identity']['model'] if a.data_version=='v4' else profile['model'])!=mi:raise ValueError('Mixed-success profile uses another SFT')
    ids=select64(profile,splits['train']) if a.data_version=='v4' else [r['task_id'] for r in splits['train']]
    lookup={r['task_id']:r for r in splits['train']};rows=[lookup[t] for t in ids];n=len(rows)
    if not n:raise ValueError('Empty training set')
    cfg.update(max_steps=n*8,pilot_steps=n*8,eval_steps=n)
    # Profile tests and current training tests must be identical for selection evidence.
    from grpo.profile_train import load_pool
    parents={r['task_id']:r for r in load_pool()[0]}
    if a.data_version=='v4' and any(any(lookup[t][k]!=parents[t][k] for k in ('prompt','tests','reference_code')) for t in ids):raise ValueError('Selection tests changed')
    backend=create_backend(a)
    ident={'model':mi,'data':data,'task_ids':ids,'selection_profile_sha256':digest(profile_path),
           'config':cfg,'reward':'binary','epochs':8,'evaluation':f'Greedy on fixed {n} train and fixed validation at epoch0..8',
           'judge':backend.identity,'code':source_hashes()};binding=fingerprint(ident);resume_step=0
    if out.exists() and any(out.iterdir()):
        if not (a.resume_from_checkpoint or a.continue_preparation) or read_json(out/'run.json')['fingerprint']!=binding:raise ValueError('Existing run requires identical explicit recovery')
        if a.resume_from_checkpoint:
            cp=a.resume_from_checkpoint.resolve()
            if cp.parent!=out:raise ValueError('Checkpoint path differs')
            resume_step=verify_checkpoint(cp,binding);rollback_journals(out,resume_step)
        elif (out/'groups.jsonl').exists():raise ValueError('Training has started; resume a full checkpoint')
    else:write_json(out/'run.json',{'identity':ident,'fingerprint':binding,'environment':env})
    write_json(out/'selection.json',{'task_ids':ids,'records_sha256':fingerprint(rows),'count':n,'source':'stationary SFT eight-candidate mixed-success profile; no validation selection'})
    model,tokenizer=load_model(a.model,cfg['dtype'],require_merge=False)
    baseline=(read_json(out/'baseline.json') if (out/'baseline.json').exists() else paired_evaluation(model,tokenizer,rows,splits['validation'],backend,out,0,cfg))
    write_json(out/'baseline.json',baseline)
    curve=[x for x in read_json(out/'curve.json')['checkpoints'] if x['step']<=resume_step] if (out/'curve.json').exists() else []
    draw_curves(out,baseline,curve)
    from transformers import TrainerCallback,set_seed
    from datasets import Dataset
    from trl import GRPOTrainer
    from grpo.train import ExecutionReward,training_arguments,lora_configuration,make_monitor
    import torch
    set_seed(cfg['seed']);model.config.use_cache=False
    reward=ExecutionReward(rows,backend,'binary',8,out,tokenizer.eos_token_id);prior_groups=0
    if a.resume_from_checkpoint:
        for line in (out/'groups.jsonl').read_text(encoding='utf8').splitlines():
            g=json.loads(line);reward.groups+=1;reward.nonzero_groups+=not g['zero_variance'];reward.unique_tasks.add(g['task_id'])
        reward.rollouts=sum(1 for _ in (out/'rollouts.jsonl').open(encoding='utf8'));prior_groups=reward.groups
    guard=make_monitor(tokenizer,rows[:1],backend,out,cfg,mock=True)
    class EpochMonitor(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step%n==0:control.should_save=True
        def on_train_begin(self,args,state,control,model=None,**kwargs):
            if state.global_step and state.global_step%n==0 and not any(x['step']==state.global_step for x in curve):self.on_save(args,state,control,model=model)
        def on_save(self,args,state,control,model=None,**kwargs):
            verify_checkpoint(out/f'checkpoint-{state.global_step}',binding)
            if state.global_step%n:return
            point=paired_evaluation(model,tokenizer,rows,splits['validation'],backend,out,state.global_step,cfg)
            if a.data_version=='v5':
                model.save_pretrained(out/'epoch-adapters'/f'epoch-{point["epoch"]}')
            curve.append(point);write_json(out/'curve.json',{'baseline':baseline,'checkpoints':curve});draw_curves(out,baseline,curve)
            if a.data_version=='v5':
                best=max([baseline]+curve,key=lambda p:p['validation']['passed'])
                write_json(out/'best.json',{'epoch':best['epoch'],'step':best['step'],'validation':best['validation'],
                    'adapter':None if best['epoch']==0 else f'epoch-adapters/epoch-{best["epoch"]}'})
            print({'epoch':point['epoch'],'train':point['train']['passed'],'validation':point['validation']['passed']},flush=True)
    trainer=reliable_trainer_class(GRPOTrainer)(model=model,args=training_arguments(cfg,out),reward_funcs=reward,train_dataset=Dataset.from_list(training_schedule(rows)),
        processing_class=tokenizer,peft_config=lora_configuration(cfg),callbacks=[guard,EpochMonitor()])
    if trainer.ref_model is not None:raise RuntimeError('Unexpected reference model')
    result=trainer.train(resume_from_checkpoint=str(a.resume_from_checkpoint.resolve()) if a.resume_from_checkpoint else None)
    trainer.save_model(out/'adapter');tokenizer.save_pretrained(out/'adapter');trainer.save_state()
    groups=[json.loads(x) for x in (out/'groups.jsonl').read_text().splitlines()];rollouts=[json.loads(x) for x in (out/'rollouts.jsonl').read_text().splitlines()]
    epochs=[]
    for epoch in range(8):
        gs=[g for g in groups if epoch*n<=g['optimizer_step_before_update']<(epoch+1)*n]
        rs=[r for r in rollouts if epoch*n<=r['optimizer_step_before_update']<(epoch+1)*n]
        if len(gs)!=n or len({g['task_id'] for g in gs})!=n or len(rs)!=8*n:raise RuntimeError('Invalid per-epoch rollout coverage')
        epochs.append({'epoch':epoch+1,'tasks':n,'candidates':8*n,'passed':sum(r['judgement']['status']=='pass' for r in rs)})
    changed=guard.updated or(prior_groups>0 and any(torch.count_nonzero(p).item()>0 for n,p in trainer.model.named_parameters() if 'lora_B' in n))
    if not changed or not guard.reference_unchanged:raise RuntimeError('Weight/reference verification failed')
    if [p['epoch'] for p in curve]!=list(range(1,9)):raise RuntimeError('Missing paired epoch evaluation')
    write_json(out/'metrics.json',{**result.metrics,'optimizer_steps':trainer.state.global_step,'epochs':epochs,'rollouts':reward.rollouts,
        'unique_tasks':len(reward.unique_tasks),'adapter_parameters_changed':changed,'frozen_sft_reference_unchanged':guard.reference_unchanged,'curve':curve})
if __name__=='__main__':main()
