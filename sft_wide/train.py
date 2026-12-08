"""Independent BF16 LoRA SFT experiment for recovered broad CodeAlpaca data."""
import argparse,hashlib,json,math,subprocess,time
from pathlib import Path
from importlib.metadata import version
from sft.data_utils import CompletionCollator,encode_rows,PROMPT_VERSION

REVISION='906bfd4b4dc7f14ee4320094d8b41684abff8539'
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n');tmp.replace(path)
def fingerprint(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-path',required=True,type=Path);p.add_argument('--dataset-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    p.add_argument('--preflight',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--resume-from-checkpoint',type=Path);a=p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,Trainer,TrainingArguments,TrainerCallback,set_seed
    from peft import LoraConfig,get_peft_model
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Select one GPU via CUDA_VISIBLE_DEVICES')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 not available')
    cfg=read(a.config);manifest=read(a.dataset_dir/'manifest.json');download=read(a.model_path/'download_manifest.json')
    if download!={'repo':'Qwen/Qwen3-4B-Base','revision':REVISION}:raise ValueError('Wrong original Base snapshot; do not start from merged old SFT')
    binding=manifest['binding']
    if not manifest['ready']:raise ValueError('Unfrozen dataset')
    # The preparer uses the shared JSON fingerprint convention (default separators).
    if fingerprint(binding)!=manifest['fingerprint']:raise ValueError('Dataset binding changed')
    rows={}
    for split in ('train','validation'):
        path=a.dataset_dir/(split+'.jsonl');expected=binding['artifacts'][split]
        if digest(path)!=expected['sha256']:raise ValueError('Dataset hash mismatch')
        rows[split]=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
        if len(rows[split])!=expected['rows'] or any(set(r)!= {'instruction','input','output'} for r in rows[split]):raise ValueError('Data schema/count changed')
    tokenizer=AutoTokenizer.from_pretrained(a.model_path,local_files_only=True,trust_remote_code=False);tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side='right'
    datasets={};lengths={}
    for split,rs in rows.items():datasets[split],lengths[split]=encode_rows(rs,tokenizer,cfg['max_length'])
    write(a.output_dir/'length-report.json',lengths)
    if any(x['excluded'] for x in lengths.values()):raise RuntimeError('Overlength records: raise configured length explicitly; never silently drop')
    if a.preflight:print(json.dumps(lengths),flush=True);return
    out=a.output_dir
    allowed={'length-report.json'}
    if not a.resume_from_checkpoint and any(p.name not in allowed for p in out.iterdir()):raise ValueError('Use an empty output directory')
    sources={str(Path(__file__).name):digest(__file__),'data_utils.py':digest(Path(__import__('sft.data_utils',fromlist=['x']).__file__))}
    identity={'config':cfg,'dataset':manifest,'base':{**download,'weights':{p.name:digest(p) for p in a.model_path.glob('*.safetensors')}},
      'smoke':a.smoke,'prompt_version':PROMPT_VERSION,'sources':sources,'precision':'BF16 LoRA; original3K baseline used NF4/FP16 QLoRA, so not a pure data-only causal comparison'}
    bind=fingerprint(identity)
    required=('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json')
    if a.resume_from_checkpoint:
        previous=read(out/'run.json');cp=a.resume_from_checkpoint.resolve();receipt=read(cp/'complete.json')
        if previous['fingerprint']!=bind or cp.parent!=out.resolve() or receipt['fingerprint']!=bind:raise ValueError('Foreign checkpoint')
        for name,h in receipt['files'].items():
            if digest(cp/name)!=h:raise ValueError('Damaged complete checkpoint')
        if set(receipt['files'])!=set(required):raise ValueError('Incomplete checkpoint')
    write(out/'run.json',{'identity':identity,'fingerprint':bind,'environment':{n:version(n) for n in ('torch','transformers','peft','accelerate','tokenizers','safetensors')}})
    (out/'requirements.actual.txt').write_text(subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True),encoding='utf8')
    if a.smoke:datasets={k:v[:64 if k=='train' else 16] for k,v in datasets.items()}
    set_seed(cfg['seed'])
    model=AutoModelForCausalLM.from_pretrained(a.model_path,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=cfg['lora_r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
      target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],bias='none',task_type='CAUSAL_LM'))
    model.enable_input_require_grads();model.print_trainable_parameters()
    if any(p.requires_grad and 'lora_' not in n for n,p in model.named_parameters()):raise RuntimeError('Unexpected trainable base weights')
    class Monitor(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            if any(not math.isfinite(x) for x in (logs or {}).values() if isinstance(x,(int,float))):raise RuntimeError('Nonfinite SFT metric')
        def on_step_end(self,args,state,control,model=None,**kwargs):
            if not (out/'update-confirmed.json').exists() and state.global_step>=2:
                updated=any(torch.count_nonzero(p.detach()).item()>0 for n,p in model.named_parameters() if 'lora_B' in n)
                if updated:write(out/'update-confirmed.json',{'global_step':state.global_step,'lora_parameters_changed':True})
                elif state.global_step>=3:raise RuntimeError('LoRA did not update')
        def on_evaluate(self,args,state,control,metrics=None,**kwargs):
            write(out/'loss-history.json',state.log_history)
            try:
                import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(8,4))
                for key,label in [('loss','train'),('eval_loss','validation')]:
                    points=[r for r in state.log_history if key in r];ax.plot([r['step'] for r in points],[r[key] for r in points],label=label)
                ax.set(xlabel='Optimizer step',ylabel='Completion-only loss');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'loss-curves.png',dpi=150);plt.close(fig)
            except ImportError:raise RuntimeError('Install matplotlib before training')
    class CompleteTrainer(Trainer):
        def _save_checkpoint(self,model,trial):
            result=super()._save_checkpoint(model,trial)
            path=Path(self.args.output_dir)/f'checkpoint-{self.state.global_step}'
            write(path/'complete.json',{'fingerprint':bind,'step':self.state.global_step,'files':{n:digest(path/n) for n in required}})
            return result
    interval=3 if a.smoke else cfg['eval_steps']
    args=TrainingArguments(output_dir=str(out),num_train_epochs=cfg['epochs'],max_steps=3 if a.smoke else -1,
      per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=1 if a.smoke else cfg['gradient_accumulation_steps'],
      learning_rate=cfg['learning_rate'],lr_scheduler_type='cosine',warmup_ratio=.03,bf16=True,fp16=False,tf32=False,
      gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},optim='adamw_torch',logging_steps=1 if a.smoke else 10,logging_first_step=True,
      eval_strategy='steps',eval_steps=interval,save_strategy='steps',save_steps=interval,save_total_limit=3,save_only_model=False,
      load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,prediction_loss_only=True,
      label_names=['labels'],report_to='none',seed=cfg['seed'],data_seed=cfg['seed'],remove_unused_columns=False,dataloader_num_workers=0)
    trainer=CompleteTrainer(model=model,args=args,train_dataset=datasets['train'],eval_dataset=datasets['validation'],processing_class=tokenizer,data_collator=CompletionCollator(tokenizer),callbacks=[Monitor()])
    torch.cuda.reset_peak_memory_stats();started=time.monotonic();result=trainer.train(resume_from_checkpoint=str(a.resume_from_checkpoint) if a.resume_from_checkpoint else None)
    if not (out/'update-confirmed.json').exists():raise RuntimeError('Missing update proof')
    trainer.save_model(out/'adapter');tokenizer.save_pretrained(out/'adapter');trainer.save_state()
    metrics={**result.metrics,**trainer.evaluate(),'steps':trainer.state.global_step,'adapter_parameters_changed':True,'best_checkpoint':trainer.state.best_model_checkpoint,
      'best_validation_loss':trainer.state.best_metric,'wall_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'adapter_sha256':digest(out/'adapter/adapter_model.safetensors')}
    write(out/'metrics.json',metrics);print(json.dumps(metrics),flush=True)
if __name__=='__main__':main()
