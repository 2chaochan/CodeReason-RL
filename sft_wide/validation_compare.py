"""Blinded generation for a frozen model on the fixed 87-task validation set."""
import argparse
from pathlib import Path
from sft_wide.train import read,write,digest,fingerprint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label',required=True)
    for name in ('protocol','prompts','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();protocol=read(a.protocol);selected=protocol['models'][a.label]
    model_path=Path(selected['path']);adapter=Path(selected['adapter']) if selected.get('adapter') else None
    for name,h in selected['weights'].items():
        if digest(model_path/name)!=h:raise ValueError('Base weights mismatch')
    if adapter:
        for name,h in selected['adapter_files'].items():
            if digest(adapter/name)!=h:raise ValueError('Adapter mismatch')
    import json
    rows=[json.loads(x) for x in a.prompts.read_text(encoding='utf8').splitlines()]
    if len(rows)!=87 or any(set(r)!={'task_id','prompt'} for r in rows) or fingerprint(rows)!=protocol['prompts_sha256']:raise ValueError('Changed or unblinded prompts')
    identity={'protocol_sha256':digest(a.protocol),'label':a.label,'model':selected,'generator_sha256':digest(__file__)}
    if (a.output/'run.json').exists() and read(a.output/'run.json')!=identity:raise ValueError('Changed generation identity')
    write(a.output/'run.json',identity)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig,set_seed
    from peft import PeftModel
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Select one GPU')
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True);tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    if adapter:model=PeftModel.from_pretrained(model,adapter,local_files_only=True,is_trainable=False)
    model.eval();cfg=protocol['decoding']
    for row in rows:
        target=a.output/(row['task_id']+'.json')
        if target.exists():
            g=read(target)
            if g['prompt_sha256']!=fingerprint(row['prompt']) or len(g['candidates'])!=33 or g['candidates_sha256']!=fingerprint(g['candidates']):raise ValueError('Corrupt cached task')
            continue
        inputs=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt').to('cuda:0')
        if inputs.input_ids.shape[1]>cfg['max_prompt_tokens']:raise ValueError('Prompt too long')
        cs=[]
        # A separate deterministic seed for each eight-candidate block fixes resume
        # behavior and avoids allocating 32 concurrent KV caches on a 32-GiB card.
        for block in range(-1,4):
            seed=int(fingerprint({'seed':cfg['seed'],'task_id':row['task_id'],'block':block})[:8],16)%(2**31);set_seed(seed)
            kwargs=dict(do_sample=block>=0,num_return_sequences=8 if block>=0 else 1,max_new_tokens=cfg['max_new_tokens'],use_cache=True,repetition_penalty=1.,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            if block>=0:kwargs.update(temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=0)
            with torch.inference_mode():tokens=model.generate(**inputs,generation_config=GenerationConfig(**kwargs))[:,inputs.input_ids.shape[1]:].tolist()
            for i,ids in enumerate(tokens):
                if tokenizer.eos_token_id in ids:ids=ids[:ids.index(tokenizer.eos_token_id)+1]
                cs.append({'kind':'greedy' if block<0 else 'sampled','sample_index':None if block<0 else block*8+i,'completion':tokenizer.decode(ids,skip_special_tokens=True),'generated_tokens':len(ids),'truncated':not ids or ids[-1]!=tokenizer.eos_token_id})
        write(target,{'task_id':row['task_id'],'prompt_sha256':fingerprint(row['prompt']),'candidates':cs,'candidates_sha256':fingerprint(cs)})
        print('GENERATED',a.label,row['task_id'],flush=True)
    write(a.output/'complete.json',{'tasks':87,'sampled_per_task':32,'greedy_per_task':1,'updates':0})

if __name__=='__main__':main()
