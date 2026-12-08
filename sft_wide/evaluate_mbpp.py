"""Generate blinded MBPP training candidates from a frozen Base or SFT model."""
import argparse,json
from pathlib import Path
from sft_wide.train import digest,read,write,fingerprint,REVISION

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','protocol','prompts','output'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--adapter',type=Path)
    a=p.parse_args();protocol=read(a.protocol);selected=protocol['model']
    if read(a.model/'download_manifest.json')!={'repo':'Qwen/Qwen3-4B-Base','revision':REVISION}:raise ValueError('Wrong Base snapshot')
    if selected.get('kind')=='base':
        if a.adapter is not None or 'adapter_sha256' in selected:raise ValueError('Base evaluation must not load an adapter')
    else:
        if a.adapter is None:raise ValueError('SFT evaluation requires its frozen adapter')
        if digest(a.adapter/'adapter_model.safetensors')!=selected['adapter_sha256']:raise ValueError('Wrong preselected adapter')
        if digest(a.adapter/'adapter_config.json')!=selected['adapter_config_sha256']:raise ValueError('Adapter config changed')
    for name,expected in selected['base_weights'].items():
        if digest(a.model/name)!=expected:raise ValueError('Base weights changed')
    rows=[json.loads(x) for x in a.prompts.read_text(encoding='utf8').splitlines()]
    if len(rows)!=374 or any(set(r)!={'task_id','prompt'} for r in rows) or fingerprint(rows)!=protocol['prompts_sha256']:raise ValueError('Changed/unblinded prompts')
    identity={'protocol_sha256':digest(a.protocol),'model':selected,'prompts_sha256':fingerprint(rows)}
    if (a.output/'run.json').exists() and read(a.output/'run.json')!=identity:raise ValueError('Changed generation identity')
    write(a.output/'run.json',identity)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed,GenerationConfig
    from peft import PeftModel
    set_seed(protocol['decoding']['seed'])
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Select one GPU')
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True);tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0')
    if a.adapter is not None:model=PeftModel.from_pretrained(model,a.adapter,local_files_only=True,is_trainable=False)
    model.eval()
    for row in rows:
        path=a.output/(row['task_id']+'.json')
        if path.exists():
            if read(path)['prompt_sha256']!=fingerprint(row['prompt']):raise ValueError('Cached prompt mismatch')
            continue
        inputs=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt').to('cuda:0')
        if inputs.input_ids.shape[1]>protocol['decoding']['max_prompt_tokens']:raise ValueError('Prompt over length')
        seed=int(fingerprint({'seed':42,'task_id':row['task_id']})[:8],16)%(2**31)
        set_seed(seed)
        cfg=protocol['decoding']
        gc=GenerationConfig(do_sample=True,num_return_sequences=8,temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=0,max_new_tokens=cfg['max_new_tokens'],repetition_penalty=1.,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        with torch.inference_mode():
            batch=model.generate(**inputs,generation_config=gc)[:,inputs.input_ids.shape[1]:].tolist()
        cs=[]
        for i,ids in enumerate(batch):
            if tokenizer.eos_token_id in ids:ids=ids[:ids.index(tokenizer.eos_token_id)+1]
            cs.append({'kind':'sampled','sample_index':i,'completion':tokenizer.decode(ids,skip_special_tokens=True),'generated_tokens':len(ids),'truncated':not ids or ids[-1]!=tokenizer.eos_token_id})
        write(path,{'task_id':row['task_id'],'prompt_sha256':fingerprint(row['prompt']),'task_seed':seed,'candidates':cs,'candidates_sha256':fingerprint(cs)})
        print('GENERATED',row['task_id'],flush=True)
    write(a.output/'complete.json',{'tasks':374,'updates':0})

if __name__=='__main__':main()
