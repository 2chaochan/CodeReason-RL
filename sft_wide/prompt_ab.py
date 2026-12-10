"""Frozen inference-only prompt A/B: same signatures, add one public assertion."""
import argparse,json
from pathlib import Path
from sft_wide.train import read,write,digest,fingerprint

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-label',choices=('base','old_sft'),required=True)
 for key in ('protocol','public','output'):p.add_argument('--'+key,type=Path,required=True)
 a=p.parse_args();protocol=read(a.protocol);rows=[json.loads(x) for x in a.public.read_text(encoding='utf8').splitlines()]
 if len(rows)!=461 or fingerprint(rows)!=protocol['public_sha256']:raise ValueError('Changed input prompts')
 if any(set(r)!={'task_id','split','prompts'} for r in rows):raise ValueError('Unexpected task fields')
 selected=protocol['models'][a.model_label];path=Path(selected['path'])
 for name,h in selected['weights'].items():
  if digest(path/name)!=h:raise ValueError('Changed weights')
 import torch
 from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig,set_seed
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Expose one GPU per process')
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.pad_token=tok.eos_token;tok.padding_side='left'
 for r in rows:
  for arm in ('current','assert1'):
   if len(tok.encode(r['prompts'][a.model_label][arm],add_special_tokens=False))>protocol['decoding']['max_prompt_tokens']:raise ValueError('Prompt over budget; do not truncate')
 model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0');model.eval()
 cfg=protocol['decoding']
 for arm in ('current','assert1'):
  out=a.output/arm;identity={'protocol_sha256':digest(a.protocol),'generator_sha256':digest(__file__),'model':a.model_label,'arm':arm,'weights':selected}
  if (out/'run.json').exists() and read(out/'run.json')!=identity:raise ValueError('Changed run identity')
  write(out/'run.json',identity)
  for row in rows:
   target=out/(row['task_id']+'.json');prompt=row['prompts'][a.model_label][arm]
   if target.exists():
    g=read(target)
    if len(g['candidates'])!=33 or g['prompt_sha256']!=fingerprint(prompt) or g['candidates_sha256']!=fingerprint(g['candidates']):raise ValueError('Bad cache')
    continue
   inputs=tok(prompt,add_special_tokens=False,return_tensors='pt').to('cuda:0');cs=[]
   for block in range(-1,4):
    seed=int(fingerprint({'seed':cfg['seed'],'task_id':row['task_id'],'block':block})[:8],16)%(2**31);set_seed(seed)
    kwargs=dict(do_sample=block>=0,num_return_sequences=8 if block>=0 else 1,max_new_tokens=cfg['max_new_tokens'],repetition_penalty=1.,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,stop_strings=cfg['stop_strings'])
    if block>=0:kwargs.update(temperature=cfg['temperature'],top_p=cfg['top_p'],top_k=0)
    with torch.inference_mode():batch=model.generate(**inputs,generation_config=GenerationConfig(**kwargs),tokenizer=tok)[:,inputs.input_ids.shape[1]:].tolist()
    for i,ids in enumerate(batch):
     if tok.eos_token_id in ids:ids=ids[:ids.index(tok.eos_token_id)+1]
     raw=tok.decode(ids,skip_special_tokens=True);positions=[raw.find(s) for s in cfg['stop_strings'] if s in raw];cut=min(positions) if positions else None
     cs.append({'kind':'greedy' if block<0 else 'sampled','sample_index':None if block<0 else block*8+i,'completion':raw[:cut] if cut is not None else raw,'raw_completion':raw,'generated_tokens':len(ids),'truncated':cut is None and (not ids or ids[-1]!=tok.eos_token_id),'stopped_by_string':cut is not None})
   write(target,{'task_id':row['task_id'],'split':row['split'],'prompt_sha256':fingerprint(prompt),'candidates':cs,'candidates_sha256':fingerprint(cs)})
   print('GENERATED',a.model_label,arm,row['task_id'],flush=True)
  write(out/'complete.json',{'tasks':461,'samples':32,'updates':0})
if __name__=='__main__':main()
