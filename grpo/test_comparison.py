"""Blinded greedy generation only; prompts contain no tests or reference solutions."""
import argparse,json
from pathlib import Path
from grpo.common import read_json,write_json,fingerprint,digest,load_model,merged_identity,check_lengths

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--adapter',type=Path)
    p.add_argument('--label',choices=('sft','grpo'),required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--prompts',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    protocol=read_json(a.protocol);expected=protocol['models'][a.label]
    if merged_identity(a.model)!=expected['merged_sft']:raise ValueError('Wrong SFT base')
    if (a.label=='grpo')!=(a.adapter is not None):raise ValueError('Adapter/model label mismatch')
    if a.adapter and digest(a.adapter/'adapter_model.safetensors')!=expected['adapter_sha256']:raise ValueError('Wrong preselected GRPO weights')
    rows=[json.loads(x) for x in a.prompts.read_text(encoding='utf8').splitlines()]
    if any(set(r)!= {'task_id','prompt'} for r in rows) or len(rows)!=500:raise ValueError('Unblinded or incomplete prompts')
    ident={'protocol_sha256':digest(a.protocol),'prompts_sha256':fingerprint(rows),'label':a.label,'model':expected}
    out=a.output
    if (out/'run.json').exists():
        if read_json(out/'run.json')!=ident:raise ValueError('Changed evaluation identity')
    else:write_json(out/'run.json',ident)
    pending=[r for r in rows if not (out/(r['task_id']+'.json')).exists()]
    if pending:
        import torch
        from transformers import set_seed
        set_seed(protocol['decoding']['seed']);model,tokenizer=load_model(a.model,'bf16',a.adapter,require_merge=False);model.eval()
        check_lengths(rows,tokenizer,protocol['decoding']['max_prompt_tokens'])
    for row in rows:
        target=out/(row['task_id']+'.json')
        if target.exists():
            old=read_json(target)
            if old['prompt_sha256']!=fingerprint(row['prompt']):raise ValueError('Changed cached prompt')
            continue
        inputs=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt').to(model.device)
        with torch.inference_mode():ids=model.generate(**inputs,do_sample=False,max_new_tokens=protocol['decoding']['max_new_tokens'],use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)[0,inputs.input_ids.shape[1]:].tolist()
        write_json(target,{'task_id':row['task_id'],'prompt_sha256':fingerprint(row['prompt']),'completion':tokenizer.decode(ids,skip_special_tokens=True),'generated_tokens':len(ids),'truncated':not ids or ids[-1]!=tokenizer.eos_token_id})
        print('GENERATED',a.label,row['task_id'],flush=True)
    write_json(out/'complete.json',{'tasks':len(rows),'label':a.label,'updates':0})
if __name__=='__main__':main()
