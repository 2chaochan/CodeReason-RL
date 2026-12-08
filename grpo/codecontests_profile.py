"""Generation-only frozen-SFT profile; executable judging remains in desktop Docker."""
import argparse,json,time
from pathlib import Path
from grpo.common import load_model,merged_identity,write_json,fingerprint

def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[json.loads(x) for x in a.tasks.read_text(encoding='utf8').splitlines()];out=a.output;out.mkdir(parents=True,exist_ok=True)
    import torch
    from transformers import set_seed
    model,tokenizer=load_model(a.model,'bf16',require_merge=False);model.eval()
    write_json(out/'run.json',{'model':merged_identity(a.model),'tasks_sha256':fingerprint(rows),'temperature':.8,'top_p':.95,'top_k':0,'max_prompt_tokens':4096,'max_new_tokens':1024,'samples':8,'updates':0})
    for row in rows:
        target=out/(row['task_id']+'.json')
        if target.exists():continue
        start=time.monotonic();inputs=tokenizer(row['prompt'],add_special_tokens=False,return_tensors='pt').to(model.device)
        if inputs.input_ids.shape[1]>4096:
            write_json(target,{'task_id':row['task_id'],'error':'prompt_exceeds_4096','prompt_tokens':inputs.input_ids.shape[1]});continue
        candidates=[]
        for kind,n in [('greedy',1),('sample',8)]:
            set_seed(int(fingerprint({'task':row['task_id'],'seed':20261208,'kind':kind})[:8],16))
            with torch.inference_mode():
                ids=model.generate(**inputs,do_sample=kind=='sample',num_return_sequences=n,temperature=.8 if kind=='sample' else 1.,top_p=.95 if kind=='sample' else 1.,top_k=0,
                  max_new_tokens=1024,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            for tokens in ids[:,inputs.input_ids.shape[1]:].tolist():
                if tokenizer.eos_token_id in tokens:tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
                candidates.append({'kind':kind,'completion':tokenizer.decode(tokens,skip_special_tokens=True),'tokens':len(tokens),'truncated':not tokens or tokens[-1]!=tokenizer.eos_token_id})
        write_json(target,{'task_id':row['task_id'],'prompt_tokens':inputs.input_ids.shape[1],'candidates':candidates,'generation_seconds':time.monotonic()-start})
        print(row['task_id'],flush=True)
    write_json(out/'generation-complete.json',{'tasks':len(rows),'finished_at':time.time()})
if __name__=='__main__':main()
