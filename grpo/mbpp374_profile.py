"""Generate only missing eight-sample SFT profiles; no gradient updates."""
import argparse,json
from pathlib import Path
from grpo.common import load_model,merged_identity,write_json,read_json,fingerprint,load_config,ROOT,check_lengths
from grpo.fit16 import generate_eight
from grpo.sample_diagnostic import task_seed

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tasks',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[json.loads(x) for x in a.tasks.read_text(encoding='utf8').splitlines()];out=a.output
    cfg=load_config(ROOT/'grpo/configs/default.json');identity={'model':merged_identity(a.model),'public_tasks':fingerprint(rows),'samples':8,'seed':42,'config':cfg}
    if (out/'run.json').exists():
        if read_json(out/'run.json')!=identity:raise ValueError('Changed profile identity')
    else:write_json(out/'run.json',identity)
    pending=[r for r in rows if not (out/(r['task_id']+'.json')).exists()]
    if pending:
        model,tokenizer=load_model(a.model,cfg['dtype'],require_merge=False);check_lengths(rows,tokenizer,cfg['max_prompt_tokens'])
    for r in rows:
        target=out/(r['task_id']+'.json')
        if target.exists():
            g=read_json(target)
            if g['prompt_sha256']!=fingerprint(r['prompt']) or g['candidates_sha256']!=fingerprint(g['candidates']):raise ValueError('Corrupt profile')
            continue
        cs=generate_eight(model,tokenizer,r,task_seed(42,r['task_id']),cfg)
        write_json(target,{'task_id':r['task_id'],'prompt_sha256':fingerprint(r['prompt']),'candidates':cs,'candidates_sha256':fingerprint(cs)})
        print('GENERATED',r['task_id'],flush=True)
    write_json(out/'complete.json',{'tasks':len(rows),'updates':0})
if __name__=='__main__':main()
