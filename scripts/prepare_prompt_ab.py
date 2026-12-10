"""Prepare461-task prompt intervention without selecting on model outcomes."""
import ast,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyarrow.parquet as pq
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from scripts.prepare_mbpp_test_comparison import alpha_code
OUT=ROOT/'reports/experiments/prompt-ab-20261210'
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'protocol.json').exists():raise ValueError('Already frozen')
 val=[json.loads(x) for x in (ROOT/'reports/experiments/validation87-four-model-20261209/private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
 train=[x['record'] for x in map(json.loads,(ROOT/'data/processed/MBPP374/catalog.jsonl').read_text(encoding='utf8').splitlines())]
 tasks=val+train;assert len(tasks)==461
 blocked_code={alpha_code(t['reference_code']) for t in tasks};blocked_text={' '.join(t['text'].lower().split()) for t in tasks}
 raw=pq.read_table(ROOT/'data/raw/mbpp/full/prompt-00000-of-00001.parquet').to_pylist();examples=[]
 for r in sorted(raw,key=lambda x:x['task_id']):
  if alpha_code(r['code']) in blocked_code or ' '.join(r['text'].lower().split()) in blocked_text:continue
  fn=next(n for n in ast.parse(r['code']).body if isinstance(n,ast.FunctionDef) and any(n.name+'(' in t for t in r['test_list']))
  sig='def '+fn.name+'('+ast.unparse(fn.args)+'):'
  prompt='### Problem\n'+r['text'].strip()+'\n### Interface\n'+sig+'\n    ...\n### Example\n'+r['test_list'][0]+'\n### Answer\n'+r['code'].strip()+'\n\n'
  examples.append({'task_id':r['task_id'],'prompt':prompt,'official':r})
  if len(examples)==3:break
 assert len(examples)==3
 prefix=''.join(e['prompt'] for e in examples);public=[];private=[]
 for t in tasks:
  old=t['prompt'];assert '### Interface\n' in old and '### Answer\n' in old
  assert '\nassert ' not in old
  new=old.replace('### Answer\n','### Example\n'+t['tests'][0]+'\n### Answer\n')
  public.append({'task_id':t['task_id'],'split':t['split'],'prompts':{'base':{'current':prefix+old,'assert1':prefix+new},'old_sft':{'current':old,'assert1':new}}})
  private.append({**t,'public_test_index':0,'hidden_test_indices':[i for i in range(1,len(t['tests'])) if ast.dump(ast.parse(t['tests'][i]),include_attributes=False)!=ast.dump(ast.parse(t['tests'][0]),include_attributes=False)]})
 src=read_json(ROOT/'reports/experiments/validation87-four-model-20261209/protocol.json')
 protocol={'models':{k:src['models'][k] for k in ('base','old_sft')},'public_sha256':fingerprint(public),'private_sha256':fingerprint(private),'generator_sha256':digest(ROOT/'sft_wide/prompt_ab.py'),'examples':[{'task_id':x['task_id'],'code_sha256':fingerprint(x['official']['code'])} for x in examples],
 'decoding':{'seed':42,'temperature':.8,'top_p':.95,'max_prompt_tokens':2048,'max_new_tokens':512,'samples':32,'stop_strings':['\n### Problem','\n### Instruction','\n### Interface','\n### Input','\n### Answer']},
 'counts':{'validation':87,'train':374,'arms':4,'candidates_with_greedy':461*4*33},
 'prompt_audit':'All current targets already contain function signatures and no target asserts. New arm adds first original assert verbatim; signatures not duplicated. Base receives fixed same3 demonstrations in both arms; SFT receives none.',
 'endpoints':['Per split/model: zero-of32 sampled tasks under all frozen tests; reduction>=5 is prespecified notable. Also compute remaining-hidden-tests-only zero-of32 and public-example-only success.','Base3shot versus old SFT is a paired observed comparison, not causal proof that SFT only teaches format; uncertainty and algorithm-vs-contract caveats retained.'],
 'guardrails':['No training. No changing examples, stops, models or tests after scoring.','Target first assert is deliberately public; original strict benchmark scores remain unchanged.','Future new prompt switch is decided after full paired results; any adoption must version training/evaluation protocols explicitly.','Do not use official test500 or HumanEval outcomes for exemplar selection. Exact normalized text/alpha-AST exclusion only; not a semantic contamination guarantee.']}
 write_json(OUT/'protocol.json',protocol);write_json(OUT/'examples.json',examples)
 for name,rs in [('public-prompts.jsonl',public),('private-tasks.jsonl',private)]:
  (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf8',newline='\n')
 print('FROZEN461; examples', [x['task_id'] for x in examples], 'candidates',461*4*33)
if __name__=='__main__':main()
