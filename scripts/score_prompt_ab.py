"""Score frozen promptA/B candidates only; all tests and held-out tests separated."""
import csv,json,sys,time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,fingerprint,digest
from grpo.backend import LocalJudge
from codereason.rewards.execution import rewards
OUT=ROOT/'reports/experiments/prompt-ab-20261210';REMOTE='outputs/prompt-ab-20261210'
def main():
 protocol=read_json(OUT/'protocol.json');tasks=[json.loads(x) for x in (OUT/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
 assert fingerprint(tasks)==protocol['private_sha256']
 # Temporary infrastructure failures wait, never become zero rewards.
 while True:
  try:backend=LocalJudge(execution_backend='sandboxfusion');break
  except Exception as e:
   write_json(OUT/'scoring-state.json',{'state':'waiting_for_judge','error':type(e).__name__,'no_reward_assigned':True});print('WAITING_FOR_JUDGE',type(e).__name__,flush=True);time.sleep(20)
 identity={'protocol_sha256':digest(OUT/'protocol.json'),'scorer_sha256':digest(__file__),'judge':backend.identity}
 proof_path=OUT/'source-normalization-proof.json'
 deployed_hash=protocol['generator_sha256']
 if proof_path.exists():
  proof=read_json(proof_path)
  assert proof['original_raw_sha256']==protocol['generator_sha256'] and proof['protocol_unchanged_sha256']==identity['protocol_sha256']
  raw=(ROOT/'sft_wide/prompt_ab.py').read_bytes()
  import hashlib
  assert hashlib.sha256(raw).hexdigest()==proof['original_raw_sha256'] and hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()==proof['deployed_lf_sha256']
  deployed_hash=proof['deployed_lf_sha256'];identity['source_normalization_proof_sha256']=digest(proof_path)
 if (OUT/'scoring-run.json').exists() and read_json(OUT/'scoring-run.json')!=identity:raise ValueError('Changed scoring runtime')
 write_json(OUT/'scoring-run.json',identity)
 examples=read_json(OUT/'examples.json')
 for x in examples:
  r=x['official'];task={'task_id':'demo_'+str(r['task_id']),'entry_point':next(n.name for n in __import__('ast').parse(r['code']).body if isinstance(n,__import__('ast').FunctionDef) and any(n.name+'(' in t for t in r['test_list'])),'tests':r['test_list'],'test_setup_code':r['test_setup_code']}
  if backend.batch([(r['code'],task)])[0]['status']!='pass':raise RuntimeError('Demo reference failed')
 for row in tasks:
  target=OUT/'reference-checks'/(row['task_id']+'.json')
  if target.exists():r=read_json(target)
  else:r=backend.batch([(row['reference_code'],row)])[0];write_json(target,r)
  if r['status']!='pass':raise RuntimeError('Reference failed:'+row['task_id'])
 write_json(OUT/'reference-gate.json',{'tasks':461,'examples':3,'passed':True})
 sys.path.insert(0,str(ROOT/'outputs/corex-control'));from jupyter_files import get_json
 from urllib.error import HTTPError
 public=[json.loads(x) for x in (OUT/'public-prompts.jsonl').read_text(encoding='utf8').splitlines()];prompts={r['task_id']:r for r in public}
 def wait(path):
  while True:
   try:return get_json(REMOTE+'/'+path)
   except HTTPError as e:
    if e.code!=404:raise
    if get_json(REMOTE+'/job.json')['state']=='failed':raise RuntimeError('Cloud generation failed')
    time.sleep(5)
 allrows=[]
 for label in ('base','old_sft'):
  for arm in ('current','assert1'):
   run=wait(label+'/'+arm+'/run.json')
   assert run['protocol_sha256']==identity['protocol_sha256'] and run['generator_sha256']==deployed_hash and run['weights']==protocol['models'][label]
   for task in tasks:
    tid=task['task_id'];gp=OUT/label/arm/'generations'/(tid+'.json');jp=OUT/label/arm/'judgements'/(tid+'.json')
    if gp.exists():g=read_json(gp)
    else:g=wait(label+'/'+arm+'/'+tid+'.json');write_json(gp,g)
    cs=g['candidates'];assert len(cs)==33 and fingerprint(cs)==g['candidates_sha256'] and g['prompt_sha256']==fingerprint(prompts[tid]['prompts'][label][arm])
    binding={'generation':fingerprint(g),'task':fingerprint(task),'runtime':backend.identity}
    if jp.exists():
     judged=read_json(jp);assert judged['binding']==binding;rs=judged['results'];hidden=judged['hidden_pass']
    else:
     rs=backend.batch([(c['completion'],task) for c in cs]);hidden=[]
     for c,r in zip(cs,rs):
      rewards(r);pt=[r['per_test_status'][i] for i in task['hidden_test_indices']]
      if any(x['status']=='skipped' for x in pt) and r['status'] in ('timeout','memory_limit','output_limit'):
       hr=backend.batch([(c['completion'],{**task,'tests':[task['tests'][i] for i in task['hidden_test_indices']]})])[0];rewards(hr);hidden.append(hr['status']=='pass')
      else:hidden.append(all(x['status']=='pass' for x in pt))
     write_json(jp,{'binding':binding,'results':rs,'hidden_pass':hidden})
    row={'model':label,'arm':arm,'split':task['split'],'task_id':tid,'all_pass32':sum(r['status']=='pass' for r in rs[1:]),'hidden_pass32':sum(hidden[1:]),'public_pass32':sum(r['per_test_status'][0]['status']=='pass' for r in rs[1:]),'greedy_all_pass':rs[0]['status']=='pass','greedy_hidden_pass':hidden[0],'truncated':sum(c['truncated'] for c in cs)}
    allrows.append(row);write_json(OUT/'progress.json',{'state':'scoring','model':label,'arm':arm,'tasks_judged':len(allrows),'total_model_arm_tasks':1844});print('SCORED',label,arm,tid,flush=True)
   write_json(OUT/f'partial-{label}-{arm}.json',[r for r in allrows if r['model']==label and r['arm']==arm])
 with (OUT/'per-task.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 summaries={};comparisons=[]
 for split in ('validation','train'):
  n=87 if split=='validation' else 374
  for label in ('base','old_sft'):
   for arm in ('current','assert1'):
    rr=[r for r in allrows if r['split']==split and r['model']==label and r['arm']==arm];assert len(rr)==n
    summaries[f'{split}/{label}/{arm}']={'tasks':n,'zero_of32_all':sum(r['all_pass32']==0 for r in rr),'zero_of32_hidden':sum(r['hidden_pass32']==0 for r in rr),'sampled_all_pass1':sum(r['all_pass32'] for r in rr)/(n*32),'sampled_hidden_pass1':sum(r['hidden_pass32'] for r in rr)/(n*32),'greedy_all':sum(r['greedy_all_pass'] for r in rr)/n,'public_example_only_candidates':sum(r['public_pass32']-r['all_pass32'] for r in rr)}
   old=summaries[f'{split}/{label}/current'];new=summaries[f'{split}/{label}/assert1'];delta=old['zero_of32_all']-new['zero_of32_all'];dh=old['zero_of32_hidden']-new['zero_of32_hidden']
   comparisons.append({'split':split,'model':label,'zero32_reduction_all':delta,'zero32_reduction_hidden':dh,'notable_all':delta>=5,'notable_hidden':dh>=5})
 write_json(OUT/'summary.json',{'complete':True,'metrics':summaries,'paired_prompt_changes':comparisons,'no_training':True,'score_status':'One target test deliberately public: diagnostic prompt comparison, not original blind benchmark.','future_prompt_decision':'Review all and hidden-test thresholds separately; do not silently overwrite existing training/evaluation protocol or call Base matching SFT causal proof of format-only learning.'})
 comparisons_models=[]
 import numpy as np
 for split in ('validation','train'):
  for arm in ('current','assert1'):
   bb={r['task_id']:r for r in allrows if r['split']==split and r['model']=='base' and r['arm']==arm}
   ss={r['task_id']:r for r in allrows if r['split']==split and r['model']=='old_sft' and r['arm']==arm}
   assert bb.keys()==ss.keys()
   ids=sorted(bb);d=np.array([[float(bb[t]['greedy_all_pass'])-float(ss[t]['greedy_all_pass']),(bb[t]['all_pass32']-ss[t]['all_pass32'])/32,(bb[t]['hidden_pass32']-ss[t]['hidden_pass32'])/32] for t in ids])
   rng=np.random.default_rng(42);draw=np.empty((200000,3))
   for start in range(0,200000,1000):draw[start:start+1000]=d[rng.integers(0,len(ids),size=(1000,len(ids)))].mean(axis=1)
   ci=np.quantile(draw,[.025,.975],axis=0)
   comparisons_models.append({'split':split,'arm':arm,'difference':'Base3shot minus oldSFT','metrics':{m:{'delta_pp':float(d[:,i].mean()*100),'ci95_pp':(ci[:,i]*100).tolist(),'observed_base_at_least_sft':bool(d[:,i].mean()>=0)} for i,m in enumerate(('greedy_all','sampled_all_pass1','sampled_hidden_pass1'))},'warning':'Pointwise paired task bootstrap; no training/generation seed uncertainty or causal identification of format-only learning.'})
 write_json(OUT/'base-versus-sft.json',comparisons_models)
 md=['# 提示格式A/B完成报告','','均为只推理；Base固定3-shot+停止符，两臂仅目标第1条assert不同；旧SFT不加shot。所有数字为此公开示例诊断协议，不能覆盖原正式盲测成绩。','','| 拆分 | 模型 | 原提示0/32题 | assert提示0/32题 | 减少 | 隐藏测试0/32减少 | 原/新采样Pass@1 |','|---|---|---:|---:|---:|---:|---:|']
 for r in comparisons:
  split=r['split'];label=r['model'];old=summaries[f'{split}/{label}/current'];new=summaries[f'{split}/{label}/assert1']
  md.append(f"|{split}|{label}|{old['zero_of32_all']}|{new['zero_of32_all']}|{r['zero32_reduction_all']}|{r['zero32_reduction_hidden']}|{old['sampled_all_pass1']:.2%} / {new['sampled_all_pass1']:.2%}|")
 md+=['','每个模型/拆分的减少>=5，按事前阈值标为明显；对照隐藏测试是否同向，不能只看展示过的assert。两道训练题713/862有与公开assert完全重复的测试，已从隐藏指标剔除，原全部测试保留。','Base与SFT的逐项差值和95%任务配对bootstrap见base-versus-sft.json；追平只是当前提示/预算下观测结果，不证明SFT因果上只教格式。','未改变训练数据、权重或旧成绩。若后续采用新提示，必须携带public_example协议标识与未展示测试口径。']
 (OUT/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
 write_json(OUT/'scoring-state.json',{'state':'finished'})
 print(json.dumps(summaries),flush=True)
if __name__=='__main__':main()
