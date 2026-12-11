"""Freeze evaluation/reward contract and reuse32-draw SFT outcomes. CPU/files only."""
import ast,csv,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,digest,fingerprint
from grpo.public_example_protocol import pass_at_k,digest_tests,load_contract
OUT=ROOT/'reports/experiments/public-example-protocol-v1';SRC=ROOT/'reports/experiments/prompt-ab-20261210'
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def canon(s):return ast.dump(ast.parse(s),include_attributes=False)
def main():
 if OUT.exists():
  protocol,*_=load_contract(OUT);print('Already frozen; verified unchanged. No writes.');return
 source=read_json(SRC/'protocol.json');score_run=read_json(SRC/'scoring-run.json');summary=read_json(SRC/'summary.json');assert summary['complete']
 tasks=[json.loads(x) for x in (SRC/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
 public=[json.loads(x) for x in (SRC/'public-prompts.jsonl').read_text(encoding='utf8').splitlines()];assert fingerprint(tasks)==source['private_sha256'] and fingerprint(public)==source['public_sha256']
 pp={x['task_id']:x for x in public};oldcsv={r['task_id']:r for r in csv.DictReader((SRC/'per-task.csv').open(encoding='utf-8-sig')) if r['model']=='old_sft' and r['arm']=='assert1'}
 assert len(tasks)==461 and len(oldcsv)==461
 baseline=[];hidden=[];prompts=[];lineage=[];exclusions=[]
 for task in tasks:
  tid=task['task_id'];tests=task['tests'];shown=tests[0];included=[i for i,t in enumerate(tests) if canon(t)!=canon(shown)];excluded=[i for i in range(1,len(tests)) if i not in included]
  assert included and included==task['hidden_test_indices']
  if excluded:exclusions.append({'task_id':tid,'public_index':0,'excluded_duplicate_indices':excluded})
  prompt=pp[tid]['prompts']['old_sft']['assert1'];assert prompt.count('### Example\n')==1 and shown in prompt
  gp=SRC/'old_sft/assert1/generations'/(tid+'.json');jp=SRC/'old_sft/assert1/judgements'/(tid+'.json');g=read_json(gp);j=read_json(jp)
  assert fingerprint(g['candidates'])==g['candidates_sha256'] and g['prompt_sha256']==fingerprint(prompt)
  assert j['binding']['generation']==fingerprint(g) and j['binding']['task']==fingerprint(task) and j['binding']['runtime']==score_run['judge']
  assert len(g['candidates'])==33 and g['candidates'][0]['kind']=='greedy' and [c['sample_index'] for c in g['candidates'][1:]]==list(range(32))
  outcomes=j['hidden_pass'];assert len(outcomes)==33 and all(type(x) is bool for x in outcomes)
  c=sum(outcomes[1:]);assert c==int(oldcsv[tid]['hidden_pass32']);first8=sum(outcomes[1:9]);p8=pass_at_k(32,c,8)
  baseline.append({'task_id':tid,'split':task['split'],'sample_count':32,'hidden_success32':c,'hidden_pass_at_1_32':c/32,'hidden_pass_at_8_est32':p8,'hidden_zero8_probability_est32':1-p8,'first8_hidden_success':first8,'first8_zero8_observed':int(first8==0),'zero32_observed':int(c==0),'greedy_hidden_pass':int(outcomes[0]),'hidden_tests_sha256':digest_tests([tests[i] for i in included]),'prompt_sha256':fingerprint(prompt)})
  hidden.append({'protocol_version':'public_example_hidden_v1','task_id':tid,'split':task['split'],'text':task['text'],'prompt':prompt,'entry_point':task['entry_point'],'tests':[tests[i] for i in included],'hidden_tests_sha256':baseline[-1]['hidden_tests_sha256'],'public_example':shown,'hidden_original_indices':included,'reference_code':task['reference_code'],'test_setup_code':task.get('test_setup_code',''),'fixture_types':task.get('fixture_types',[]),'source_record_sha256':fingerprint(task)})
  prompts.append({'task_id':tid,'split':task['split'],'prompt':prompt})
  lineage.append({'task_id':tid,'generation':{'path':gp.relative_to(ROOT).as_posix(),'sha256':digest(gp)},'judgement':{'path':jp.relative_to(ROOT).as_posix(),'sha256':digest(jp)}})
 metrics={}
 for split in ('development461','train','validation'):
  rr=baseline if split=='development461' else [x for x in baseline if x['split']==split];n=len(rr)
  metrics[split]={'tasks':n,'samples_per_task':32,'hidden_correct_candidates':sum(x['hidden_success32'] for x in rr),'sampled_hidden_pass_at_1':sum(x['hidden_pass_at_1_32'] for x in rr)/n,'hidden_pass_at_8_est32':sum(x['hidden_pass_at_8_est32'] for x in rr)/n,'expected_zero8_est32':sum(x['hidden_zero8_probability_est32'] for x in rr),'observed_first8_zero8':sum(x['first8_zero8_observed'] for x in rr),'observed_zero32':sum(x['zero32_observed'] for x in rr)}
 assert abs(metrics['validation']['sampled_hidden_pass_at_1']-summary['metrics']['validation/old_sft/assert1']['sampled_hidden_pass1'])<1e-12
 assert abs(metrics['train']['sampled_hidden_pass_at_1']-summary['metrics']['train/old_sft/assert1']['sampled_hidden_pass1'])<1e-12
 OUT.mkdir(parents=True)
 for name,rows in [('hidden-tasks.jsonl',hidden),('public-prompts.jsonl',prompts),('baseline-lineage.jsonl',lineage)]:
  (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8',newline='\n')
 with (OUT/'sft-baseline-per-task.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(baseline[0]));w.writeheader();w.writerows(baseline)
 dump(OUT/'sft-baseline-metrics.json',metrics);dump(OUT/'excluded-public-duplicates.json',exclusions)
 files=['hidden-tasks.jsonl','public-prompts.jsonl','baseline-lineage.jsonl','sft-baseline-per-task.csv','sft-baseline-metrics.json','excluded-public-duplicates.json']
 protocol={'schema':'public_example_hidden_v1','status':'frozen','freeze_date':'2026-12-11','immutable_policy':'Never overwrite. Any necessary change requires a new explicitly identified protocol version; old results retain old version/hash.',
 'scope':{'development461':461,'train':374,'validation':87,'primary_aggregation':'Equal task weight across461; report train374 and validation87 separately as secondary. Development/train scores are not held-out generalization.','validation_optimization_allowed':False,'training_task_selection':'Not chosen or launched by this freeze; task split must be respected. Known overlap/quarantine exclusions must not be silently dropped from the evaluation461.'},
 'prompt':{'name':'public_example','target':'Original problem + required function signature + one fixed first original assert + Answer marker. Preserve existing interface/import/fixture declarations.','public_example_index':0,'few_shot':0,'same_bytes_for_reward_training_and_evaluation':True,'public_artifact':'public-prompts.jsonl','reference_solutions_in_prompt':False,'hidden_tests_in_prompt':False},
 'hidden_tests':{'rule':'Exclude every original assertion with identical location-free Python AST to the shown first assertion (including quote/whitespace normalization); retain all other original assertions and order.','empty_hidden_policy':'Abort, never vacuous success or silent removal','duplicate_exclusions':exclusions,'private_artifact':'hidden-tasks.jsonl','reference_evidence':'Inherited461/461 original-all-tests reference gate from promptA/B; hidden subsets inherit positive evidence; no new execution.'},
 'reward':{'mapping':'binary','value':'1 iff all hidden tests pass; otherwise0 for valid candidate failure','public_test_reward_weight':0,'infrastructure':'Retry then abort/pause; never assign zero for infrastructure/invalid/unsupported task','comparison':'Frozen strict source Python equality, exact floats, typed return protocol. No diagnostic list/tuple or unordered relaxation.','implementation':'grpo.public_example_protocol.hidden_reward routes only frozen hidden tests; training rejects validation split'},
 'judge':score_run['judge'],
 'rl_evaluation':{'model':'Future RL adapter applied to the exact frozen old SFT reference; record adapter/source/config hashes before evaluation. Do not choose checkpoint by this final comparison.','samples_per_task':8,'greedy_is_not_primary':True,'temperature':.8,'top_p':.95,'top_k':0,'max_new_tokens':512,'max_prompt_tokens':2048,'dtype':'bf16','seed':42,'task_seed':"int(sha256(json.dumps({'seed':42,'task_id':task_id,'block':0},sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:8],16) % (2**31)",'generation_batch_size':8,'repetition_penalty':1.0,'stop_strings':source['decoding']['stop_strings'],'no_adaptive_resampling':True,'no_length_truncation':True,'implementation_reuse':'Reuse MBPP374 eight-return sampling/strict SandboxFusion evaluator; expand only the frozen461 routing. Do not use legacy full-test record loaders or the hard-coded374-only generation input unchanged.'},
 'baseline':{'model':source['models']['old_sft'],'prompt_arm':'old_sft/assert1','source_experiment':SRC.relative_to(ROOT).as_posix(),'new_model_execution':False,'samples_per_task':32,'primary':'Mean of per-task hidden_success32/32; pair with each RL hidden_success8/8 using the same task IDs. Unequal draw counts are intentional.','metrics':metrics,'source_note':'User supplied validation63.18%/train64.30% are all-test scores; frozen hidden-only validation63.97270114942529%/train66.09291443850267% replace them for this protocol.',
 'pass8':'Baseline1-C(32-c,8)/C(32,8), averaged by task; RL actual8 outcomes uses1(c>0).','zero8':'RL observed count. Baseline expected count=sum C(32-c,8)/C(32,8) may be fractional; fixed first8 observed zero count separately available. Do not compare baseline0/32 directly to RL0/8.'},
 'primary_metric':{'name':'sampled_hidden_pass_at_1','unit':'task mean of hidden all-pass proportion; equal weight per task','effect':'RL minus frozen SFT in percentage points','decision':'Primary461 two-sided paired percentile bootstrap95% CI lower bound>0 supports a positive development-set difference; crossing/touching0 is inconclusive, not proof of equality.'},
 'bootstrap':{'resampling_unit':'task_id; resample paired RL/SFT task rates together with replacement; never resample candidates as independent tasks','replicates':200000,'seed':42,'rng':'numpy default_rng PCG64','confidence':.95,'quantiles':[.025,.975],'quantile_method':'linear','primary_family_size':1,'secondary_split_intervals':'Pointwise exploratory; not separate confirmatory significance claims','limits':'Conditional on frozen models and observed candidate sets. Does not establish new training/generation-seed stability; cannot undo development/checkpoint-selection bias.'},
 'secondary_metrics':['RL hidden Pass@8=tasks with any pass/461, separately by split','RL0/8 observed task count, separately by split','Baseline Pass@8 estimator from32, expected0/8 and fixed first8 observed0/8 clearly distinguished'],
 'sources':{str((SRC/n).relative_to(ROOT)):digest(SRC/n) for n in ['protocol.json','private-tasks.jsonl','public-prompts.jsonl','per-task.csv','summary.json','scoring-run.json','reference-gate.json']},
 'implementation_sha256':{p:digest(ROOT/p) for p in ['grpo/public_example_protocol.py','scripts/freeze_public_example_protocol.py','grpo/mbpp374_profile.py','grpo/fit16.py','src/codereason/sandbox/judge.py','src/codereason/rewards/execution.py']},
 'artifacts':{name:{'sha256':digest(OUT/name)} for name in files},
 'execution':'Freeze/reaggregate archived files only: no GPU, no generation, no judging, no training.'}
 dump(OUT/'protocol.json',protocol);(OUT/'protocol.sha256').write_text(digest(OUT/'protocol.json')+'\n',encoding='ascii');load_contract(OUT)
 lines=['# public_example / hidden-only评测协议v1（冻结）','','只读取既有结果；未使用GPU，未重新生成、判题或训练。协议、数据与基线由protocol.sha256及各文件哈希锁定；再次运行准备脚本只校验，不改写。','','## 正确的SFT基线','','| 拆分 | 题数 | 隐藏测试采样Pass@1（32次） | Pass@8估计（32候选） | 首8次实际0/8 |','|---|---:|---:|---:|---:|']
 for split,m in metrics.items():lines.append(f"|{split}|{m['tasks']}|{m['sampled_hidden_pass_at_1']:.4%}|{m['hidden_pass_at_8_est32']:.4%}|{m['observed_first8_zero8']}|")
 lines+=['','原先63.18%/64.30%是全部测试口径；本协议隐藏测试口径为验证63.97%、训练66.09%，不能混用。','训练与评测均复用冻结public_example提示；只给第1条assert，其余隐藏。训练713去除原test0、test2；862去除test0、test1（0基索引）；仍保留至少1条隐藏测试。reward为隐藏测试全部通过的Binary0/1；诊断宽松比较不启用。','开发集461题每题8次采样，主指标为461题平均隐藏Pass@1。RL每题成功数/8与SFT成功数/32配对，不必重跑SFT。20万次任务级配对bootstrap，seed42，95%百分位CI；train与validation分开附报。','旧SFT32候选的Pass@8可用组合估计；0/32不是0/8，另存首8次真实计数和基于32的期望0/8。','入口：grpo/public_example_protocol.py的load_contract、hidden_reward、summarize_paired。后者仅接收461条各8个bool隐藏结果、协议SHA与隐藏测试SHA，不生成/执行代码；缺题、重复、错协议、错测试或样本数异常会拒绝。','未来只需沿用MBPP374采样/判题实现并改为此461题路由，不可把旧的374硬编码入口或全测试reward直接用于本协议。此步不启动RL，不改旧实验与旧分数。']
 (OUT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(metrics,ensure_ascii=True));print('PROTOCOL_SHA256',digest(OUT/'protocol.json'))
if __name__=='__main__':main()
