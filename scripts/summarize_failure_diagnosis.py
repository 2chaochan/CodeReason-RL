"""Summarize diagnostic comparisons and single-reviewer task audit."""
import ast,csv,json,inspect
from pathlib import Path
from collections import defaultdict,Counter
from grpo.common import ROOT,read_json,write_json
from codereason.sandbox.judge import extract_code,adapt_test
OUT=ROOT/'reports/experiments/failure-diagnosis-20261210';V=ROOT/'reports/experiments/validation87-four-model-20261209'
policy={'mbpp_train_694':(True,'unique values未规定排序'), 'mbpp_train_712':(True,'去重未规定按字典序排序'), 'mbpp_train_769':(True,'列表差未规定元素顺序，参考为集合差'), 'mbpp_train_859':(True,'枚举全部子集，题面未给枚举次序'), 'mbpp_train_939':(False,'排序是题目目标，忽略顺序会掩盖错误排序key'), 'mbpp_validation_578':(False,'交错操作的核心就是顺序'), 'mbpp_validation_579':(True,'不同元素集合未给输出次序'), 'mbpp_validation_585':(True,'n个最贵items未明示输出排名；仅诊断认可所选items相同'), 'mbpp_validation_586':(False,'旋转操作的核心就是顺序')}
write_json(OUT/'order-policy.json',{k:{'diagnostic_allow':v[0],'reason':v[1]} for k,v in policy.items()})
rs=[read_json(p) for p in (OUT/'candidates').glob('*/*/*.json')];assert len(rs)==12228
sourcegens={};taskdata={r['task_id']:r for r in map(json.loads,(V/'private-tasks.jsonl').read_text(encoding='utf8').splitlines())};taskdata.update({r['record']['task_id']:r['record'] for r in map(json.loads,(ROOT/'data/processed/MBPP374/catalog.jsonl').read_text(encoding='utf8').splitlines())})
def generation(scope,model,tid):
 key=(scope,model,tid)
 if key not in sourcegens:
  if scope=='validation87':p=V/model/'generations'/(tid+'.json')
  else:p=ROOT/read_json(ROOT/'reports/experiments/mbpp-full-profile-sandboxfusion-20261208/tasks'/(tid+'.json'))['archive_paths']['generation']
  sourcegens[key]=read_json(p)
 return sourcegens[key]
def signature(fn):
 aa=fn.args;params=[];pos=aa.posonlyargs+aa.args;first=len(pos)-len(aa.defaults)
 for i,arg in enumerate(pos):params.append(inspect.Parameter(arg.arg,inspect.Parameter.POSITIONAL_ONLY if i<len(aa.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD,default=inspect.Parameter.empty if i<first else None))
 if aa.vararg:params.append(inspect.Parameter(aa.vararg.arg,inspect.Parameter.VAR_POSITIONAL))
 for arg,default in zip(aa.kwonlyargs,aa.kw_defaults):params.append(inspect.Parameter(arg.arg,inspect.Parameter.KEYWORD_ONLY,default=inspect.Parameter.empty if default is None else None))
 if aa.kwarg:params.append(inspect.Parameter(aa.kwarg.arg,inspect.Parameter.VAR_KEYWORD))
 return inspect.Signature(params)
for r in rs:
 r['order_policy_pass']=r['list_tuple_pass'] or (r['unordered_upper_pass'] and policy.get(r['task_id'],(False,''))[0])
 c=generation(r['scope'],r['model'],r['task_id'])['candidates'][r['candidate_index']];task=taskdata[r['task_id']];entry=task['entry_point'];r['static_binding']='not_flagged'
 try:
  tree=ast.parse(extract_code(c['completion']));fn=next((n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==entry),None)
  assigned={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
  errors={e['type'] for e in r['errors']}
  if fn:
   sig=signature(fn)
   for t in task['tests']:
    plan=adapt_test(t,entry)
    try:sig.bind(*plan['args'],**plan['kwargs'])
    except TypeError:r['static_binding']='parameter_binding_mismatch';break
  elif entry not in assigned and ('KeyError' in errors or 'NameError' in errors):r['static_binding']='missing_entry_name'
 except (ValueError,SyntaxError,TypeError,StopIteration):pass
rows=[]
for scope,model in sorted({(r['scope'],r['model']) for r in rs}):
 rr=[r for r in rs if r['scope']==scope and r['model']==model];by=defaultdict(list)
 for r in rr:by[r['task_id']].append(r)
 row={'scope':scope,'model':model,'tasks':len(by),'candidates':len(rr)}
 for key in ('strict_pass','list_tuple_pass','order_policy_pass','unordered_upper_pass'):
  row[key+'_candidates']=sum(r[key] for r in rr);row[key+'_any_tasks']=sum(any(r[key] for r in group) for group in by.values())
 row.update(NameError_candidates=sum(any(e['type']=='NameError' for e in r['errors']) for r in rr),TypeError_candidates=sum(any(e['type']=='TypeError' for e in r['errors']) for r in rr),missing_entry_candidates=sum(r['static_binding']=='missing_entry_name' for r in rr),parameter_mismatch_candidates=sum(r['static_binding']=='parameter_binding_mismatch' for r in rr));rows.append(row)
with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Aggregate per task, preserving all candidate-level identities and error types.
with (OUT/'candidate-diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
 keys=['scope','model','task_id','candidate_index','kind','strict_pass','list_tuple_pass','order_policy_pass','unordered_upper_pass','static_binding'];w=csv.DictWriter(f,fieldnames=keys+['error_types']);w.writeheader()
 for r in rs:w.writerow({**{k:r[k] for k in keys},'error_types':','.join(sorted({e['type'] for e in r['errors']}))})
audit=read_json(OUT/'manual-review.json');lines=['# 持续失败题：25题逐题静态审阅','','审阅者为Codex单评审，不是独立人工双人复核。16题为四模型各32次均未成功的全部验证题；9题为旧SFT极难93题固定hash抽样。每题检查题面、参考解、全部冻结测试、3条候选；优先3个不同代码，不足时明确保留重复记录。分类为主类，不代表其他候选没有混合错误。','']
for r in audit:
 tid=r['task_id'];scope='validation87' if tid.startswith('mbpp_validation') else 'extreme93';g=generation(scope,'old_sft',tid);selected=[];seen=set()
 for i,c in enumerate(g['candidates']):
  if c['completion'] in seen:continue
  seen.add(c['completion']);selected.append((i,c))
  if len(selected)==3:break
 for i,c in enumerate(g['candidates']):
  if len(selected)==3:break
  if i not in [v[0] for v in selected]:selected.append((i,c))
 r['reviewed_records']=[{'index':i,'completion':c['completion']} for i,c in selected]
 t=r['task'];lines+=['## '+tid+' — '+r['primary'],r['review_reason'],'','题面：'+t['text'],'','参考答案：','```python',t['reference_code'],'```','测试：','```python','\n'.join(t['tests']),'```']
 for i,c in selected:lines+=['候选记录 '+str(i)+'：','```python',c['completion'],'```']
write_json(OUT/'manual-review.json',audit);(OUT/'manual-review.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
counts=dict(Counter(r['primary'] for r in audit));full={'complete':True,'comparison':rows,'manual_counts':counts,'manual_spec_related':sum(r['primary'] in ('A','B','D') for r in audit),'manual_tasks':25,'manual_spec_fraction':sum(r['primary'] in ('A','B','D') for r in audit)/25,'order_policy':policy,'candidate_count':len(rs),'reexecuted_calls':sum(r['reexecuted_calls'] for r in rs)}
write_json(OUT/'final-summary.json',full)
md=['# 第2步：持续失败题的约定与算法诊断','','无GPU、无新答案、无训练、无正式分数改动。处理12,228条既有候选，基于完整缓存返回值与异常类型重新比较，实际新执行调用0次。严格判分保留原始记录。Docker Desktop尝试启动时报WSL错误；本次无需新执行，未修改WSL或沙盒生产配置。','','## 宽松比较（诊断值，不是正式成绩）','','| 范围/模型 | 原严格通过候选 | list/tuple归一 | 再忽略题面未规定的外层顺序 | 无条件忽略顺序的上界 |','|---|---:|---:|---:|---:|']
for r in rows:md.append(f"|{r['scope']}/{r['model']} ({r['candidates']}条)|{r['strict_pass_candidates']}|{r['list_tuple_pass_candidates']}|{r['order_policy_pass_candidates']}|{r['unordered_upper_pass_candidates']}|")
md+=['','验证范围每模型87题×(贪心1+采样32)=2,871，训练极难范围93×8=744。恢复的是已有候选，不是全题算法能力百分比。忽略顺序保留多重性，只作用最外层序列，不打乱嵌套pair坐标。题面未规定顺序的准入和反例在order-policy.json；排序、交错、旋转任务不得使用无条件上界计为恢复。','','## NameError、TypeError与接口诊断','','| 范围/模型 | NameError候选 | TypeError候选 | 静态确认缺入口 | 参数绑定不匹配 |','|---|---:|---:|---:|---:|']
for r in rows:md.append(f"|{r['scope']}/{r['model']}|{r['NameError_candidates']}|{r['TypeError_candidates']}|{r['missing_entry_candidates']}|{r['parameter_mismatch_candidates']}|")
md+=['','异常按候选去重，候选可同时有两种异常。TypeError常发生在算法内部；缺函数在worker里可能是KeyError，因此不把NameError/TypeError总数都算B。静态检查只检查入口与参数绑定，不执行候选。','','## 25题逐题审阅','','| 类别 | 题数 | 含义 |','|---|---:|---|',f"|A|{counts.get('A',0)}|题意、返回格式、精度、索引、大小写或聚合约定不明确|",f"|B|{counts.get('B',0)}|入口或参数不匹配为主要根因|",f"|C|{counts.get('C',0)}|抽查候选存在实质算法/实现错误|",f"|D|{counts.get('D',0)}|题面与测试/参考实现直接冲突|",'',f"A+B+D={full['manual_spec_related']}/25={full['manual_spec_fraction']:.0%}。按预定判断阈值，优先排查第3步的题面与契约，但本次不执行后续步骤。",'','该25题为定向失败样本，且混合验证题和训练题，不能把76%推广为整个MBPP失败的占比；A是规格歧义判定，不等于只改返回类型就能救回。保守地将570/580/690/859四道争议A重新归C，规格相关仍15/25=60%；这是主观分类敏感性分析，不是统计置信区间。','人工审阅发现明确例子：533 tuple/list；530未写两位小数；546未写1基索引；574未写pi=3.1415；590参考实际做反向转换并返回无关常量。535因子2、571非最优不相交配对等仍应判C。','', '逐题题面、参考、测试与3条候选见manual-review.md；comparison.csv、candidate-diagnostics.csv保存可复核分数及异常分类。','', '缓存里仅一处返回预览截断；该候选在更早测试已同时不满足两种宽松规则，因此完整候选失败已确定，不需要重执行截断测试。inf/-inf作为显式安全标量解析；未使用eval或执行候选程序。']
(OUT/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
print(json.dumps(full,ensure_ascii=True))
