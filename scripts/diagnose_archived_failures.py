"""Diagnostic-only relaxed comparison of archived answers; never changes rewards."""
import ast,json,csv,hashlib,sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,fingerprint,digest
from grpo.backend import LocalJudge
from codereason.sandbox.judge import adapt_test,extract_code
from codereason.sandbox.protocol import decode
OUT=ROOT/'reports/experiments/failure-diagnosis-20261210';OUT.mkdir(parents=True,exist_ok=True)
def norm(x):
 if isinstance(x,(list,tuple)):return tuple(norm(v) for v in x)
 if isinstance(x,dict):return {k:norm(v) for k,v in x.items()}
 return x

def loose(a,b):return norm(a)==norm(b)
def unordered(a,b):
 a,b=norm(a),norm(b)
 if loose(a,b):return True
 if not isinstance(a,tuple) or not isinstance(b,tuple) or len(a)!=len(b):return False
 remaining=list(b)
 for v in a:
  for i,w in enumerate(remaining):
   if v==w:remaining.pop(i);break
  else:return False
 return True

def literal(s):
 if not isinstance(s,str) or len(s)>=500:raise ValueError('Missing or truncated preview')
 return {'inf':float('inf'),'-inf':-float('inf')}[s] if s in ('inf','-inf') else ast.literal_eval(s)

def main():
 backend=None;runtime={'mode':'archived_complete_return_values','source_protocol_sha256':digest(ROOT/'reports/experiments/validation87-four-model-20261209/protocol.json')};sources={};results=[];tasks={};gens={};execution_count=0
 val=ROOT/'reports/experiments/validation87-four-model-20261209'
 rows=[json.loads(x) for x in (val/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
 for r in rows:tasks[r['task_id']]=r
 catalog=[json.loads(x) for x in (ROOT/'data/processed/MBPP374/catalog.jsonl').read_text(encoding='utf8').splitlines()]
 for x in catalog:tasks[x['record']['task_id']]=x['record']
 extreme=list(csv.DictReader((ROOT/'reports/experiments/mbpp-extreme93-sandboxfusion-20261208/per-task.csv').open(encoding='utf-8-sig')))
 jobs=[]
 for label in ('base','old_sft','wide_sft','old_sft_grpo'):
  for r in rows:jobs.append(('validation87',label,r['task_id'],val/label/'generations'/(r['task_id']+'.json'),val/label/'judgements'/(r['task_id']+'.json'),False))
 for r in extreme:
  tid=r['task_id'];jp=ROOT/'reports/experiments/mbpp-full-profile-sandboxfusion-20261208/tasks'/(tid+'.json');z=read_json(jp)
  jobs.append(('extreme93','old_sft',tid,ROOT/z['archive_paths']['generation'],jp,True))
 for scope,label,tid,gp,jp,legacy in jobs:
  g=read_json(gp);j=read_json(jp);rs=j['new_results'] if legacy else j['results'];cs=g['candidates'];assert len(rs)==len(cs)
  assert fingerprint(cs)==g['candidates_sha256'];gens[(scope,label,tid)]=g
  sources[str(gp.relative_to(ROOT))]=digest(gp);sources[str(jp.relative_to(ROOT))]=digest(jp)
  task=tasks[tid]
  for i,(c,r) in enumerate(zip(cs,rs)):
   target=OUT/'candidates'/scope/label/f'{tid}-{i:02d}.json'
   binding={'generation':digest(gp),'judgement':digest(jp),'candidate_index':i,'task':fingerprint(task),'runtime':runtime}
   if target.exists():
    item=read_json(target);assert item['binding']==binding;results.append(item);continue
   item={'scope':scope,'model':label,'task_id':tid,'candidate_index':i,'kind':c.get('kind','sampled'),'strict_pass':r['status']=='pass','list_tuple_pass':r['status']=='pass','unordered_upper_pass':r['status']=='pass','strict_status':r['status'],'errors':[{'test_index':t['test_index'],'type':t['error_type']} for t in r['per_test_status'] if t.get('error_type')],'changed_tests':[],'reexecuted_calls':0,'binding':binding}
   if r['status']!='pass':
    relaxed=[];upper=[]
    for t in r['per_test_status']:
     status=t['status'];et=t.get('error_type')
     # Error types already collected for every test, including short-circuited comparisons.
     if status not in ('pass','wrong_answer'):relaxed.append(False);upper.append(False);continue
     if status=='pass':relaxed.append(True);upper.append(True);continue
     try:
      actual=literal(t.get('actual_preview'));expected=literal(t.get('expected_preview'))
      if (actual==expected)!=(status=='pass'):raise ValueError('Preview inconsistent')
     except (ValueError,SyntaxError,TypeError,MemoryError,RecursionError):
      if False in relaxed and False in upper:
       relaxed.append(False);upper.append(False);item.setdefault('unread_after_proven_failure',[]).append(t['test_index']);continue
      if backend is None:backend=LocalJudge(execution_backend='sandboxfusion')
      plan=adapt_test(task['tests'][t['test_index']],task['entry_point'],backend.sandbox.sizeof)
      response=backend.sandbox.call(extract_code(c['completion']),task['entry_point'],plan['args'],plan['kwargs']);item['reexecuted_calls']+=1;execution_count+=1
      if response['status']!='ok':relaxed.append(False);upper.append(False);continue
      actual=decode(response['value']);expected=plan['expected']
      if plan['wrapper']=='int':actual=int(actual)
     lp=bool(loose(actual,expected));up=bool(unordered(actual,expected));relaxed.append(lp);upper.append(up)
     if lp or up:item['changed_tests'].append({'index':t['test_index'],'list_tuple':lp,'unordered_upper':up,'actual':repr(actual)[:2000],'expected':repr(expected)[:2000]})
    item['list_tuple_pass']=all(relaxed) and len(relaxed)==len(task['tests']);item['unordered_upper_pass']=all(upper) and len(upper)==len(task['tests'])
   write_json(target,item);results.append(item)
  if len(results)%100<33:write_json(OUT/'progress.json',{'candidates_done':len(results),'jobs_total':len(jobs)})
 def summary(rr):
  return {'candidates':len(rr),'strict_pass':sum(r['strict_pass'] for r in rr),'list_tuple_pass':sum(r['list_tuple_pass'] for r in rr),'unordered_upper_pass':sum(r['unordered_upper_pass'] for r in rr),'error_candidates':dict(Counter(e for r in rr for e in set(x['type'] for x in r['errors']))),'reexecuted_calls':sum(r['reexecuted_calls'] for r in rr)}
 sums={}
 for scope,label in sorted({(r['scope'],r['model']) for r in results}):sums[scope+'/'+label]=summary([r for r in results if r['scope']==scope and r['model']==label])
 write_json(OUT/'summary.json',{'complete':True,'metrics':sums,'notes':['Strict scores inherited from frozen exact judgements; relaxed comparator never used as reward or official score.','Reuse complete literal return previews; reexecute only missing/truncated returns in SandboxFusion.','Unordered comparison is an upper bound: permutes only outer sequence, preserves multiplicity, and is not assumed semantically valid.','NameError/TypeError are not automatically interface errors; missing entry lookup can be KeyError.']})
 write_json(OUT/'run.json',{'sources':sources,'runtime':runtime,'script_sha256':digest(Path(__file__)),'gpu_used':False})
 by=defaultdict(dict)
 for scope,label,tid,gp,jp,legacy in jobs:
  if scope=='validation87':by[tid][label]=sum(r['strict_pass'] for r in results if r['scope']==scope and r['model']==label and r['task_id']==tid and r['kind']=='sampled')
 fixed=sorted(k for k,v in by.items() if len(v)==4 and all(n==0 for n in v.values()));assert len(fixed)==16
 extra=sorted([r['task_id'] for r in extreme],key=lambda t:hashlib.sha256(('42:'+t).encode()).hexdigest())[:9]
 sample=[]
 for tid in fixed+extra:
  scope='validation87' if tid in fixed else 'extreme93';g=gens[(scope,'old_sft',tid)];selected=[];seen=set()
  for i,c in enumerate(g['candidates']):
   if c['completion'] in seen:continue
   seen.add(c['completion']);selected.append({'candidate_index':i,'completion':c['completion'],'diagnosis':next(r for r in results if r['scope']==scope and r['model']=='old_sft' and r['task_id']==tid and r['candidate_index']==i)})
   if len(selected)==3:break
  sample.append({'scope':scope,'task':tasks[tid],'candidates':selected})
 write_json(OUT/'manual-sample.json',sample)
 write_json(OUT/'rescue-cases.json',[r for r in results if not r['strict_pass'] and r['unordered_upper_pass']])
 print(json.dumps({'metrics':sums,'manual_tasks':[x['task']['task_id'] for x in sample]},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
