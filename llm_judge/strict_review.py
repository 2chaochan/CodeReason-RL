"""Strict Judge + answer-blind test generation + sandbox + independent oracle audit.

One canonical Case 5 JSON. Every API/test/decision record lives in an execution
ledger under outputs/, and no candidate/generated code executes on the host.
"""
import argparse
import ast
import builtins
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from .client import Client, APIError
from .config import Config, load_env
from .judge import digest, validate_row
from .schema import SchemaError, parse_object
from .strict_prompts import STRICT_JUDGE, UNTRUSTED, GENERATOR, ORACLE_AUDIT

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/CodeAlpaca-20k/code_alpaca_20k_case5_logic.json'
LEDGER=ROOT/'outputs/llm_judge/case5_strict_tests.jsonl'
VERSION='strict-independent-tests-v1'


def strings(value):
    return isinstance(value,list) and len(value)<=30 and all(isinstance(s,str) and len(s)<=8000 for s in value)


def validate_judge(value):
    keys={'verdict','error_type','requirements','reason','counterexample','confidence'}
    if not isinstance(value,dict) or set(value)!=keys:
        raise SchemaError('Strict judge schema mismatch')
    if value['verdict'] not in ('PASS','FAIL','REVIEW') or value['error_type'] not in ('NONE','SEMANTIC_MISMATCH','RUNTIME_ERROR','LOGIC_ERROR','BOUNDARY_ERROR','AMBIGUOUS'):
        raise SchemaError('Invalid strict verdict or error type')
    if not strings(value['requirements']) or not isinstance(value['reason'],str):
        raise SchemaError('Invalid requirements/reason')
    if type(value['confidence']) not in (int,float) or not 0<=value['confidence']<=1:
        raise SchemaError('Invalid self-reported confidence')
    counter=value['counterexample']
    if not isinstance(counter,dict) or set(counter)!={'input','expected_output','predicted_actual_output'} or any(not isinstance(v,str) for v in counter.values()):
        raise SchemaError('Invalid predicted counterexample')
    if value['verdict']=='FAIL' and (value['error_type'] in ('NONE','AMBIGUOUS') or not value['reason'].strip()):
        raise SchemaError('FAIL requires a concrete error')
    return value


def validate_plan(value):
    if not isinstance(value,dict) or set(value)!={'status','requirements','parameters','interface','observe','reason','tests'}:
        raise SchemaError('Test generator schema mismatch')
    if value['status'] not in ('READY','REVIEW') or not strings(value['requirements']) or not strings(value['parameters']):
        raise SchemaError('Invalid test contract')
    if len(set(value['parameters']))!=len(value['parameters']):
        raise SchemaError('Duplicate semantic parameter names')
    if value['interface'] not in ('function','program','class') or value['observe'] not in ('result','stdout','attributes','last_return','mutated_input') or not isinstance(value['reason'],str):
        raise SchemaError('Unsupported interface/observation')
    if not isinstance(value['tests'],list) or len(value['tests'])>5 or (value['status']=='READY' and not value['tests']):
        raise SchemaError('READY needs 1-5 concrete tests')
    for test in value['tests']:
        required={'name','inputs','stdin','operations','expected','comparison','expect_error','basis'}
        if not isinstance(test,dict) or not required<=set(test) or set(test)-required-{'tolerance'}:
            raise SchemaError('Test fields mismatch')
        if not isinstance(test['inputs'],list) or len(test['inputs'])!=len(value['parameters']):
            raise SchemaError('Semantic argument arity mismatch')
        if not all(isinstance(test[k],str) for k in ('name','stdin','basis')) or test['comparison'] not in ('exact','unordered','contains','approx'):
            raise SchemaError('Invalid concrete test')
        if test['expect_error'] is not None and (not isinstance(test['expect_error'],str) or not test['expect_error'].isidentifier()):
            raise SchemaError('Invalid exception expectation')
        if test['comparison']=='contains' and test['expected'] in ([],{},''):
            raise SchemaError('Vacuous property test')
        if not isinstance(test['operations'],list) or len(test['operations'])>12:
            raise SchemaError('Invalid object operation list')
        for op in test['operations']:
            if not isinstance(op,dict) or set(op)!={'method','args','kwargs'} or not isinstance(op['method'],str) or not op['method'].isidentifier() or not isinstance(op['args'],list) or not isinstance(op['kwargs'],dict):
                raise SchemaError('Invalid object operation')
        if 'tolerance' in test and (type(test['tolerance']) not in (int,float) or not 0<=test['tolerance']<=1):
            raise SchemaError('Invalid numeric tolerance')
    if len(json.dumps(value,allow_nan=False))>80000:
        raise SchemaError('Test contract exceeds size limit')
    return value


def generation_messages(items):
    # This is the only path to oracle generation: there is no Output field,
    # candidate signature, predicted candidate result, or judge conclusion.
    records=[{'id':i,'instruction':row['instruction'],'input':row['input']} for i,row in items]
    return [{'role':'system','content':UNTRUSTED+'\n'+GENERATOR+'\nFor this batch return {"results":[{"id":integer, ...all required fields...}]}. Cover every ID exactly once.'},
            {'role':'user','content':json.dumps({'records':records},ensure_ascii=False)}]


def judge_messages(items, single=False):
    if single:
        row=items[0][1]
        return [{'role':'system','content':STRICT_JUDGE+'\n'+UNTRUSTED},
                {'role':'user','content':f"Instruction:\n{row['instruction']}\n\nInput:\n{row['input']}\n\nOutput:\n{row['output']}"}]
    return [{'role':'system','content':STRICT_JUDGE+'\n'+UNTRUSTED+'\nFor this batch return {"results":[{"id":integer, ...the exact per-record fields above...}]}. Review each ID independently; do not omit PASS records.'},
            {'role':'user','content':json.dumps({'records':[dict(id=i,**row) for i,row in items]},ensure_ascii=False)}]


def api_batch(stage,items,config,depth=0,single=False,repair=False):
    messages=generation_messages(items) if stage=='generate' else judge_messages(items,single)
    if repair:
        messages.append({'role':'user','content':'The previous attempt did not conform to the required JSON schema. Return ONLY the requested JSON envelope, with every required field, including status for every generated contract. Do not use Markdown. All counterexample fields must be strings (empty strings are allowed). Keep reasons concise.'})
    try:
        content,usage=Client(config).complete(messages)
        value=parse_object(content)
        if single:
            objects=[dict(id=items[0][0],**value)]
        else:
            if set(value)!={'results'} or not isinstance(value['results'],list):
                raise SchemaError('Missing batch results')
            objects=value['results']
        ids=[i for i,_ in items]
        if any(not isinstance(v,dict) or type(v.get('id')) is not int for v in objects) or sorted(v['id'] for v in objects)!=sorted(ids):
            raise SchemaError('Batch IDs do not match')
        by_id={v['id']:v for v in objects};out=[]
        for i,row in items:
            v={k:x for k,x in by_id[i].items() if k!='id'}
            validate_plan(v) if stage=='generate' else validate_judge(v)
            out.append({'source_index':i,'completed':True,'result':v,'usage':usage if i==ids[0] else {},
                        'oracle_answer_blind':stage=='generate'})
        return out
    except (APIError,SchemaError,ValueError,RecursionError) as error:
        if len(items)>1 and depth<2 and (isinstance(error,(SchemaError,ValueError)) or 'finish normally' in str(error) or 'RemoteDisconnected' in str(error)):
            mid=len(items)//2
            return api_batch(stage,items[:mid],config,depth+1)+api_batch(stage,items[mid:],config,depth+1)
        if not repair and isinstance(error,(SchemaError,ValueError)):
            return api_batch(stage,items,config,depth,single,True)
        return [{'source_index':i,'completed':False,'result':None,'error':str(error),'oracle_answer_blind':stage=='generate'} for i,_ in items]


ALIASES=[{'arr','array','arrays','nums','numbers','values','sequence','seq','lst','list','items','data'},
         {'s','str','string','text','word','sentence','inputstring'},
         {'n','num','number','integer','value','x'}, {'target','key','element','item','searchvalue'},
         {'a','first','firstnumber','num1','number1','s1','str1','string1','left'},
         {'b','second','secondnumber','num2','number2','s2','str2','string2','right'}]


def name_score(a,b):
    a,b=re.sub(r'[^a-z0-9]','',a.lower()),re.sub(r'[^a-z0-9]','',b.lower())
    for prefix in ('input','given','my'):
        if a.startswith(prefix) and len(a)>len(prefix):a=a[len(prefix):]
        if b.startswith(prefix) and len(b)>len(prefix):b=b[len(prefix):]
    if a==b:return 3
    return 1 if any(a in group and b in group for group in ALIASES) else 0


def argument_order(names,parameters,defaults=0):
    if not len(names)-defaults<=len(parameters)<=len(names):return None
    if not parameters:return [],'no_arguments'
    order=[];used=set()
    for name in names[:len(parameters)]:
        scores=[name_score(name,p) if j not in used else -1 for j,p in enumerate(parameters)]
        best=max(scores)
        if best<=0 or scores.count(best)!=1:
            return list(range(len(parameters))),'positional_inferred'
        j=scores.index(best);order.append(j);used.add(j)
    return order,'semantic_name_match'


def binding(row,plan):
    tree=ast.parse(row['output']);parameters=plan['parameters']
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    if plan['interface']=='class':
        named=[n for n in classes if re.search(r'\b'+re.escape(n.name)+r'\b',row['instruction'],re.I)]
        candidates=named if len(named)==1 else classes
        if len(candidates)!=1:return {'status':'REVIEW','reason':'Ambiguous/unsupported class interface'}
        cls=candidates[0];init=next((n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__'),None)
        names=[a.arg for a in init.args.args if a.arg!='self'] if init else []
        mapped=argument_order(names,parameters,len(init.args.defaults) if init else 0)
        if not mapped:return {'status':'REVIEW','reason':'Constructor arguments cannot be mapped'}
        return {'status':'BOUND','kind':'class','entry':cls.name,'argument_order':mapped[0],'mapping':mapped[1],'signature':names}
    candidates=[]
    for fn in functions:
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:continue
        names=[a.arg for a in fn.args.posonlyargs+fn.args.args]
        if any(name in ('self','cls') for name in names):continue
        mapped=argument_order(names,parameters,len(fn.args.defaults))
        if mapped:candidates.append((fn,mapped,names))
    if len(candidates)>1:
        names={fn.name for fn,_,_ in candidates}
        called={n.func.id for fn,_,_ in candidates for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id!=fn.name and n.func.id in names}
        roots=[entry for entry in candidates if entry[0].name not in called]
        if len(roots)==1:candidates=roots
        else:
            explicit=[entry for entry in candidates if re.search(r'\b'+re.escape(entry[0].name)+r'\b',row['instruction'],re.I)]
            if len(explicit)==1:candidates=explicit
    if len(candidates)==1:
        fn,mapped,names=candidates[0]
        return {'status':'BOUND','kind':'function','entry':fn.name,'argument_order':mapped[0],'mapping':mapped[1],'signature':names,
                'allow_mutation_result':not bool(re.search(r'\breturns?\b',row['instruction'],re.I))}
    if functions or classes:return {'status':'REVIEW','reason':'No unique callable with compatible semantic arguments'}
    assigned=[]
    for node in tree.body:
        if isinstance(node,ast.Assign):assigned.extend(t.id for t in node.targets if isinstance(t,ast.Name))
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name):assigned.append(node.target.id)
    used={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}-set(dir(builtins))
    try:
        context_tree=ast.parse(row['input'])
        context_names=[n.targets[0].id for n in context_tree.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)]
    except SyntaxError:context_names=[]
    pool=list(dict.fromkeys(context_names+assigned+sorted(used)))
    targets=[]
    for parameter in parameters:
        exact=[p for p in pool if name_score(p,parameter)==3]
        aliases=[p for p in pool if name_score(p,parameter)>0]
        chosen=exact[0] if len(exact)==1 else aliases[0] if len(aliases)==1 else None
        if chosen is None:return {'status':'REVIEW','reason':'Cannot unambiguously bind program input variables'}
        targets.append(chosen)
    fixture_inputs=set()
    try:
        fixture_values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(row['input']).body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    except (SyntaxError,ValueError,TypeError):fixture_values={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            try:
                if name in targets and name in fixture_values and ast.literal_eval(node.value)==fixture_values[name]:fixture_inputs.add(name)
            except (ValueError,TypeError):pass
    return {'status':'BOUND','kind':'program','entry':None,'argument_order':list(range(len(parameters))),
            'mapping':'program_variable_names','signature':targets,'input_names':targets,
            'output_name':assigned[-1] if assigned else None,
            'multiple_unobserved_outputs':len({name for name in assigned if name not in fixture_inputs and not any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id==name for n in ast.walk(tree))})>1}


def load_log(path,source_hash,run_id):
    latest={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r.get('source_sha256')!=source_hash or r.get('run_id')!=run_id:raise ValueError('Ledger source/prompt/configuration mismatch')
            latest[(r['stage'],r['source_index'])]=r
    return latest


def append_records(path,records,stage,source,source_hash,run_id,model):
    with path.open('a',encoding='utf-8',newline='\n') as stream:
        for r in records:
            i=r['source_index'];r.update(tool='codereason_strict_test_judge',stage=stage,source_number=i+1,
                source_sha256=source_hash,record_sha256=digest(source[i]),run_id=run_id,version=VERSION,
                model=model,timestamp_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(r,ensure_ascii=False)+'\n')


def run_api_stage(stage,pending,config,batch_size,workers,log,source,source_hash,run_id,single=False):
    buckets=[pending[i:i+batch_size] for i in range(0,len(pending),batch_size)]
    print(json.dumps({'stage':stage,'pending':len(pending),'batches':len(buckets),'workers':workers}),flush=True)
    done=0;counts=Counter();consecutive_errors=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        iterator=iter(buckets);active={}
        def submit():
            bucket=next(iterator,None)
            if bucket is not None:active[pool.submit(api_batch,stage,bucket,config,0,single)]=True
        for _ in range(workers):submit()
        while active:
            ready,_=wait(active,return_when=FIRST_COMPLETED)
            for future in ready:
                active.pop(future);records=future.result()
                append_records(log,records,stage,source,source_hash,run_id,config.model)
                consecutive_errors=consecutive_errors+1 if not any(r['completed'] for r in records) else 0
                for r in records:counts[(r['result'].get('verdict') or r['result'].get('status')) if r['result'] else 'API_OR_SCHEMA_ERROR']+=1
                done+=len(records)
                if consecutive_errors<5:submit()
                print(json.dumps({'stage':stage,'written':done,'total':len(pending),'statuses':dict(counts)}),flush=True)
    if done!=len(pending):raise RuntimeError('Repeated API errors; source unchanged and ledger resumable')


def main(argv=None):
    p=argparse.ArgumentParser(description='Strict Judge and independently generated executable tests')
    p.add_argument('--stage',choices=['judge','generate','execute','validate','confirm','summary','apply'],default='summary')
    p.add_argument('--input',type=Path,default=SOURCE);p.add_argument('--log',type=Path,default=LEDGER)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--workers',type=int,default=32);p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--single',action='store_true',help='Use the exact single-record judge prompt (pilot)')
    p.add_argument('--indices',help='Optional comma-separated one-based source rows for a pilot')
    p.add_argument('--system-proxy',action='store_true',help='Use the system HTTP proxy (default: direct HTTPS)')
    args=p.parse_args(argv)
    if not 1<=args.workers<=32 or not 1<=args.batch_size<=8 or args.limit<0:raise ValueError('Invalid limits')
    if args.single and args.stage!='judge':raise ValueError('--single is for Judge experiments only')
    load_env(Path(__file__).with_name('.env'));config=replace(Config.from_env(),thinking='disabled',stream=True,use_system_proxy=args.system_proxy,max_output_tokens=6000)
    config.validate_api();before=args.input.read_bytes();source=[validate_row(r) for r in json.loads(before)]
    source_hash=hashlib.sha256(before).hexdigest()
    run_id=digest({'source':source_hash,'config':config.public(),'prompts':[STRICT_JUDGE,UNTRUSTED,GENERATOR,ORACLE_AUDIT],'version':VERSION})
    args.log.parent.mkdir(parents=True,exist_ok=True);latest=load_log(args.log,source_hash,run_id)
    if args.stage in ('judge','generate'):
        pending=[(i,row) for i,row in enumerate(source) if not latest.get((args.stage,i),{}).get('completed')]
        if args.indices:
            selected={int(n)-1 for n in args.indices.split(',')}
            if not selected or min(selected)<0 or max(selected)>=len(source):raise ValueError('Source index out of range')
            pending=[item for item in pending if item[0] in selected]
        if args.limit:pending=pending[:args.limit]
        run_api_stage(args.stage,pending,config,1 if args.single else args.batch_size,args.workers,args.log,source,source_hash,run_id,args.single)
    elif args.stage=='execute':
        from .test_runtime import execute_plans
        selected={int(n)-1 for n in args.indices.split(',')} if args.indices else None
        execute_plans(source,latest,args.log,source_hash,run_id,config.model,selected)
    elif args.stage=='validate':
        from .test_runtime import validate_failures
        validate_failures(source,latest,args.log,source_hash,run_id,config,args.workers)
    elif args.stage=='confirm':
        from .evidence_review import confirm_failures
        confirm_failures(source,latest,args.log,source_hash,run_id,config,args.workers)
    latest=load_log(args.log,source_hash,run_id)
    from .test_runtime import decisions
    remove,summary=decisions(source,latest)
    summary.update(source_rows=len(source),retained=len(source)-len(remove),excluded=len(remove),source_sha256=source_hash)
    if args.stage=='apply':
        if not all(('judge',i) in latest and ('generate',i) in latest and ('execute',i) in latest for i in range(len(source))):
            raise ValueError('Every source row must be reviewed, considered for tests and processed by the executor before applying')
        if not all(('validate',i) in latest for i in range(len(source)) if latest[('execute',i)].get('status')=='FAIL'):
            raise ValueError('Every execution failure requires an independent oracle/binding review')
        from .evidence_review import eligible
        if not all(('confirm',i) in latest for i in range(len(source)) if eligible(latest,i)):
            raise ValueError('Every approved failing test requires a final review of the original code and harness assumptions')
        for (stage,i),r in latest.items():
            if i>=0 and r['record_sha256']!=digest(source[i]):raise ValueError('Source record mismatch')
        if args.input.read_bytes()!=before:raise ValueError('Source changed during review')
        # Preserve exact excluded records in the operational audit ledger, not
        # as another training JSON or iteration of this Case.
        append_records(args.log,[{'source_index':i,'completed':True,'decision':'exclude','original_record':source[i],
                                  'executed_test_indices':latest[('confirm',i)]['result']['accepted_test_indices'],
                                  'reason':latest[('confirm',i)]['result'].get('reason','Executed counterexample independently confirmed')}
                                 for i in sorted(remove)],'decision',source,source_hash,run_id,config.model)
        kept=[r for i,r in enumerate(source) if i not in remove];tmp=args.input.with_suffix('.json.partial')
        tmp.write_text(json.dumps(kept,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        assert json.loads(tmp.read_bytes())==kept
        os.replace(tmp,args.input)
        summary.update(applied=True,excluded_source_numbers=[i+1 for i in sorted(remove)],output_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest())
        event=dict(summary,tool='codereason_strict_test_judge',stage='applied',source_index=-1,source_sha256=source_hash,run_id=run_id,
                   version=VERSION,model=config.model,timestamp_utc=datetime.now(timezone.utc).isoformat())
        with args.log.open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
