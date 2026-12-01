"""Sandbox driver for independently generated JSON test cases.

Runner, candidate code and tests are passed through stdin and run in memory.
No host mounts, API environment, workspace or Docker socket enter the container.
"""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import uuid

IMAGE='sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534'
SAFE={'__future__','math','collections','itertools','functools','heapq','bisect','statistics','re','string','typing','operator','random','decimal','fractions','array','copy','json','datetime','calendar','hashlib','textwrap','types'}


class EnvironmentUnavailable(Exception):pass


class Capture(io.StringIO):
    def write(self,text):
        if self.tell()+len(text)>65536:raise EnvironmentUnavailable('output limit')
        return super().write(text)


def plain(value):
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    if isinstance(value,(list,tuple)):return [plain(x) for x in value]
    if isinstance(value,set):return {'__set__':[plain(x) for x in value]}
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    return repr(value)[:2000]


def equivalent(actual,expected,mode='exact',tolerance=1e-8):
    if isinstance(actual,dict) and any(not isinstance(k,str) for k in actual):
        raise EnvironmentUnavailable('JSON oracle cannot distinguish non-string dictionary keys')
    if mode=='approx':
        if isinstance(actual,str) and isinstance(expected,str):
            try:actual,expected=float(actual),float(expected)
            except ValueError:raise EnvironmentUnavailable('non-numeric approximate stdout oracle')
        if type(actual) in (int,float) and type(expected) in (int,float):return math.isclose(actual,expected,rel_tol=tolerance,abs_tol=tolerance)
        if isinstance(actual,(list,tuple)) and isinstance(expected,list) and len(actual)==len(expected):return all(equivalent(a,b,mode,tolerance) for a,b in zip(actual,expected))
        return False
    if mode=='unordered':
        if not isinstance(actual,(list,tuple,set)) or not isinstance(expected,list):return False
        encode=lambda value:json.dumps(plain(value),sort_keys=True,ensure_ascii=True)
        return Counter(map(encode,actual))==Counter(map(encode,expected))
    if mode=='contains':
        if isinstance(actual,dict) and isinstance(expected,dict):return all(k in actual and equivalent(actual[k],v) for k,v in expected.items())
        if isinstance(actual,str) and isinstance(expected,str):return expected in actual
        if isinstance(actual,(list,tuple,set)) and isinstance(expected,list):
            encode=lambda value:json.dumps(plain(value),sort_keys=True,ensure_ascii=True)
            return not (Counter(map(encode,expected))-Counter(map(encode,actual)))
        return False
    if type(expected) is bool:return type(actual) is bool and actual==expected
    if isinstance(expected,list):return isinstance(actual,(list,tuple)) and len(actual)==len(expected) and all(equivalent(a,b) for a,b in zip(actual,expected))
    if isinstance(expected,dict):return isinstance(actual,dict) and set(actual)==set(expected) and all(equivalent(actual[k],v) for k,v in expected.items())
    return actual==expected


def check_imports(tree):
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            roots=[a.name.split('.')[0] for a in n.names] if isinstance(n,ast.Import) else [(n.module or '').split('.')[0]]
            if any(root not in SAFE for root in roots):raise EnvironmentUnavailable('unsupported dependency')


def literal_context(text):
    values={}
    try:
        tree=ast.parse(text)
        for n in tree.body:
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                try:values[n.targets[0].id]=ast.literal_eval(n.value)
                except (ValueError,TypeError):pass
    except SyntaxError:pass
    return values


def setup_context(text,env):
    try:tree=ast.parse(text)
    except SyntaxError:return
    nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef,ast.Assign,ast.AnnAssign))]
    try:
        check_imports(ast.Module(body=nodes,type_ignores=[]))
        for node in nodes:
            try:exec(compile(ast.Module(body=[node],type_ignores=[]),'<provided-context>','exec'),env)
            except (NameError,SyntaxError):pass
    except (ImportError,ModuleNotFoundError):raise EnvironmentUnavailable('context dependency unavailable')


def callable_setup(tree,env):
    declarations=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
    exec(compile(ast.Module(body=declarations,type_ignores=[]),'<candidate-definitions>','exec'),env)
    names={n.name for n in declarations if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    for n in tree.body:
        if isinstance(n,(ast.Assign,ast.AnnAssign)):
            if any(isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id in names for c in ast.walk(n)):continue
            try:exec(compile(ast.Module(body=[n],type_ignores=[]),'<candidate-globals>','exec'),env)
            except NameError:pass


def printed_value(text,expected,observe):
    if observe=='stdout' or isinstance(expected,str):return text.rstrip('\r\n')
    stripped=text.strip()
    try:return ast.literal_eval(stripped)
    except (ValueError,SyntaxError):
        lines=[line for line in text.splitlines() if line.strip()]
        try:
            values=[ast.literal_eval(line) for line in lines]
            return values if len(values)!=1 or isinstance(expected,list) else values[0]
        except (ValueError,SyntaxError):raise EnvironmentUnavailable('printed result format cannot be mapped')


def execute_one(task,test):
    bound,plan=task['binding'],task['plan'];expected=test['expected'];observe=plan['observe']
    env={'__name__':'__main__' if bound['kind']=='program' else '__candidate__'}
    stream=Capture();stdin=iter(test['stdin'].splitlines());tree=ast.parse(task['code']);check_imports(tree)
    def fake_input(prompt=''):
        if '\\n' in test['stdin'] and '\n' not in test['stdin']:raise EnvironmentUnavailable('stdin contains literal escapes instead of line breaks')
        try:return next(stdin)
        except StopIteration:raise EnvironmentUnavailable('stdin was not sufficiently specified')
    import builtins
    env['__builtins__']=dict(vars(builtins),input=fake_input)
    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(Capture()):
        setup_context(task['context'],env)
        stream.seek(0);stream.truncate(0)
        values=json.loads(json.dumps(test['inputs']));args=[values[i] for i in bound['argument_order']]
        if bound['kind'] in ('function','class'):
            callable_setup(tree,env)
            stream.seek(0);stream.truncate(0)
            if bound['kind']=='function':
                actual=env[bound['entry']](*args)
                if observe=='mutated_input':actual=args[0] if args else None
                elif observe=='attributes' and isinstance(expected,dict):actual={key:getattr(actual,key) for key in expected}
                elif observe=='stdout':
                    if not stream.getvalue() and actual is not None:raise EnvironmentUnavailable('stdout oracle incompatible with returned callable result')
                    actual=stream.getvalue().rstrip('\r\n')
                elif actual is None and stream.getvalue():actual=printed_value(stream.getvalue(),expected,observe)
                elif actual is None and isinstance(expected,list) and bound.get('allow_mutation_result') and args:actual=args[0]
            else:
                obj=env[bound['entry']](*args);last=None
                for op in test['operations']:
                    if op['method'].startswith('_') and op['method'] not in ('__str__','__len__','__add__','__sub__'):
                        raise EnvironmentUnavailable('unsupported object operation')
                    last=getattr(obj,op['method'])(*op['args'],**op['kwargs'])
                if observe=='attributes' and isinstance(expected,dict):actual={key:getattr(obj,key) for key in expected}
                elif observe=='stdout':actual=stream.getvalue().rstrip('\r\n')
                else:actual=last
        else:
            fixtures=literal_context(task['context'])
            try:raw_fixture=ast.literal_eval(task['context'])
            except (ValueError,SyntaxError):raw_fixture=None
            input_values=dict(zip(bound['input_names'],args));env.update(input_values)
            nodes=[]
            for n in tree.body:
                skip=False
                if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in input_values:
                    name=n.targets[0].id
                    try:
                        value=ast.literal_eval(n.value)
                        skip=(name in fixtures and value==fixtures[name]) or (len(input_values)==1 and raw_fixture is not None and value==raw_fixture)
                    except (ValueError,TypeError):pass
                if not skip:nodes.append(n)
            exec(compile(ast.Module(body=nodes,type_ignores=[]),'<candidate-program>','exec'),env)
            if observe=='stdout':actual=stream.getvalue().rstrip('\r\n')
            elif stream.getvalue():actual=printed_value(stream.getvalue(),expected,observe)
            elif isinstance(expected,dict) and all(key in env for key in expected):actual={key:env[key] for key in expected}
            elif bound.get('multiple_unobserved_outputs'):raise EnvironmentUnavailable('multiple output variables cannot be mapped unambiguously')
            elif bound['output_name'] and bound['output_name'] in env:actual=env[bound['output_name']]
            else:raise EnvironmentUnavailable('result variable cannot be observed')
    if isinstance(actual,(type(iter([])),type((i for i in [])))):
        actual=list(itertools.islice(actual,2049))
        if len(actual)>2048:raise EnvironmentUnavailable('iterator observation limit')
    if len(repr(actual))>12000:raise EnvironmentUnavailable('result exceeds observation limit')
    if observe=='stdout' and isinstance(actual,str) and isinstance(expected,str):
        actual=actual.rstrip('\r\n');expected=expected.rstrip('\r\n')
    passed=not test['expect_error'] and equivalent(actual,expected,test['comparison'],test.get('tolerance',1e-8))
    return {'status':'PASS' if passed else 'FAIL','actual':plain(actual),'stdout':stream.getvalue()[:4000],
            'expected':expected,'inputs':test['inputs'],'comparison':test['comparison'],'reason':'comparison'}


def worker(task):
    import resource
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(4,4));resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    results=[]
    for i,test in enumerate(task['plan']['tests']):
        try:result=execute_one(task,test)
        except (EnvironmentUnavailable,ImportError,ModuleNotFoundError,PermissionError,MemoryError,NameError) as e:
            result={'status':'REVIEW','reason':type(e).__name__,'detail':str(e)[:500]}
        except Exception as e:
            expected_error=test['expect_error']
            result={'status':'PASS' if expected_error==type(e).__name__ else 'FAIL','reason':'runtime_exception',
                    'exception':type(e).__name__,'actual':repr(e)[:1000], 'expected':test['expected'],'inputs':test['inputs']}
        result['test_index']=i;result['name']=test['name'];results.append(result)
    status='FAIL' if any(r['status']=='FAIL' for r in results) else 'REVIEW' if any(r['status']=='REVIEW' for r in results) else 'PASS'
    return {'source_index':task['source_index'],'completed':True,'status':status,'tests':results,
            'execution_verified':True,'binding':task['binding'],'oracle_answer_blind':True}


def container_main():
    tasks=json.load(sys.stdin)
    runner_source=globals().get('RUNNER_SOURCE') or Path(__file__).read_text(encoding='utf-8')
    def run(task):
        try:
            p=subprocess.run([sys.executable,'-I','-c',runner_source,'--worker'],input=json.dumps(task),text=True,capture_output=True,timeout=5)
            result=json.loads(p.stdout) if p.returncode==0 else {'status':'REVIEW','reason':'worker_resource_exit','execution_verified':False}
        except subprocess.TimeoutExpired:result={'status':'REVIEW','reason':'timeout_not_correctness_failure','execution_verified':False}
        except (ValueError,OSError):result={'status':'REVIEW','reason':'worker_protocol','execution_verified':False}
        return dict(result,source_index=task['source_index'],completed=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(run,tasks):print(json.dumps(result,ensure_ascii=True,allow_nan=False),flush=True)


def sandbox(tasks):
    name='codereason-tests-'+uuid.uuid4().hex
    bootstrap="import json,sys,io; p=json.load(sys.stdin); s=p['runner']; sys.stdin=io.StringIO(json.dumps(p['tasks'])); exec(compile(s,'<sandbox-runner>','exec'),{'__name__':'__main__','__file__':'<in-memory-runner>','RUNNER_SOURCE':s})"
    command=['docker','run','-i','--rm','--name',name,'--label','org.codereason.role=dataset-test','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
             '--user','65534:65534','--memory','768m','--memory-swap','768m','--cpus','2','--pids-limit','64',
             IMAGE,'python','-I','-c',bootstrap]
    p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    try:
        out,err=p.communicate(json.dumps({'runner':Path(__file__).read_text(encoding='utf-8'),'tasks':tasks},ensure_ascii=True),timeout=max(120,len(tasks)*6))
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        try:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=30)
        finally:p.kill();p.communicate()
        raise
    if p.returncode:raise RuntimeError('Docker test runner failed: '+err[-1500:])
    results=[json.loads(line) for line in out.splitlines() if line]
    assert sorted(r['source_index'] for r in results)==sorted(t['source_index'] for t in tasks)
    return results


def execute_plans(source,latest,log,source_hash,run_id,model,selected=None):
    from .strict_review import binding,append_records,digest
    tasks=[];unverified=[]
    runner_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata={}
    invalidations={'validate':[],'confirm':[]}
    for i,row in enumerate(source):
        if selected is not None and i not in selected:continue
        generated=latest.get(('generate',i));plan=generated.get('result') if generated else None
        bound=binding(row,plan) if plan and plan['status']=='READY' else None
        metadata[i]={'plan_sha256':digest(plan),'runner_sha256':runner_hash,'binding_sha256':digest(bound)}
        cached=latest.get(('execute',i),{})
        if all(cached.get(k)==v for k,v in metadata[i].items()):continue
        for stage in invalidations:
            if (stage,i) in latest:invalidations[stage].append({'source_index':i,'completed':False,'result':None,'reason':'Execution or binding changed; review must be repeated'})
        if not plan or plan['status']!='READY':
            unverified.append(dict(source_index=i,completed=True,status='REVIEW',reason='No reliable independent test oracle',execution_verified=False,**metadata[i]));continue
        if bound['status']!='BOUND':
            unverified.append(dict(source_index=i,completed=True,status='REVIEW',reason=bound['reason'],execution_verified=False,binding=bound,**metadata[i]));continue
        tasks.append({'source_index':i,'code':row['output'],'context':row['input'],'plan':plan,'binding':bound})
    for stage,records in invalidations.items():append_records(log,records,stage,source,source_hash,run_id,model)
    append_records(log,unverified,'execute',source,source_hash,run_id,model)
    print(json.dumps({'execution_tasks':len(tasks),'unverifiable_kept':len(unverified)}),flush=True)
    # Checkpoint small chunks, so interruption never repeats thousands of tests.
    for start in range(0,len(tasks),200):
        results=sandbox(tasks[start:start+200])
        for r in results:r.update(metadata[r['source_index']])
        append_records(log,results,'execute',source,source_hash,run_id,model)
        print(json.dumps({'executed':min(start+200,len(tasks)),'total':len(tasks),'statuses':dict(Counter(r['status'] for r in results))}),flush=True)


def audit_messages(row,plan,bound,failed):
    from .strict_prompts import UNTRUSTED,ORACLE_AUDIT
    payload={'instruction':row['instruction'],'input':row['input'],'test_contract':plan,
             'binding_signatures_only':bound,'requested_test_indices':failed}
    return [{'role':'system','content':UNTRUSTED+'\n'+ORACLE_AUDIT+'\nReturn JSON only.'},
            {'role':'user','content':json.dumps(payload,ensure_ascii=False)}]


def validate_failures(source,latest,log,source_hash,run_id,config,workers):
    from .strict_review import ORACLE_AUDIT,UNTRUSTED,Client,parse_object,SchemaError,APIError,append_records
    from concurrent.futures import as_completed
    pending=[i for i in range(len(source)) if latest.get(('execute',i),{}).get('status')=='FAIL' and not latest.get(('validate',i),{}).get('completed')]
    print(json.dumps({'independent_oracle_audits':len(pending)}),flush=True)
    def run(i):
        executed=latest[('execute',i)];failed=[t['test_index'] for t in executed['tests'] if t['status']=='FAIL']
        plan=latest[('generate',i)]['result']
        # No Output, candidate code, actual output, or judge verdict is sent.
        try:
            content,usage=Client(config).complete(audit_messages(source[i],plan,executed['binding'],failed))
            result=parse_object(content)
            if set(result)!={'results'} or not isinstance(result['results'],list):raise SchemaError('Invalid oracle audit envelope')
            if sorted(t.get('test_index',-1) for t in result['results'])!=sorted(failed):raise SchemaError('Oracle audit indices mismatch')
            for t in result['results']:
                if set(t)!={'test_index','verdict','reason'} or t['verdict'] not in ('VALID','INVALID','REVIEW') or not isinstance(t['reason'],str):raise SchemaError('Invalid oracle audit')
            return {'source_index':i,'completed':True,'result':result,'usage':usage,'oracle_answer_blind':True,'candidate_results_hidden':True}
        except (APIError,SchemaError,ValueError,TypeError) as e:
            return {'source_index':i,'completed':False,'result':None,'error':str(e),'oracle_answer_blind':True}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,i) for i in pending]
        for n,future in enumerate(as_completed(futures),1):
            record=future.result();append_records(log,[record],'validate',source,source_hash,run_id,config.model)
            if n%20==0 or n==len(pending):print(json.dumps({'oracle_audited':n,'total':len(pending)}),flush=True)


def decisions(source,latest):
    removed=set();overridden=0
    for i,row in enumerate(source):
        run=latest.get(('execute',i),{});audit=latest.get(('validate',i),{});judge=latest.get(('judge',i),{}).get('result')
        if run.get('status')!='FAIL' or not audit.get('completed'):continue
        confirmation=latest.get(('confirm',i),{})
        if not confirmation.get('completed') or confirmation.get('result',{}).get('verdict')!='FAIL':continue
        valid={r['test_index'] for r in audit['result']['results'] if r['verdict']=='VALID'}
        valid&=set(confirmation['result']['accepted_test_indices'])
        if any(t['status']=='FAIL' and t['test_index'] in valid for t in run['tests']):
            if latest.get(('manual_review',i),{}).get('decision')=='keep':continue
            removed.add(i)
            if judge and judge['verdict']=='PASS':overridden+=1
    summary={'judge':dict(Counter(latest.get(('judge',i),{}).get('result',{}).get('verdict','UNAVAILABLE') if latest.get(('judge',i),{}).get('result') else 'UNAVAILABLE' for i in range(len(source)))),
             'test_generation':dict(Counter(latest.get(('generate',i),{}).get('result',{}).get('status','UNAVAILABLE') if latest.get(('generate',i),{}).get('result') else 'UNAVAILABLE' for i in range(len(source)))),
             'execution':dict(Counter(latest.get(('execute',i),{}).get('status','NOT_RUN') for i in range(len(source)))),
             'actual_tests':sum(len(latest.get(('execute',i),{}).get('tests',[])) for i in range(len(source))),
             'judge_PASS_overridden_by_valid_execution_FAIL':overridden,
             'evidence_review':dict(Counter(r['result']['verdict'] if r.get('completed') else 'UNAVAILABLE' for (stage,_),r in latest.items() if stage=='confirm')),
             'manual_kept':sum(stage=='manual_review' and r.get('decision')=='keep' for (stage,_),r in latest.items())}
    return removed,summary


if __name__=='__main__':
    if '--worker' in sys.argv:
        try:result=worker(json.load(sys.stdin))
        except Exception as e:result={'status':'REVIEW','completed':True,'reason':'worker_setup_'+type(e).__name__,'execution_verified':False}
        print(json.dumps(result,ensure_ascii=True,allow_nan=False))
    else:container_main()
