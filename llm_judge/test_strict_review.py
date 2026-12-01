"""Offline contracts and Docker integration for independent executable tests."""
import copy
import json
import unittest
import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
from .client import Client
from .config import Config
from .strict_review import generation_messages, judge_messages, binding, validate_plan, validate_judge
from .test_runtime import audit_messages, decisions, equivalent, sandbox, EnvironmentUnavailable
from .evidence_review import evidence_messages
from . import strict_review as pipeline


def plan(inputs,expected,parameters=None,comparison='exact'):
    return {'status':'READY','requirements':['Implement the requested computation'],
            'parameters':parameters or ['text'],'interface':'function','observe':'result','reason':'explicit contract',
            'tests':[{'name':'independent example','inputs':inputs,'stdin':'','operations':[],
                      'expected':expected,'comparison':comparison,'expect_error':None,'basis':'independent oracle'}]}


class StrictContracts(unittest.TestCase):
    def test_apply_preserves_order_and_unknown_rows_and_refuses_reuse(self):
        rows=[{'instruction':f'Task {i}','input':'','output':f'def f{i}(s):\n\treturn s\n'} for i in range(3)]
        c=Config(base_url='https://example.invalid',model='test',api_key='private-test-value',thinking='disabled',stream=True,use_system_proxy=False,max_output_tokens=6000)
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory)/'case.json';log=Path(directory)/'audit.jsonl';data.write_text(json.dumps(rows),encoding='utf-8')
            before=data.read_bytes();sha=hashlib.sha256(before).hexdigest()
            rid=pipeline.digest({'source':sha,'config':c.public(),'prompts':[pipeline.STRICT_JUDGE,pipeline.UNTRUSTED,pipeline.GENERATOR,pipeline.ORACLE_AUDIT],'version':pipeline.VERSION})
            append=lambda records,stage:pipeline.append_records(log,records,stage,rows,sha,rid,c.model)
            append([{'source_index':i,'completed':True,'result':{'verdict':'PASS'}} for i in range(3)],'judge')
            with patch.object(pipeline,'load_env'),patch.object(pipeline.Config,'from_env',return_value=c),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):pipeline.main(['--stage','apply','--input',str(data),'--log',str(log)])
                self.assertEqual(data.read_bytes(),before)
                append([{'source_index':i,'completed':True,'result':plan(['a'],'a')} for i in range(3)],'generate')
                append([{'source_index':i,'completed':True,'status':status,'tests':[{'test_index':0,'status':'FAIL'}] if i==1 else []} for i,status in enumerate(['PASS','FAIL','REVIEW'])],'execute')
                append([{'source_index':1,'completed':True,'result':{'results':[{'test_index':0,'verdict':'VALID'}]}}],'validate')
                append([{'source_index':1,'completed':True,'result':{'verdict':'FAIL','accepted_test_indices':[0]}}],'confirm')
                pipeline.main(['--stage','apply','--input',str(data),'--log',str(log)])
                self.assertEqual(json.loads(data.read_bytes()),[rows[0],rows[2]])
                decisions=[json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if json.loads(line)['stage']=='decision']
                self.assertEqual(decisions[0]['original_record'],rows[1])
                with self.assertRaises(ValueError):pipeline.main(['--stage','apply','--input',str(data),'--log',str(log)])

    def test_final_evidence_review_does_not_receive_invented_requirements(self):
        p=plan(['abc'],'cba');p['requirements']=['SECRET_INVENTED_REQUIREMENT'];p['tests'][0]['basis']='SECRET_JUSTIFICATION'
        row={'instruction':'Reverse a string','input':'','output':'CANDIDATE_CODE'}
        messages=evidence_messages(row,p,{'entry':'f'},[{'test_index':0,'actual':'abc','status':'FAIL'}])
        value=json.dumps(messages)
        self.assertNotIn('SECRET_INVENTED_REQUIREMENT',value)
        self.assertNotIn('SECRET_JUSTIFICATION',value)
        self.assertIn('CANDIDATE_CODE',value)

    def test_chunked_transport_preserves_json_and_does_not_follow_redirects(self):
        try:import requests
        except ImportError:self.skipTest('optional pooled transport unavailable')
        config=Config(base_url='https://example.invalid/v1',model='test',api_key='private-test-value',use_system_proxy=False)
        payload={'model':'test','messages':[{'role':'user','content':'quoted "text" and\nnewline'}]}
        session=MagicMock();response=MagicMock()
        session.__enter__.return_value=session;session.post.return_value.__enter__.return_value=response
        response.status_code=200;response.headers={'Content-Type':'application/json'}
        response.iter_content.return_value=[b'{"ok":true}']
        with patch('requests.Session',return_value=session):
            raw=Client(config).requests_response(payload,{'Content-Type':'application/json','Authorization':'Bearer '+config.api_key})
        self.assertEqual(json.loads(raw),{'ok':True})
        kwargs=session.post.call_args.kwargs
        self.assertFalse(kwargs['allow_redirects'])
        self.assertEqual(json.loads(b''.join(kwargs['data'])),payload)
        self.assertNotIn('Content-Length',kwargs['headers'])

    def test_native_transport_keeps_credentials_out_of_arguments(self):
        config=Config(base_url='https://example.invalid/v1',model='test',api_key='private-test-value',use_system_proxy=False)
        response=SimpleNamespace(returncode=0,stdout='{"ok":true}\n__CODEREASON_HTTP__200')
        with patch('llm_judge.client.subprocess.run',return_value=response) as call:
            raw=Client(config).curl_response({'messages':[]},{'Authorization':'Bearer '+config.api_key})
        self.assertEqual(json.loads(raw),{'ok':True})
        arguments,kwargs=call.call_args
        self.assertNotIn(config.api_key,str(arguments))
        self.assertIn(config.api_key,kwargs['input'])
        self.assertNotIn('--insecure',arguments[0])

    def test_answer_is_hidden_from_generator_and_oracle_audit(self):
        row={'instruction':'Reverse a string','input':'','output':'CANDIDATE_SECRET_IMPLEMENTATION'}
        p=plan(['abc'],'cba');bound={'entry':'reverse','signature':['text']}
        for messages in (generation_messages([(9,row)]),audit_messages(row,p,bound,[0])):
            serialized=json.dumps(messages)
            self.assertNotIn(row['output'],serialized)
            payload=json.loads(messages[-1]['content'])
            self.assertNotIn('output',payload)
            self.assertNotIn('actual',payload)
            self.assertNotIn('verdict',payload)
        self.assertIn(row['output'],json.dumps(judge_messages([(9,row)],True)))

    def test_strict_verdict_schema(self):
        result={'verdict':'PASS','error_type':'NONE','requirements':['reverse'], 'reason':'checked',
                'counterexample':{'input':'abc','expected_output':'cba','predicted_actual_output':'cba'},'confidence':0.99}
        self.assertEqual(validate_judge(result),result)
        result['confidence']=True
        with self.assertRaises(ValueError):validate_judge(result)

    def test_plan_and_comparators_preserve_multiplicity(self):
        self.assertEqual(validate_plan(plan(['aba'],['aba'],comparison='contains'))['status'],'READY')
        self.assertTrue(equivalent(['bb','abba'],['abba','bb'],'unordered'))
        self.assertFalse(equivalent([2],[2,2],'unordered'))
        self.assertFalse(equivalent([2],[2,2],'contains'))
        self.assertTrue(equivalent([1.000000001],[1.0],'approx'))
        with self.assertRaises(EnvironmentUnavailable):equivalent({1:'a'},{'1':'a'})

    def test_unique_entry_and_argument_roles(self):
        row={'instruction':'Subtract the second number from the first number.', 'input':'',
             'output':'def helper(x):\n    return x\ndef subtract(b, a):\n    return helper(a)-b'}
        p=plan([7,2],5,['first','second'])
        b=binding(row,p)
        self.assertEqual(b['entry'],'subtract')
        self.assertEqual(b['argument_order'],[1,0])

    def test_exclusion_needs_actual_failure_and_valid_oracle(self):
        source=[{'instruction':'test','input':'','output':'code'}]
        latest={('judge',0):{'result':{'verdict':'PASS','confidence':1.0}},
                ('execute',0):{'status':'FAIL','tests':[{'test_index':0,'status':'FAIL'}]},
                ('validate',0):{'completed':True,'result':{'results':[{'test_index':0,'verdict':'REVIEW'}]}}}
        self.assertEqual(decisions(source,latest)[0],set())
        latest[('validate',0)]['result']['results'][0]['verdict']='VALID'
        self.assertEqual(decisions(source,latest)[0],set())
        latest[('confirm',0)]={'completed':True,'result':{'verdict':'FAIL','accepted_test_indices':[0]}}
        removed,summary=decisions(source,latest)
        self.assertEqual(removed,{0})
        self.assertEqual(summary['judge_PASS_overridden_by_valid_execution_FAIL'],1)
        latest[('manual_review',0)]={'decision':'keep'}
        self.assertEqual(decisions(source,latest)[0],set())
        latest={('judge',0):{'result':{'verdict':'FAIL','confidence':1.0}}}
        self.assertEqual(decisions(source,latest)[0],set())

    def test_docker_runs_correct_buggy_context_and_unknown_cases(self):
        rows=[
            {'instruction':'Find all palindrome substrings of length at least 2.', 'input':'',
             'output':'def f(s):\n    return [s[i:j] for i in range(len(s)) for j in range(i+2,len(s)+1) if s[i:j]==s[i:j][::-1]]'},
            {'instruction':'Find all palindrome substrings of length at least 2.', 'input':'',
             'output':'def f(s):\n    return [s[i:j] for i in range(len(s)) for j in range(i+2,len(s)+1) if s[i:j]==s[j-1:i-1:-1]]'},
            {'instruction':'Sort an array.', 'input':'arr = [3, 1, 2]',
             'output':'arr = [3, 1, 2]\nresult = sorted(arr)'},
            {'instruction':'Sort an array.', 'input':'arr = [3, 1, 2]',
             'output':'arr = [3, 1, 2]\nresult = [1, 2, 3]'},
            {'instruction':'Reverse a string.', 'input':'', 'output':'import unavailable_package\ndef f(s):\n    return s[::-1]'},
            {'instruction':'Reverse a string.', 'input':'', 'output':'def f(s):\n    return missing_context.reverse(s)'},
            {'instruction':'Reverse a string.', 'input':'', 'output':'def f(s):\n    while True: pass'},
            {'instruction':'Print 1 then 2.', 'input':'','output':'print(1)\nprint(2)'},
            {'instruction':'Convert two strings to lower case.', 'input':'s1="ABC"\ns2="DEF"',
             'output':'s1="ABC".lower()\ns2="DEF".lower()'},
        ]
        plans=[plan(['abba'],['abba','bb'],comparison='unordered') for _ in range(2)]
        plans += [plan([[2,2,1]],[1,2,2],['arr']) for _ in range(2)]
        plans += [plan(['abc'],'cba') for _ in range(3)]
        p=plan([], '1\n2\n',[]);p['parameters']=[];p['observe']='stdout';plans.append(p)
        plans.append(plan(['ABC','DEF'],['abc','def'],['s1','s2']))
        tasks=[{'source_index':i,'code':row['output'],'context':row['input'],'plan':p,'binding':binding(row,p)}
               for i,(row,p) in enumerate(zip(rows,plans))]
        result=sandbox(tasks)
        self.assertEqual([r['status'] for r in result],['PASS','FAIL','PASS','FAIL','REVIEW','REVIEW','REVIEW','PASS','REVIEW'])
        self.assertEqual(result[1]['tests'][0]['actual'],['bb'])


if __name__=='__main__':unittest.main()
