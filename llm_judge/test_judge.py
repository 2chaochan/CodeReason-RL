"""Offline regression suite: python -m unittest llm_judge.test_judge -v."""
import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from . import __main__ as cli
from .client import APIError, Client
from .config import Config, ConfigError, load_env
from .judge import Judge, run_fingerprint
from .prompts import contract_messages
from .schema import SchemaError, contract, parse_object, review
from .batch_review import exclusion, ready_to_exclude, request_batch
from . import batch_review
from .judge import digest
import hashlib
from .countercheck import make_task

ROW = {'instruction': 'Reverse a string.', 'input': '', 'output': 'def f(s):\n    return s[::-1]'}
SPEC = {'task_complete': True, 'task_type': 'code_generation', 'specification': 'Return reversed characters.',
        'ambiguities': [], 'entry_point': None, 'tests': [{'input': 'abc', 'expected': 'cba', 'reason': 'normal input'}]}
GOOD = {'verdict': 'correct', 'confidence': 0.9, 'summary': 'Appears consistent; not executed.', 'issues': []}
BAD = {'verdict': 'incorrect', 'confidence': 0.8, 'summary': 'Suspected issue.', 'issues': [{
    'category': 'logic', 'description': 'A testable criticism', 'evidence_field': 'output', 'evidence': 's[::-1]',
    'counterexample': {'input': 'abc', 'expected': 'cba', 'predicted_actual': 'abc'}}]}


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def complete(self, messages):
        self.messages.append(messages)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return json.dumps(value), {'total_tokens': 10}


class JudgeTests(unittest.TestCase):
    def test_blind_specification_has_no_answer(self):
        payload = json.loads(contract_messages(ROW)[1]['content'])
        self.assertNotIn('output', payload['untrusted_task'])
        self.assertNotIn(ROW['output'], json.dumps(payload))

    def test_correct_is_not_execution_verified(self):
        result = Judge(Config('', '', ''), FakeClient([SPEC, GOOD])).assess(ROW)
        self.assertEqual(result['status'], 'likely_correct')
        self.assertFalse(result['execution_verified'])
        self.assertEqual(result['usage']['total_tokens'], 20)

    def test_error_is_only_suspected(self):
        result = Judge(Config('', '', ''), FakeClient([SPEC, BAD])).assess(ROW)
        self.assertEqual(result['status'], 'suspected_error')
        self.assertFalse(result['execution_verified'])

    def test_disagreement_goes_to_review(self):
        client = FakeClient([SPEC, GOOD, BAD])
        result = Judge(Config('', '', '', review_passes=2), client).assess(ROW)
        self.assertEqual(result['status'], 'review')
        self.assertEqual(client.messages[1], client.messages[2])

    def test_incomplete_question_is_not_passed(self):
        spec = dict(SPEC, task_complete=False, ambiguities=['Pattern missing'])
        result = Judge(Config('', '', ''), FakeClient([spec, GOOD])).assess(ROW)
        self.assertEqual(result['status'], 'review')

    def test_api_failure_is_retryable_review(self):
        result = Judge(Config('', '', ''), FakeClient([APIError('example')])).assess(ROW)
        self.assertFalse(result['completed'])
        self.assertEqual(result['status'], 'review')

    def test_schema_failure_does_not_pass(self):
        invalid = dict(GOOD, verdict='incorrect')
        result = Judge(Config('', '', ''), FakeClient([SPEC, invalid])).assess(ROW)
        self.assertFalse(result['completed'])
        self.assertEqual(result['status'], 'review')

    def test_invented_evidence_rejected(self):
        bad = copy.deepcopy(BAD)
        bad['issues'][0]['evidence'] = 'nonexistent source text'
        with self.assertRaises(SchemaError):
            review(bad, ROW)

    def test_nonfinite_and_markdown_json_rejected(self):
        for value in ['```json\n{}\n```', '{"confidence": NaN}', '[]']:
            with self.subTest(value=value), self.assertRaises(SchemaError):
                parse_object(value)

    def test_oversized_record_not_truncated_or_sent(self):
        client = FakeClient([])
        result = Judge(Config('', '', '', max_record_chars=10), client).assess(ROW)
        self.assertEqual(result['status'], 'review')
        self.assertFalse(client.messages)

    def test_schema_contract(self):
        self.assertEqual(contract(copy.deepcopy(SPEC)), SPEC)
        with self.assertRaises(SchemaError):
            contract(dict(SPEC, task_complete='yes'))


class ConfigTests(unittest.TestCase):
    def test_key_is_redacted(self):
        config = Config('https://example.invalid/v1', 'example', 'private-test-value')
        self.assertNotIn('private-test-value', repr(config))
        self.assertNotIn('private-test-value', json.dumps(config.public()))

    def test_missing_configuration(self):
        with self.assertRaises(ConfigError):
            Config.from_env({}).validate_api()

    def test_url_validation(self):
        for url in ['http://example.invalid/v1', 'https://user:secret@example.invalid', 'https://example.invalid?key=x']:
            with self.subTest(url=url), self.assertRaises(ConfigError):
                Config(url, 'model', 'secret').validate_api()

    def test_env_file_does_not_expand_or_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'JUDGE_MODEL': 'existing'}, clear=True):
            path = Path(tmp) / '.env'
            path.write_text('JUDGE_MODEL=new\nJUDGE_API_KEY="literal$TOKEN#value"\n', encoding='utf-8')
            load_env(path)
            self.assertEqual(os.environ['JUDGE_MODEL'], 'existing')
            self.assertEqual(os.environ['JUDGE_API_KEY'], 'literal$TOKEN#value')


class HTTPTests(unittest.TestCase):
    def test_stream_collects_content_without_reasoning(self):
        client = Client(Config('https://example.invalid/v1', 'fake', 'fake', stream=True))
        chunks = [b'data: {"choices":[{"delta":{"reasoning_content":"not logged"}}]}\n',
                  b'data: {"choices":[{"delta":{"content":"{\\"ok\\":true}"},"finish_reason":"stop"}]}\n',
                  b'data: [DONE]\n']
        result = client.read_stream(iter(chunks))
        self.assertEqual(result['choices'][0]['message']['content'], '{"ok":true}')

    def test_partial_stream_never_passes(self):
        client = Client(Config('https://example.invalid/v1', 'fake', 'fake'))
        with self.assertRaises(APIError):
            client.read_stream(iter([b'data: {"choices":[{"delta":{"content":"{}"}}]}\n']))

    def test_auth_error_not_retried_or_echoed(self):
        client = Client(Config('https://example.invalid/v1', 'fake', 'private-test-value', retries=2))
        error = HTTPError(client.config.endpoint, 401, 'unauthorized', {}, io.BytesIO(b'private-test-value'))
        with patch.object(client.opener, 'open', side_effect=error) as opened:
            with self.assertRaises(APIError) as result:
                client.complete([])
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(str(result.exception), 'API HTTP 401')

    def test_truncated_model_response_rejected(self):
        client = Client(Config('https://example.invalid/v1', 'fake', 'fake'))
        body = json.dumps({'choices': [{'finish_reason': 'length', 'message': {'content': json.dumps(GOOD)}}]}).encode()
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = body
        with patch.object(client.opener, 'open', return_value=response), self.assertRaises(APIError):
            client.complete([])

    def test_http_retry_protocol_and_auth(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                received.append((self.path, self.headers.get('Authorization'), payload))
                if len(received) == 1:
                    self.send_response(429)
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(GOOD)}}],
                                             'usage': {'total_tokens': 7}}).encode())

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = Config(f'http://127.0.0.1:{server.server_port}/v1', 'fake-model', 'fake-key', retries=1)
            with patch('llm_judge.client.time.sleep'):
                content, usage = Client(config).complete([{'role': 'user', 'content': 'JSON test'}])
            self.assertEqual(json.loads(content), GOOD)
            self.assertEqual(usage['total_tokens'], 7)
            self.assertEqual(len(received), 2)
            self.assertEqual(received[-1][0], '/v1/chat/completions')
            self.assertEqual(received[-1][1], 'Bearer fake-key')
            self.assertEqual(received[-1][2]['response_format'], {'type': 'json_object'})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class CLITests(unittest.TestCase):
    def test_dry_run_needs_no_api_and_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            source, output = Path(tmp) / 'data.json', Path(tmp) / 'result.jsonl'
            source.write_text(json.dumps([ROW]), encoding='utf-8')
            before = source.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.main(['--input', str(source), '--output', str(output), '--env-file', str(Path(tmp) / '.env'), '--dry-run'])
            self.assertEqual(rc, 0)
            self.assertEqual(source.read_bytes(), before)
            self.assertFalse(output.exists())

    def test_cli_resume_and_no_source_mutation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'JUDGE_BASE_URL': 'https://example.invalid/v1', 'JUDGE_MODEL': 'fake', 'JUDGE_API_KEY': 'fake'}, clear=True):
            source, output = Path(tmp) / 'data.json', Path(tmp) / 'result.jsonl'
            source.write_text(json.dumps([ROW, ROW]), encoding='utf-8')
            before = source.read_bytes()
            argv = ['--input', str(source), '--output', str(output), '--env-file', str(Path(tmp) / '.env')]
            client = FakeClient([SPEC, GOOD, SPEC, GOOD])
            with patch.object(cli, 'Client', return_value=client), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(argv), 0)
                self.assertEqual(cli.main(argv + ['--resume']), 0)
            self.assertEqual(len(client.messages), 4)
            results = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['source_number'] for r in results], [1, 2])
            self.assertNotEqual(results[0]['record_id'], results[1]['record_id'])
            self.assertEqual(source.read_bytes(), before)
            self.assertNotIn('api_key', results[0]['settings'])

    def test_resume_retries_api_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                'JUDGE_BASE_URL': 'https://example.invalid/v1', 'JUDGE_MODEL': 'fake', 'JUDGE_API_KEY': 'fake'}, clear=True):
            source, output = Path(tmp) / 'data.json', Path(tmp) / 'result.jsonl'
            source.write_text(json.dumps([ROW]), encoding='utf-8')
            argv = ['--input', str(source), '--output', str(output), '--env-file', str(Path(tmp) / '.env')]
            client = FakeClient([APIError('failed'), SPEC, GOOD])
            with patch.object(cli, 'Client', return_value=client), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(argv), 0)
                self.assertEqual(cli.main(argv + ['--resume']), 0)
            results = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            self.assertFalse(results[0]['completed'])
            self.assertTrue(results[1]['completed'])

    def test_resume_configuration_mismatch_and_partial_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.jsonl'
            record = {'tool': 'codereason_llm_judge', 'run_id': 'abc', 'record_id': '1:hash', 'completed': True, 'status': 'review'}
            good = (json.dumps(record) + '\n').encode()
            path.write_bytes(good + b'{"part')
            with self.assertRaises(ValueError):
                cli.previous_results(path, 'other')
            self.assertEqual(path.read_bytes(), good + b'{"part')
            self.assertEqual(len(cli.previous_results(path, 'abc')), 1)
            self.assertEqual(path.read_bytes(), good)


class BatchTests(unittest.TestCase):
    def test_apply_is_in_place_and_requires_full_provenance(self):
        config=Config('https://example.invalid/v1','fake','fake',thinking='disabled')
        with tempfile.TemporaryDirectory() as tmp:
            source, log=Path(tmp)/'case5.json',Path(tmp)/'review.jsonl'
            rows=[dict(ROW),dict(ROW,instruction='Other task')]
            source.write_text(json.dumps(rows),encoding='utf-8')
            source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            run_id=digest({'source':source_hash,'config':config.public(),'version':batch_review.VERSION})
            records=[]
            for i in range(2):
                records.append({'stage':'initial','source_index':i,'source_sha256':source_hash,'run_id':run_id,
                    'record_sha256':digest(rows[i]),'completed':True,'status':'suspected_error' if i==0 else 'not_flagged',
                    'review':dict(copy.deepcopy(BAD),confidence=.99) if i==0 else None})
            for stage in ['audit','countercheck']:
                records.append(dict(records[0],stage=stage,status='corroborated' if stage=='countercheck' else 'suspected_error'))
            log.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            with patch.object(batch_review,'load_env'),patch.object(batch_review.Config,'from_env',return_value=config),contextlib.redirect_stdout(io.StringIO()):
                batch_review.main(['--input',str(source),'--log',str(log),'--stage','apply'])
            self.assertEqual(json.loads(source.read_bytes()),[rows[1]])
            self.assertFalse(source.with_suffix('.json.partial').exists())
            event=json.loads(log.read_text(encoding='utf-8').splitlines()[-1])
            self.assertTrue(event['applied'])
            self.assertEqual(event['excluded_source_numbers'],[1])

    def result(self):
        return {'completed':True,'review':copy.deepcopy(BAD)}

    def test_consensus_needs_strong_audit_and_execution(self):
        first, second = self.result(), self.result()
        first['review']['confidence'] = .95
        second['review']['confidence'] = .99
        self.assertTrue(exclusion(first, second))
        self.assertFalse(ready_to_exclude(first, second, None))
        self.assertTrue(ready_to_exclude(first, second, {'status':'corroborated'}))
        self.assertFalse(ready_to_exclude(first, second, {'status':'refuted'}))
        second['review']['confidence'] = .9
        self.assertFalse(exclusion(first, second))

    def test_batch_must_cover_exact_ids(self):
        client = FakeClient([{'checked_ids':[10], 'flagged':[]}])
        with patch('llm_judge.batch_review.Client', return_value=client):
            results = request_batch([(1, ROW, None)], Config('', '', ''))
        self.assertFalse(results[0]['completed'])

    def test_counterexample_is_literal_and_not_executed_on_host(self):
        judgment = copy.deepcopy(BAD)
        judgment['issues'][0]['counterexample'] = {'input':"s='abc'",'expected':"'cba'",'predicted_actual':"'abc'"}
        task = make_task(0,ROW,judgment)
        self.assertEqual(task['cases'][0],{'args':['abc'],'expected':'cba'})
        judgment['issues'][0]['counterexample']['input']="f(__import__('os').system('echo never'))"
        self.assertIsNone(make_task(0,ROW,judgment))

    def test_counterexample_requires_all_function_arguments(self):
        row=dict(ROW,output='def f(a,n):\n    return a[n]')
        judgment=copy.deepcopy(BAD)
        judgment['issues'][0]['counterexample']={'input':'a=[1,2]','expected':'1','predicted_actual':'2'}
        self.assertIsNone(make_task(0,row,judgment))

    def test_counterexample_cannot_invent_domains(self):
        examples=[('Find the maximum element of an array.','def f(a):\n return max(a)','[]','0'),
                  ('Check if a string is a palindrome.','def f(s):\n return s==s[::-1]',"'a man a plan a canal panama'",'true'),
                  ('Compute the factorial of a positive integer.','def f(n):\n return n','-1','1'),
                  ('Given an array of positive numbers, count adjacent numbers.','def f(a):\n return 1','[1,-2,3]','3'),
                  ('Transpose a matrix.','def f(m):\n return m','[1,2]','[[1],[2]]')]
        for instruction,code,inp,expected in examples:
            with self.subTest(instruction=instruction):
                judgment=copy.deepcopy(BAD)
                judgment['issues'][0]['counterexample']={'input':inp,'expected':expected,'predicted_actual':'error'}
                self.assertIsNone(make_task(0,dict(ROW,instruction=instruction,output=code),judgment))


if __name__ == '__main__':
    unittest.main()
