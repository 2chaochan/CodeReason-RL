import io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from grpo.common import write_json,read_json,fingerprint
from grpo.recovery import REQUIRED,seal_checkpoint,verify_checkpoint,rollback_journals
from grpo.jupyter_transport import ContentsTransport,PublicationUncertain
from grpo.queue_worker import durable_reply

class RecoveryChecks(unittest.TestCase):
    def test_cpu_environment_with_corex_available_but_zero_devices(self):
        from unittest.mock import patch
        from grpo.common import environment
        fake=Mock();fake.cuda.is_available.return_value=True;fake.cuda.device_count.return_value=0
        with patch.dict('sys.modules',{'torch':fake}):self.assertIsNone(environment(require_cuda=False,strict=False)['gpu'])
        fake.cuda.get_device_name.assert_not_called()
    def test_receipt_requires_complete_unchanged_optimizer_and_rng(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint-50';p.mkdir()
            for n in REQUIRED:(p/n).write_bytes(b'fixture')
            write_json(p/'trainer_state.json',{'global_step':50})
            seal_checkpoint(p,'run');self.assertEqual(verify_checkpoint(p,'run'),50)
            (p/'optimizer.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_checkpoint(p,'run')
    def test_rollback_preserves_original_and_drops_uncommitted_steps(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for n in ('groups.jsonl','rollouts.jsonl'):
                (p/n).write_text(''.join(json.dumps({'optimizer_step_before_update':i})+'\n' for i in range(4)),encoding='utf8')
            rollback_journals(p,2)
            self.assertEqual(len((p/'groups.jsonl').read_text().splitlines()),2)
            self.assertEqual(len(next((p/'resume-history').glob('*/groups.jsonl')).read_text().splitlines()),4)
    def test_transport_recovers_timeout_without_replacing_request(self):
        api=ContentsTransport({'cookies':[]},sleep=lambda _:None)
        response=Mock();response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False);response.read.return_value=b'{"ok":true}'
        api.opener=Mock();api.opener.open.side_effect=[TimeoutError('temporary'),response]
        self.assertEqual(api.request('/api/status'),{'ok':True});self.assertEqual(api.opener.open.call_count,2)
    def test_lost_rename_ack_reads_matching_reply(self):
        api=ContentsTransport({'cookies':[]});value={'result':'saved'}
        api.get_json=Mock(side_effect=[HTTPError('url',404,'missing',{},None),value])
        api.request=Mock(side_effect=[None,PublicationUncertain('ack lost')])
        api.publish('responses/one.json',value)
        self.assertEqual(api.request.call_count,2)
    def test_cached_judgement_is_not_executed_again(self):
        frozen={'worker':'fixture'};req={'binding':fingerprint(frozen),'nonce':'one','payload':{'op':'health'}};app=Mock()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'reply.json';a=durable_reply(req,path,app,frozen);b=durable_reply(req,path,app,frozen)
            self.assertEqual(a,b);app.evaluate.assert_not_called()
            cached=read_json(path);cached['reply']['result']={};write_json(path,cached)
            with self.assertRaises(ValueError):durable_reply(req,path,app,frozen)
if __name__=='__main__':unittest.main()
