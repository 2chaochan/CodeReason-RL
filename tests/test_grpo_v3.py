from collections import Counter
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch,Mock

from grpo.common import ROOT,load_data,training_schedule,digest,fingerprint,read_json,write_json,load_config
from grpo.relay import QueueJudge
from scripts.prepare_grpo_v3 import select_middle
from codereason.sandbox.client import InfrastructureError


class MiddleCurriculumChecks(unittest.TestCase):
    def test_exact_middle_subset_uniform_and_validation_unchanged(self):
        splits,info=load_data('v3');rows=splits['train']
        self.assertEqual(len(rows),128);self.assertEqual(len(training_schedule(rows)),128)
        self.assertEqual(Counter(r['curriculum_stratum'] for r in rows),{'Hard':47,'Medium':36,'Easy':45})
        self.assertTrue(all(1<=r['sft_profile_successes']<=7 and r['sampling_weight']==1 for r in rows))
        self.assertNotIn('mbpp_train_743',{r['task_id'] for r in rows})
        self.assertEqual(digest(ROOT/'data/processed/MBPP-GRPO-v3/validation.jsonl'),digest(ROOT/'data/processed/MBPP-GRPO-Verified/validation.jsonl'))
        cfg=load_config(ROOT/'grpo/configs/v3-middle128.json')
        self.assertEqual(cfg['max_steps'],len(rows));self.assertEqual(cfg['num_generations'],8)

    def test_selection_rejects_missing_unknown_and_mislabeled_observations(self):
        rows=[{'task_id':'mbpp_train_1'}]
        task={'task_id':'mbpp_train_1','fully_passed':1,'samples':8,'quarantined':False,'difficulty':'Hard'}
        self.assertEqual(select_middle(rows,[task]),[task])
        for tasks in ([],[{**task,'task_id':'mbpp_validation_1'}],[{**task,'difficulty':'Easy'}],[{**task,'fully_passed':9}]):
            with self.assertRaises(ValueError):select_middle(rows,tasks)
        self.assertEqual(select_middle(rows,[{**task,'quarantined':True}]),[])


class QueueProtocolChecks(unittest.TestCase):
    def test_health_and_bound_roundtrip(self):
        health={'grpo_code':{'fixture':'code'},'datasets':{'v3':{'data':1}}}
        with tempfile.TemporaryDirectory() as d,patch('grpo.relay.source_hashes',return_value=health['grpo_code']),patch('grpo.relay.load_data',return_value=({},health['datasets']['v3'])):
            directory=Path(d);write_json(directory/'identity.json',health);stop=threading.Event();errors=[]
            def worker():
                try:
                    while not stop.is_set():
                        for p in (directory/'requests').glob('*.json'):
                            rp=directory/'responses'/p.name
                            if rp.exists():continue
                            req=read_json(p);self.assertEqual(fingerprint(req),p.stem)
                            result=health if req['payload']['op']=='health' else {'request_sha256':fingerprint(req['payload']['items']),'data_version':'v3','results':[{'task_id':'one'}]}
                            write_json(rp,{'binding':req['binding'],'request_sha256':p.stem,'result':result})
                        stop.wait(.005)
                except BaseException as e:errors.append(e)
            thread=threading.Thread(target=worker);thread.start()
            try:
                judge=QueueJudge(directory,'v3');self.assertEqual(judge.batch([('code',{'task_id':'one'})]),[{'task_id':'one'}])
                self.assertEqual(len(list((directory/'requests').glob('*.json'))),2)
            finally:stop.set();thread.join()
            self.assertFalse(errors)

    def test_timeout_misalignment_and_changed_identity_fail_without_reward(self):
        with tempfile.TemporaryDirectory() as d:
            judge=QueueJudge.__new__(QueueJudge);judge.directory=Path(d);judge.binding='bound';judge.data_version='v3'
            with self.assertRaises(InfrastructureError):judge.rpc({'op':'health'},0)
            judge.rpc=Mock(return_value={'request_sha256':'wrong','data_version':'v3','results':[]})
            with self.assertRaises(InfrastructureError):judge.batch([('code',{'task_id':'one'})])
            write_json(Path(d)/'identity.json',{'grpo_code':{},'datasets':{'v3':{}}})
            with patch('grpo.relay.source_hashes',return_value={'changed':True}),patch('grpo.relay.load_data',return_value=({},{})):
                with self.assertRaises(InfrastructureError):QueueJudge(d,'v3')


if __name__=='__main__':unittest.main()
