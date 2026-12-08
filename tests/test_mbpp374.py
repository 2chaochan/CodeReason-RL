import unittest
from grpo.common import ROOT,read_json,load_data,fingerprint
from grpo.relay import QueueJudge

class MiddlePoolChecks(unittest.TestCase):
    def test_complete_profile_and_selection(self):
        p=read_json(ROOT/'data/processed/MBPP374-Middle/profile.json');rows,_=load_data('v5')
        self.assertEqual(len(p['tasks']),374);self.assertEqual(p['reused_profiles'],342);self.assertEqual(p['new_profiles'],32)
        self.assertEqual(len(rows['train']),129)
        self.assertTrue(all(1<=r['sft_profile_successes']<=7 for r in rows['train']))
        lookup={r['task_id']:r for r in p['tasks']}
        self.assertTrue(all(not lookup[r['task_id']]['excluded_from_training'] for r in rows['train']))
        self.assertEqual(fingerprint(rows['validation']),fingerprint(load_data('v4')[0]['validation']))
        self.assertIn('mbpp_train_601',{r['task_id'] for r in rows['train']})
        self.assertNotIn('mbpp_train_927',{r['task_id'] for r in rows['train']})
    def test_epoch_evaluation_batch129_is_split_without_reordering(self):
        q=QueueJudge.__new__(QueueJudge);q.data_version='v5';sizes=[]
        def rpc(payload,timeout):
            items=payload['items'];sizes.append(len(items))
            return {'request_sha256':fingerprint(items),'data_version':'v5','results':[{'task_id':i['task_id']} for i in items]}
        q.rpc=rpc;requests=[('code',{'task_id':str(i)}) for i in range(129)]
        result=q.batch(requests)
        self.assertEqual(sizes,[128,1]);self.assertEqual([r['task_id'] for r in result],[str(i) for i in range(129)])
if __name__=='__main__':unittest.main()
