import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from grpo.common import fingerprint
from grpo.kodcode_train import run
from grpo.kodcode_state import policy_hash


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(4, 4)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table(input_ids))


class Dynamic(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.model = Tiny()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.events = []
        self.fail = True
        self.cfg = dict(prompts_per_microbatch=16, gradient_accumulation_steps=1, max_batches=3,
                        checkpoint_steps=25, num_generations=8, temperature=.8, max_grad_norm=1.)
        self.identity = {'type':'fixture'}

    def batch(self, requests):
        if self.fail and len(self.events)>16:
            self.fail = False
            raise RuntimeError('fixture outage')
        return [dict(task_id=r['task_id'],tests_sha256=fingerprint('private'),
                     reward=int(int(r['task_id'])%4==1 or (int(r['task_id'])%4>=2 and c=='1')))
                for c,r in requests]

    def sample(self, row):
        self.assertEqual(set(row), {'task_id','prompt'})
        self.events.append((row['task_id'],policy_hash(self.model)))
        return [dict(tokens=[v],completion=str(v)) for v in [1,2]*4]

    def execute(self, count, resume=False):
        tasks = [dict(task_id=str(i),prompt='prompt',hidden_pytest='private') for i in range(count)]
        schedule = [dict(task_id=t['task_id'],exposure=1) for t in tasks]
        policy = SimpleNamespace(model=self.model,tokenizer=None,encode=lambda r:[0],sample=self.sample)
        with patch('grpo.kodcode_state.Recovery.checkpoint'):
            return run(policy,self.opt,tasks,schedule,self.cfg,self.folder.name,'test',self,
                       dynamic=True,resume=resume)

    def test_three_updates_with_refill_outage(self):
        with self.assertRaisesRegex(RuntimeError,'fixture outage'):
            self.execute(100)
        result = self.execute(100,True)
        self.assertEqual(result['optimizer_steps'],3)
        self.assertEqual([int(t) for t,h in self.events],list(range(96)))
        self.assertEqual(len(set(h for t,h in self.events)),3)
        journal = Path(self.folder.name)/'steps.jsonl'
        for i,line in enumerate(journal.read_text().splitlines()):
            s = json.loads(line)
            self.assertTrue(s['parameters_changed'])
            self.assertEqual(len(set(h for t,h in self.events[i*32:i*32+32])),1)
            self.assertEqual(s['sampled_candidates'],256)
            self.assertEqual((s['effective_groups'],s['all_pass_groups'],s['all_fail_groups']),(16,8,8))
            self.assertTrue(all(int(t)%4>=2 for t in s['task_ids']))

    def test_no_partial_update(self):
        self.fail = False
        before = policy_hash(self.model)
        with self.assertRaisesRegex(RuntimeError,'Pool exhausted'):
            self.execute(20)
        self.assertEqual(before,policy_hash(self.model))
        self.assertFalse(self.opt.state)

    def test_dapo_three_batches_with_refill_recovery(self):
        from grpo.common import ROOT, read_json
        from grpo.kodcode_dapo import configure
        self.cfg = configure(dict(self.cfg, beta=0, max_completion_length=512),
                             read_json(ROOT/'grpo/configs/kodcode-dapo.json'))
        torch.nn.init.zeros_(self.model.table.weight)
        # Deliberately large fixture LR to cross both clip boundaries.
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.5, weight_decay=0.)
        with self.assertRaisesRegex(RuntimeError, 'fixture outage'):
            self.execute(100)
        state = self.execute(100, True)
        self.assertEqual((state['optimizer_steps'], state['cursor']), (6, 96))
        self.assertEqual([int(t) for t, _ in self.events], list(range(96)))
        log = Path(self.folder.name)/'steps.jsonl'
        steps = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([s['optimizer_steps'] for s in steps], [2, 4, 6])
        for step in steps:
            self.assertTrue(step['parameters_changed'])
            self.assertEqual((step['effective_groups'], step['response_tokens']), (16, 128))
            first, second = step['policy_updates']
            self.assertEqual((first['ratio_min'], first['ratio_max']), (1, 1))
        second = steps[0]['policy_updates'][1]
        self.assertGreater(second['clip_low_tokens'], 0)
        self.assertGreater(second['clip_high_tokens'], 0)
