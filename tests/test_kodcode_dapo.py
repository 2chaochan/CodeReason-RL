import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from grpo.common import ROOT, read_json
from grpo.kodcode_dapo import POOL_SHA256, configure, length_penalty, prepare, surrogate, update
from grpo.kodcode_dynamic import dynamic_pool


class DAPO(unittest.TestCase):
    def setUp(self):
        self.base = read_json(ROOT/'grpo/configs/kodcode16.json')
        self.options = read_json(ROOT/'grpo/configs/kodcode-dapo.json')
        self.cfg = configure(self.base, self.options)

    def test_asymmetric_gradient(self):
        for sign, expected in [(1., [.7, 1.24, 0.]), (-1., [0., -1.24, -1.4])]:
            x = torch.tensor([.7, 1.24, 1.4]).log().requires_grad_()
            values, _ = surrogate(x, torch.zeros_like(x), sign, .2, .28)
            values.sum().backward()
            torch.testing.assert_close(x.grad, torch.tensor(expected))

    def test_soft_buffer_and_mixed_filter(self):
        self.assertEqual([length_penalty(n, 512, 64) for n in (447,448,480,512,513)],
                         [0, 0, -.5, -1, -1])
        group = dict(prompt_ids=[0], candidates=[dict(tokens=[1]*n) for n in [1,512]*4],
                     rewards=[0,0,1,1]*2)
        rows = prepare([group], self.cfg)
        self.assertGreater(rows[2][2], rows[3][2])
        self.assertAlmostEqual(sum(r[2] for r in rows), 0., places=5)
        with self.assertRaises(ValueError):
            prepare([dict(group, rewards=[1]*8)], self.cfg)

    def test_global_token_denominator(self):
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        group = dict(prompt_ids=[0], candidates=[dict(tokens=[1]*n) for n in [1,3]*4],
                     rewards=[0,1]*4)
        def stats(m, prompt, tokens, temperature):
            return m.weight.flatten().expand(len(tokens)), 0., len(tokens)
        with patch('grpo.kodcode_dapo.token_statistics', stats):
            metrics = update(model, opt, [group], self.cfg)
        # Sequence averaging would cancel the equal and opposite advantages.
        expected = -prepare([group], self.cfg)[1][2] * (12-4)/16
        self.assertAlmostEqual(metrics['policy_updates'][0]['loss'], expected)
        self.assertGreater(model.weight.item(), 0.)

    def test_config_and_pool(self):
        self.assertEqual(self.cfg['top_p'], 1.)
        self.assertEqual(self.base['top_p'], .95)
        for bad in [dict(clip_high=.1), dict(policy_epochs=1), dict(soft_buffer=513)]:
            with self.assertRaises(ValueError):
                configure(self.base, {**self.options, **bad})
        judge = SimpleNamespace(example_split='train', allowed={}, expected_cases={}, identity={})
        tasks, schedule, _, monitor = dynamic_pool(judge, POOL_SHA256)
        self.assertEqual((len(tasks), len(schedule), len(monitor)), (2600, 2600, 200))
        self.assertFalse({r['task_id'] for r in tasks} & {r['task_id'] for r in monitor})

    def test_decoder_separation(self):
        from grpo.kodcode_train import Policy
        model = torch.nn.Linear(1, 1)
        tok = SimpleNamespace(eos_token_id=2, pad_token_id=2, encode=lambda *a, **k: [0],
                              decode=lambda *a, **k: 'code')
        policy = Policy(model, tok, self.cfg, [])
        with patch.object(model, 'generate', create=True, return_value=torch.tensor([[0,1,2]]*8)) as gen:
            for evaluation in (False, True):
                policy.sample({'task_id':'test', 'prompt':'p'}, evaluation=evaluation)
                kw = gen.call_args.kwargs
                self.assertEqual(kw['generation_config'].top_p, .95 if evaluation else 1.)
                self.assertIs(kw.get('use_model_defaults'), None if evaluation else False)
