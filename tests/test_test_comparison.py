import unittest,json
from grpo.common import ROOT,read_json,fingerprint
from codereason.sandbox.judge import adapt_test,UnsupportedTest

class FrozenTestChecks(unittest.TestCase):
    def test_frozen_blinding_and_denominators(self):
        root=ROOT/'data/processed/MBPP-Test-Comparison'
        p=read_json(root/'protocol.json')
        private=[json.loads(x) for x in (root/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
        public=[json.loads(x) for x in (root/'public-prompts.jsonl').read_text(encoding='utf8').splitlines()]
        self.assertEqual(len(private),500);self.assertEqual(sum(t['strict_clean'] for t in private),379)
        self.assertEqual(fingerprint(private),p['tasks_sha256'])
        self.assertTrue(all(set(t)=={'task_id','prompt'} for t in public))
        self.assertEqual(p['models']['grpo']['step'],512)
    def test_literal_division_is_native_and_bounded(self):
        self.assertEqual(adapt_test('assert f(1.0/3) == 1','f')['args'],(1/3,))
        with self.assertRaises(UnsupportedTest):adapt_test('assert f(1/0) == 1','f')
        with self.assertRaises(UnsupportedTest):adapt_test('assert f(x/3) == 1','f')
if __name__=='__main__':unittest.main()
