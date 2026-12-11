"""Non-executing conversion checks; integration controls run inside SandboxFusion."""
import ast
from collections import Counter
import unittest
from grpo.kodcode_pool import convert, exposure_schedule


def row(test):
    return {'question_id': 'fixture', 'question': 'Increment an integer.',
            'solution': 'def inc(x):\n    return x + 1\n',
            'test_info': [{'function_name': 'inc'}], 'test': test}


class ConversionTest(unittest.TestCase):
    def test_duplicate_public_assert_is_removed_but_other_tests_unchanged(self):
        tests = ('from solution import inc\n'
                 'def test_a(): assert inc(1)==2\n'
                 'def test_same(): assert inc(1) == 2\n'
                 'def test_b(): assert inc(12)==13\n'
                 'def test_c():\n    x=20\n    assert inc(x)==21\n')
        t = convert(row(tests))
        self.assertEqual(t['public_example'], 'assert inc(1) == 2')
        self.assertEqual(set(t['removed_public_duplicate_tests']), {'test_a', 'test_same'})
        self.assertEqual(t['hidden_test_function_count'], 2)
        original = ast.parse(tests)
        expected = [n for n in original.body if not isinstance(n, ast.FunctionDef) or n.name not in ('test_a', 'test_same')]
        self.assertEqual(ast.dump(ast.Module(body=expected, type_ignores=[])), ast.dump(ast.parse(t['hidden_pytest'])))
        self.assertNotIn('assert inc(12)', t['prompt'])
        self.assertNotIn('return x + 1', t['prompt'])

    def test_too_few_hidden_tests_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fewer_than_two'):
            convert(row('from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_b(): assert inc(2)==3'))

    def test_public_duplicate_in_complex_body_rejected(self):
        with self.assertRaisesRegex(ValueError, 'complex_test'):
            convert(row('from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_b():\n    x=0\n    assert inc(1)==2\ndef test_c(): assert inc(22)==23'))

    def test_no_execution_during_parse(self):
        r = row('from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_b(): assert inc(22)==23\ndef test_c(): assert inc(33)==34')
        r['solution'] = 'raise RuntimeError("MUST NEVER EXECUTE ON HOST")\ndef inc(x): return x+1'
        self.assertEqual(convert(r)['entry_point'], 'inc')

    def test_duplicate_pytest_names_rejected_instead_of_silent_override(self):
        with self.assertRaisesRegex(ValueError, 'duplicate_test_function_names'):
            convert(row('from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_a(): assert inc(2)==3\ndef test_b(): assert inc(3)==4'))

    def test_source_id_is_preserved_but_internal_id_is_path_safe(self):
        r = row('from solution import inc\ndef test_a(): assert inc(1)==2\ndef test_b(): assert inc(22)==23\ndef test_c(): assert inc(33)==34')
        r['question_id'] = 'Docs: Python310/fixture'
        t = convert(r)
        self.assertEqual(t['source_question_id'], r['question_id'])
        self.assertRegex(t['task_id'], r'^kodcode_[0-9a-f]{24}$')

    def test_schedule_two_visits_including_groups_skipped_later(self):
        tasks = [{'task_id': str(i)} for i in range(64)]
        schedule = exposure_schedule(tasks)
        self.assertEqual(len(schedule), 128)
        self.assertEqual(set(Counter(r['task_id'] for r in schedule).values()), {2})
        self.assertEqual(schedule, exposure_schedule(tasks))
        self.assertEqual(len(set(r['task_id'] for r in schedule[:64])), 64)
        self.assertEqual(len(set(r['task_id'] for r in schedule[64:])), 64)


if __name__ == '__main__': unittest.main()
