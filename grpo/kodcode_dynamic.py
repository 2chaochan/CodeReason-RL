"""Fixed effective batch size. Refill under a single policy, without replacement."""
import ast
from pathlib import Path

from grpo.common import ROOT, digest, fingerprint, read_json
from grpo.kodcode_ab import MANIFEST_SHA, load_experiment

EXTRA = ROOT/'data/processed/KodCode-Dynamic-A/extra.json'


def dynamic_pool(backend, expected):
    if digest(EXTRA) != expected or backend.example_split != 'train':
        raise ValueError('Wrong pool or judge')
    extension = read_json(EXTRA)
    train, schedule, pool, monitor = load_experiment('a')
    seen = {r['task_id'] for r in train + monitor}
    if extension['parent'] != MANIFEST_SHA or len(extension['tasks']) != 1800:
        raise ValueError('Invalid dynamic extension')
    for item in extension['tasks']:
        ref = item.pop('reference')
        tid = item['task_id']
        tests = item['hidden_pytest']
        call = ast.parse(item['prompt'].split('### Example\n')[-1].split('\n### Answer')[0]).body[0].test.left
        if (tid in seen or ref['task_id'] != tid or not ref['accepted']
                or not ref['hidden']['all_pass'] or not ref['original']['all_pass']
                or ref['tests_sha256'] != fingerprint(tests) or ref['hidden']['collected'] < 2
                or item['hidden_test_function_count'] < 2
                or any(isinstance(n, ast.Call) and ast.dump(n)==ast.dump(call) for n in ast.walk(ast.parse(tests)))):
            raise ValueError('Invalid reference or task overlap: '+tid)
        seen.add(tid)
        train.append(dict(item, split='train', format='kodcode_example_ab_v2'))
        schedule.append(dict(task_id=tid, exposure=1))
        backend.allowed[tid] = fingerprint(tests)
        backend.expected_cases[tid] = ref['hidden']['collected']
    backend.identity['extra_sha256'] = expected
    return train, schedule, dict(pool, extra_sha256=expected, selection='exact-mixed-16-v1'), monitor


def collect(policy, lookup, schedule, cursor, target, out, step, binding, backend):
    from grpo.kodcode_train import batch_samples, score_groups
    selected, tried = [], []
    base = Path(out)/'refills'/f'{step:06d}'
    round_id = 0
    while len(selected) < target:
        offset = cursor + len(tried)
        n = target - len(selected)
        rows = [lookup[x['task_id']] for x in schedule[offset:offset+n]]
        if len(rows) < n:
            raise RuntimeError('Pool exhausted before full effective batch. No partial update.')
        round_id += 1
        groups = batch_samples(policy, rows, base, round_id, offset, binding)
        if [g['task_id'] for g in groups] != [r['task_id'] for r in rows]:
            raise ValueError('Refill order mismatch')
        scored = score_groups(groups, rows, backend, base/'batches'/f'{round_id:06d}')
        tried.extend(scored)
        selected.extend(g for g in scored if 0 < sum(g['rewards']) < 8)
    counts = [sum(g['rewards']) for g in tried]
    stats = dict(attempted_ids=[g['task_id'] for g in tried], attempted_groups=len(tried),
                 sampled_candidates=len(tried)*8, all_pass_groups=counts.count(8),
                 all_fail_groups=counts.count(0), sampling_rounds=round_id,
                 all_sampled_reward=sum(counts)/(8*len(tried)),
                 sampled_tokens=sum(len(c['tokens']) for g in tried for c in g['candidates']))
    return selected, stats
