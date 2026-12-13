"""Extend the frozen A order with disjoint, verified tasks using the same rules."""
from prepare_kodcode_ab import BASE, SOURCE, ROOT, convert, verify, digest, read_json, write_json, ThreadPoolExecutor
from grpo.kodcode_ab import load_experiment, read_rows, MANIFEST_SHA
import json


def main():
    train, _, _, monitor = load_experiment('a')
    excluded = {x['task_id'] for x in train + monitor}
    assert digest(BASE/'manifest.json') == SOURCE
    for name, info in read_json(BASE/'manifest.json')['artifacts'].items():
        assert digest(BASE/name) == info['sha256']
    records = {t['task_id']: t for t in read_rows(BASE/'tasks.private.jsonl')}
    candidates = []
    for row in read_rows(BASE/'schedule.jsonl'):
        tid = row['task_id']
        if row['exposure'] == 1 and tid not in excluded:
            t = records[tid]
            pair = convert(t)
            if pair:
                candidates.append((t, pair))
    extra = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(candidates), 32):
            batch = candidates[i:i+32]
            for (_, p), r in zip(batch, pool.map(verify, batch)):
                if r['accepted']:
                    extra.append(dict(task_id=p['task_id'], prompt=p['head']+p['a']+'\n### Answer\n',
                                      hidden_pytest=p['hidden_pytest'], hidden_test_function_count=p['hidden_test_function_count'],
                                      reference=r))
            print(len(extra), flush=True)
            if len(extra) >= 1800:
                break
    assert len(extra) >= 1800
    target = ROOT/'data/processed/KodCode-Dynamic-A/extra.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(target, dict(parent=MANIFEST_SHA, tasks=extra[:1800]))
    print('frozen', digest(target))


if __name__ == '__main__':
    main()
