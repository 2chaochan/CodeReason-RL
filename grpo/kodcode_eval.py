"""Frozen hidden-only MBPP development evaluation, never training gradients."""
import json
from pathlib import Path
import numpy as np
from grpo.common import ROOT, digest, fingerprint, read_json, write_json
from grpo.public_example_protocol import DEFAULT, load_contract, digest_tests
from grpo.recovery import preserved_rng


def verify_backend(backend, protocol):
    # Loopback port may differ across an SSH tunnel. Execution code, UID,
    # interpreter, limits and comparison policy must match the frozen baseline.
    import copy
    actual=copy.deepcopy(backend.identity);expected=copy.deepcopy(protocol['judge'])
    for identity in (actual,expected):identity['runtime'].pop('endpoint',None)
    if actual!=expected:raise ValueError('Development judge differs from frozen SFT baseline')
    for path,expected_hash in protocol['implementation_sha256'].items():
        if digest(ROOT/path)!=expected_hash:raise ValueError('Frozen evaluation implementation changed: '+path)


def summarize(rows, baseline):
    base = {r['task_id']: r for r in baseline}; result = {}
    for split in ('combined', 'validation', 'train'):
        rr = rows if split == 'combined' else [r for r in rows if r['split'] == split]
        if not rr: continue
        delta = np.array([sum(r['hidden_pass'])/8 - float(base[r['task_id']]['hidden_pass_at_1_32']) for r in rr])
        rng = np.random.default_rng(42); boot = np.empty(200000)
        for i in range(0, len(boot), 1000): boot[i:i+1000] = delta[rng.integers(0, len(rr), (1000, len(rr)))].mean(1)
        result[split] = {'tasks': len(rr), 'hidden_sampled_pass_at_1': sum(sum(r['hidden_pass']) for r in rr)/(8*len(rr)),
                         'pass_at_8': sum(any(r['hidden_pass']) for r in rr)/len(rr),
                         'zero_of_eight': sum(not any(r['hidden_pass']) for r in rr),
                         'sft_hidden_pass_at_1_32': sum(float(base[r['task_id']]['hidden_pass_at_1_32']) for r in rr)/len(rr),
                         'sft_pass_at_8_est32': sum(float(base[r['task_id']]['hidden_pass_at_8_est32']) for r in rr)/len(rr),
                         'sft_expected_zero8_est32': sum(float(base[r['task_id']]['hidden_zero8_probability_est32']) for r in rr),
                         'rl_minus_sft_pp': float(delta.mean()*100),
                         'paired_bootstrap95_pp': (np.quantile(boot,[.025,.975])*100).tolist()}
    return result


def evaluate(policy, backend, output, task_ids, policy_hash, protocol_dir=DEFAULT):
    protocol, private, _, baseline = load_contract(protocol_dir)
    from grpo.kodcode_state import frozen_eval_ids
    mode = 'full461' if len(task_ids)==461 else 'pilot237'
    if task_ids != frozen_eval_ids(private, mode): raise ValueError('Evaluation must use the frozen461 or fixed87+150 selection')
    lookup = {r['task_id']: r for r in private}; out = Path(output)
    identity = {'policy_hash': policy_hash, 'task_ids': task_ids,
                'protocol_sha256': digest(Path(protocol_dir)/'protocol.json'), 'judge': backend.identity}
    if (out/'identity.json').exists() and read_json(out/'identity.json') != identity:
        raise ValueError('Evaluation cache identity mismatch')
    write_json(out/'identity.json', identity)
    points = []
    with preserved_rng():
        for tid in task_ids:
            row = lookup[tid]; gp = out/'samples'/(tid+'.json'); jp = out/'judgements'/(tid+'.json')
            seed = int(fingerprint({'seed': 42, 'task_id': tid, 'block': 0})[:8], 16) % (2**31)
            if gp.exists():
                g = read_json(gp)
                if g['identity'] != fingerprint(identity) or g['prompt_sha256'] != fingerprint(row['prompt']):
                    raise ValueError('Evaluation generation cache differs')
            else:
                # Same block0 seed, 8-return decoding, and stop strings as the
                # archived baseline generator; no evaluation RNG enters training.
                g = {'identity': fingerprint(identity), 'task_id': tid, 'prompt_sha256': fingerprint(row['prompt']),
                     'candidates': policy.sample({'task_id':tid,'prompt':row['prompt']}, seed=seed, evaluation=True)}
                g['candidates_sha256'] = fingerprint(g['candidates'])
                write_json(gp, g)
            if len(g['candidates']) != 8 or g['candidates_sha256'] != fingerprint(g['candidates']): raise ValueError('Need8 intact evaluation samples')
            generation_sha = fingerprint(g)
            if jp.exists():
                j = read_json(jp)
                if j['generation_sha256'] != generation_sha or j['tests_sha256'] != digest_tests(row['tests']):
                    raise ValueError('Evaluation judgement cache differs')
            else:
                judged = backend.batch([(c['completion'], row) for c in g['candidates']])
                if len(judged) != 8 or any(j['task_id'] != tid for j in judged): raise ValueError('Judge alignment')
                from codereason.rewards.execution import rewards
                passed = [bool(rewards(j)['binary']) for j in judged]
                j = {'generation_sha256': generation_sha, 'tests_sha256': digest_tests(row['tests']),
                     'hidden_pass': passed, 'results': judged, 'results_sha256': fingerprint(judged)}
                write_json(jp, j)
            from codereason.rewards.execution import rewards
            if (len(j['results'])!=8 or j['results_sha256']!=fingerprint(j['results'])
                    or any(r['task_id']!=tid or r['tests_sha256']!=digest_tests(row['tests']) for r in j['results'])
                    or j['hidden_pass']!=[bool(rewards(r)['binary']) for r in j['results']]):
                raise ValueError('Evaluation outcome/result binding differs')
            if len(j['hidden_pass']) != 8 or any(type(x) is not bool for x in j['hidden_pass']): raise ValueError('Invalid outcomes')
            points.append({'task_id': tid, 'split': row['split'], 'hidden_pass': j['hidden_pass'],
                           'protocol_sha256': identity['protocol_sha256'], 'tests_sha256': j['tests_sha256']})
    write_json(out/'per-task.json', points)
    result = {'scope': 'full461' if len(points)==461 else 'pilot237 exploratory fixed subset; not full461 primary',
              'metrics': summarize(points, baseline), 'identity': identity}
    if len(points) == 461:
        from grpo.public_example_protocol import summarize_paired
        result['frozen_primary'] = summarize_paired(points, protocol_dir)['summary']
    write_json(out/'metrics.json', result)
    return result


def main():
    import argparse
    from grpo.common import environment, load_model
    from grpo.kodcode_state import frozen_eval_ids
    from grpo.kodcode_train import Policy
    from grpo.backend import LocalJudge
    p=argparse.ArgumentParser(description='Evaluation only: frozen hidden-test development comparison; no optimizer.')
    p.add_argument('--model',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=('full461','pilot237'),default='full461')
    p.add_argument('--sandboxfusion-url');a=p.parse_args()
    protocol,tasks,_,_=load_contract();expected=protocol['baseline']['model']['weights']
    if {p.name for p in a.model.glob('*.safetensors')}!=set(expected) or (a.model/'adapter_config.json').exists():
        raise ValueError('Wrong old SFT base')
    for name,h in expected.items():
        if digest(a.model/name)!=h:raise ValueError('Changed old SFT weights')
    cp=a.checkpoint.resolve();run=read_json(cp.parent/'run.json');receipt=read_json(cp/'complete.json')
    if receipt['binding']!=run['fingerprint'] or run['identity']['old_sft_weights']!=expected:
        raise ValueError('Checkpoint/base binding differs')
    for name,h in receipt['files'].items():
        if Path(name).name!=name or digest(cp/name)!=h:raise ValueError('Incomplete/changed checkpoint')
    environment();backend=LocalJudge(execution_backend='sandboxfusion',url=a.sandboxfusion_url);verify_backend(backend,protocol)
    model,tok=load_model(a.model,'bf16',adapter=cp,require_merge=False)
    policy=Policy(model,tok,run['identity']['config'],protocol['rl_evaluation']['stop_strings'])
    result=evaluate(policy,backend,a.output,frozen_eval_ids(tasks,a.mode),receipt['policy_hash'])
    print(json.dumps({'scope':result['scope'],'metrics':result['metrics']}))


if __name__=='__main__':main()
