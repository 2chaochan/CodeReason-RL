"""Finite on-policy KodCode GRPO. No TRL sampler cycling or zero-gradient Adam steps."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
import torch

from grpo.common import (ROOT, append_json, digest, environment, evaluation_mode, fingerprint,
                         load_model, read_json, source_hashes, write_json)
from grpo.kodcode_policy import update
from grpo.kodcode_state import (Recovery, frozen_eval_ids, load_pool, policy_hash,
                               readlines, restore_rng, rng_state, save_tensor)


def load_settings(path):
    cfg = read_json(path)
    expected = set(read_json(ROOT/'grpo/configs/kodcode16.json'))
    if set(cfg) != expected: raise ValueError('Unknown/missing KodCode config keys')
    if cfg['num_generations'] != 8 or cfg['beta'] != 0 or cfg['dtype'] != 'bf16': raise ValueError('Requires G8, beta0, bf16')
    integers = expected - {'learning_rate', 'beta', 'temperature', 'top_p', 'dtype', 'max_grad_norm'}
    if any(type(cfg[k]) is not int or cfg[k] < (0 if k=='seed' else 1) for k in integers): raise ValueError('Invalid integer setting')
    if cfg['prompts_per_microbatch'] not in (8,16) or cfg['prompts_per_microbatch']*cfg['gradient_accumulation_steps'] not in (8,16):
        raise ValueError('Expected effective8/16 prompts; fallback8x2 keeps16')
    if cfg['generation_batch_size'] not in (1,2,4,8): raise ValueError('Generation microbatch must divide8')
    if any(not math.isfinite(cfg[k]) or cfg[k]<=0 for k in ('learning_rate','temperature','top_p','max_grad_norm')) or cfg['top_p']>1:
        raise ValueError('Invalid numeric setting')
    if cfg['checkpoint_steps'] != 25 or cfg['evaluation_steps'] != 25: raise ValueError('Checkpoint/evaluate every25 batches')
    return cfg


def decode_candidate(tokens, tokenizer, stops, mask_stop_padding=False):
    if tokenizer.eos_token_id in tokens: tokens=tokens[:tokens.index(tokenizer.eos_token_id)+1]
    if not tokens:raise RuntimeError('Empty generation')
    raw=tokenizer.decode(tokens,skip_special_tokens=True)
    positions=[raw.find(s) for s in stops if s in raw];cut=min(positions) if positions else None
    if mask_stop_padding and cut is not None:
        # EOS is also PAD for Qwen. A row finished by stop-string may acquire
        # padded EOS while the other seven rows continue. None enter training loss.
        for end in range(1,len(tokens)+1):
            prefix=tokenizer.decode(tokens[:end],skip_special_tokens=True)
            if any(s in prefix for s in stops):tokens=tokens[:end];break
    return {'tokens':tokens,'completion':raw[:cut] if cut is not None else raw,
            'generated_tokens':len(tokens),'stopped_by_string':cut is not None,
            'truncated':cut is None and tokens[-1]!=tokenizer.eos_token_id}


class Policy:
    def __init__(self, model, tokenizer, cfg, stops):
        self.model, self.tokenizer, self.cfg, self.stops = model, tokenizer, cfg, stops
        from grpo.public_example_protocol import load_contract
        self.eval_cfg = load_contract()[0]['rl_evaluation']

    def encode(self, row, evaluation=False):
        ids = self.tokenizer.encode(row['prompt'], add_special_tokens=False)
        limit = self.eval_cfg['max_prompt_tokens'] if evaluation else self.cfg['max_prompt_tokens']
        if not ids or len(ids) > limit: raise ValueError('Empty/overlong prompt; no silent truncation: '+row['task_id'])
        return ids

    def sample(self, row, seed=None, evaluation=False):
        from transformers import GenerationConfig, set_seed
        if seed is not None: set_seed(seed)
        tokenizer, cfg, model = self.tokenizer, self.cfg, self.model
        if evaluation:
            cfg = {**cfg, **self.eval_cfg, 'max_completion_length': self.eval_cfg['max_new_tokens']}
        ids = self.encode(row, evaluation=evaluation); device = next(model.parameters()).device
        inputs = torch.tensor([ids], device=device)
        # Evaluation must keep the frozen eight-return decoder; changing this for
        # memory reasons requires a separately identified evaluation protocol.
        size = 8 if evaluation else cfg['generation_batch_size']; candidates = []
        with evaluation_mode(model), torch.inference_mode():
            for start in range(0,8,size):
                gc = GenerationConfig(do_sample=True, num_return_sequences=size, temperature=cfg['temperature'],
                    top_p=cfg['top_p'], top_k=0, repetition_penalty=1., max_new_tokens=cfg['max_completion_length'],
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    use_cache=True, stop_strings=self.stops or None)
                # Do not let model generation defaults replace DAPO's top_p=1.
                overrides = {'use_model_defaults': False} if 'dapo' in cfg and not evaluation else {}
                batch = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       generation_config=gc, tokenizer=tokenizer, **overrides)[:,len(ids):].tolist()
                for tokens in batch:
                    candidates.append(decode_candidate(tokens,tokenizer,self.stops,mask_stop_padding=not evaluation))
        return candidates


def batch_samples(policy, rows, out, batch_step, cursor, binding):
    folder = Path(out)/'batches'/f'{batch_step:06d}'
    identity = {'run': binding, 'batch_step': batch_step, 'cursor': cursor,
                'policy_hash': policy_hash(policy.model), 'task_ids': [r['task_id'] for r in rows]}
    reservation = folder/'reservation.json'; target = folder/'samples.json'
    if reservation.exists():
        if read_json(reservation) != identity: raise ValueError('Sampling reservation belongs to another policy/cursor')
        if not target.exists(): raise RuntimeError('Incomplete sampling reservation; refusing automatic resampling/exposure reuse. Preserve files for recovery.')
    else: write_json(reservation, identity)
    if target.exists():
        data = read_json(target)
        if data['identity'] != identity or fingerprint(data['groups']) != data['groups_sha256'] or digest(folder/'post-generation-rng.pt') != data['rng_sha256']:
            raise ValueError('Corrupt rollout cache')
        restore_rng(torch.load(folder/'post-generation-rng.pt', map_location='cpu', weights_only=False))
        return data['groups']
    groups = []
    for row in rows:
        public = {'task_id': row['task_id'], 'prompt': row['prompt']}
        groups.append({'task_id': row['task_id'], 'prompt_ids': policy.encode(public),
                       'candidates': policy.sample(public)})
    save_tensor(folder/'post-generation-rng.pt', rng_state())
    write_json(target, {'identity': identity, 'groups': groups, 'groups_sha256': fingerprint(groups),
                        'rng_sha256': digest(folder/'post-generation-rng.pt')})
    return groups


def score_groups(groups, rows, backend, folder):
    task_map = {r['task_id']: r for r in rows}
    binding = fingerprint({'samples': groups, 'tasks': rows, 'judge': backend.identity})
    path = Path(folder)/'rewards.json'
    if path.exists():
        result = read_json(path)
        if result['binding'] != binding: raise ValueError('Changed reward cache')
        results = result['results']
    else:
        requests = [(c['completion'], task_map[g['task_id']]) for g in groups for c in g['candidates']]
        results = backend.batch(requests)
        write_json(path, {'binding': binding, 'results': results})
    if len(results) != len(groups)*8: raise ValueError('Incomplete reward results')
    for i,g in enumerate(groups):
        rr = results[8*i:8*i+8]
        if any(r['task_id'] != g['task_id'] or r['tests_sha256'] != fingerprint(task_map[g['task_id']]['hidden_pytest'])
               or type(r['reward']) is not int or r['reward'] not in (0,1) for r in rr):
            raise ValueError('Misaligned/nonbinary hidden reward')
        g['rewards'] = [r['reward'] for r in rr]
    return groups


def run(policy, optimizer, tasks, schedule, cfg, output, binding, backend, evaluate=None,
        resume=False, stop_after=None, observer=None, dynamic=False):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    update_policy = update
    if 'dapo' in cfg:
        if not dynamic or cfg['top_p'] != 1.0:
            raise ValueError('DAPO requires dynamic sampling and full temperature sampling')
        from grpo.kodcode_dapo import update as update_policy
    recovery = Recovery(out, binding)
    state = {'batch_step': 0, 'optimizer_steps': 0, 'cursor': 0, 'exposures': {}}
    if resume: state = recovery.load(policy.model, optimizer)
    else:
        if (out/'recovery/latest.json').exists(): raise ValueError('Recovery exists; use --resume')
        recovery.commit(policy.model, optimizer, state)
    lookup = {r['task_id']: r for r in tasks}
    if len(lookup) != len(tasks): raise ValueError('Duplicate task IDs')
    def validate_cursor():
        ledger = dict(Counter(r['task_id'] for r in schedule[:state['cursor']]))
        if ledger != state['exposures'] or any(n>2 for n in ledger.values()): raise ValueError('Exposure ledger/cursor mismatch')
    validate_cursor()
    def finish_due(final=False):
        if state['batch_step'] and (state['batch_step']%cfg['checkpoint_steps']==0 or final):
            cp = recovery.checkpoint(policy.model, policy.tokenizer, state)
            if evaluate: evaluate(policy, state.copy(), cp)
    finish_due(final=state['cursor']==len(schedule) or state['batch_step']==cfg['max_batches'])
    effective = cfg['prompts_per_microbatch']*cfg['gradient_accumulation_steps']
    if dynamic and (len(schedule)!=len(lookup) or {r['task_id'] for r in schedule}!=set(lookup)
                    or any(r['exposure']!=1 for r in schedule) or cfg['num_generations']!=8):
        raise ValueError('Dynamic sampling requires a single pass and G=8')
    limit = min(cfg['max_batches'], stop_after if stop_after is not None else cfg['max_batches'])
    while state['cursor'] < len(schedule) and state['batch_step'] < limit:
        started = time.monotonic(); planned = schedule[state['cursor']:state['cursor']+effective]
        rows = [lookup[r['task_id']] for r in planned]
        if len({r['task_id'] for r in rows}) != len(rows): raise ValueError('Batch has duplicate tasks')
        for r in planned:
            if state['exposures'].get(r['task_id'],0)+1 != r['exposure'] or r['exposure']>2:
                raise ValueError('Exposure cap/order violated')
        step = state['batch_step']+1
        extra = {}
        if dynamic:
            from grpo.kodcode_dynamic import collect
            groups, extra = collect(policy, lookup, schedule, state['cursor'], effective,
                                    out, step, binding, backend)
            planned = schedule[state['cursor']:state['cursor']+extra['attempted_groups']]
        else:
            groups = batch_samples(policy, rows, out, step, state['cursor'], binding)
            groups = score_groups(groups, rows, backend, out/'batches'/f'{step:06d}')
        before = policy_hash(policy.model)
        metrics = update_policy(policy.model, optimizer, groups, cfg)
        if dynamic:
            if metrics['effective_groups'] != effective or metrics['optimizer_step_skipped']:
                raise RuntimeError('Invalid dynamic batch')
            metrics.update(extra, cumulative_candidates=(state['cursor']+len(planned))*8,
                           selected_reward=metrics['train_reward'], train_reward=extra['all_sampled_reward'],
                           entropy_scope='selected groups only, before top-p',
                           length_scope='selected groups only')
        after = policy_hash(policy.model)
        if metrics['optimizer_step_skipped'] and after != before: raise RuntimeError('Zero-variance batch changed parameters')
        state['batch_step'] = step; state['cursor'] += len(planned)
        state['optimizer_steps'] += metrics.get('optimizer_steps_taken', int(not metrics['optimizer_step_skipped']))
        state['exposures'] = dict(Counter(r['task_id'] for r in schedule[:state['cursor']]))
        validate_cursor()
        stats = {**metrics, 'batch_step': step, 'optimizer_steps': state['optimizer_steps'], 'cursor': state['cursor'],
                 'unique_training_tasks': len(state['exposures']), 'max_exposures': max(state['exposures'].values()),
                 'parameters_changed': after != before, 'policy_hash': after,
                 'task_ids': [g['task_id'] for g in groups], 'seconds': time.monotonic()-started}
        append_json(out/'steps.jsonl', stats)
        recovery.commit(policy.model, optimizer, state)
        if observer: observer(stats, optimizer)
        print(json.dumps({k:v for k,v in stats.items() if k not in ('task_ids','policy_hash')}),flush=True)
        finish_due(final=state['cursor']==len(schedule) or step==limit)
    if dynamic and state['cursor']==len(schedule) and state['batch_step']<cfg['max_batches']:
        raise RuntimeError('Insufficient mixed groups for target budget')
    write_json(out/'status.json', {'state': state, 'complete': state['cursor']==len(schedule) or state['batch_step']==cfg['max_batches'],
                                 'stopped_at_requested_limit': state['batch_step']==limit, 'training_reference': 'frozen old SFT, new RL LoRA only'})
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'grpo/configs/kodcode16.json')
    p.add_argument('--pool', type=Path)
    p.add_argument('--dynamic-sha256', help='Enable fixed 16 mixed groups on extended A pool')
    p.add_argument('--dapo-config', type=Path, help='Enable DAPO on the frozen dynamic A pool')
    p.add_argument('--example-arm', choices=('a','b'), help='Matched 50-batch example experiment with a common holdout')
    p.add_argument('--eval-mode', choices=('full461','pilot237'), default='full461')
    p.add_argument('--sandboxfusion-url', default=None); p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-batch', type=int)
    a = p.parse_args(); cfg = load_settings(a.config)
    if a.stop_after_batch is not None and a.stop_after_batch<1:p.error('stop-after-batch must be positive')
    from grpo.public_example_protocol import DEFAULT, load_contract
    protocol, eval_tasks, _, _ = load_contract()
    monitor = []
    if a.dapo_config:
        from grpo.kodcode_dapo import POOL_SHA256, configure
        if a.dynamic_sha256 and a.dynamic_sha256 != POOL_SHA256:
            p.error('DAPO requires the frozen extended A pool')
        a.dynamic_sha256 = POOL_SHA256
    if a.dynamic_sha256:
        if a.example_arm or a.pool or a.eval_mode!='full461' or cfg!=read_json(ROOT/'grpo/configs/kodcode16.json'):
            p.error('Dynamic sampling requires the default config and full461')
        cfg = {**cfg,'max_batches':50}
        if a.dapo_config:
            cfg = configure(cfg, read_json(a.dapo_config))
    elif a.example_arm:
        from grpo.kodcode_ab import load_experiment
        if a.pool or cfg != read_json(ROOT/'grpo/configs/kodcode16.json'):
            p.error('Example experiment requires the fixed pool and kodcode16 settings')
        tasks,schedule,pool,monitor = load_experiment(a.example_arm)
        cfg = {**cfg,'max_batches':50}
    else:
        tasks,schedule,pool = load_pool(a.pool) if a.pool else load_pool()
    expected = protocol['baseline']['model']['weights']; model_path = a.model.resolve()
    if {x.name for x in model_path.glob('*.safetensors')} != set(expected) or (model_path/'adapter_config.json').exists():
        raise ValueError('Requires exactly the frozen old merged SFT, not a new SFT/GRPO adapter')
    for name,value in expected.items():
        if digest(model_path/name) != value: raise ValueError('Old SFT weights changed')
    env = environment()
    from grpo.kodcode_judge import KodCodeJudge
    from grpo.backend import LocalJudge
    backend = KodCodeJudge(a.sandboxfusion_url,example_split='train' if a.example_arm or a.dynamic_sha256 else None)
    if a.dynamic_sha256:
        from grpo.kodcode_dynamic import dynamic_pool
        tasks,schedule,pool,monitor = dynamic_pool(backend,a.dynamic_sha256)
    monitor_backend = KodCodeJudge(a.sandboxfusion_url,example_split='monitor') if monitor else None
    eval_backend = LocalJudge(execution_backend='sandboxfusion', url=a.sandboxfusion_url)
    from grpo.kodcode_eval import verify_backend
    verify_backend(eval_backend,protocol)
    eval_ids = frozen_eval_ids(eval_tasks, a.eval_mode)
    identity = {'schema': 'kodcode-grpo-structural-v1', 'config': cfg, 'pool': pool,
                'old_sft_weights': expected, 'model_metadata': {x.name:digest(x) for x in sorted(model_path.glob('*.json'))},
                'eval_protocol_sha256': digest(DEFAULT/'protocol.json'), 'evaluation_mode': a.eval_mode,
                'evaluation_task_ids': eval_ids, 'judge': backend.identity, 'evaluation_judge': eval_backend.identity,
                'code': source_hashes()}
    if monitor:
        identity.update(schema='kodcode-dynamic-a-v1' if a.dynamic_sha256 else 'kodcode-example-ab-v2',monitor_judge=monitor_backend.identity,
                        monitor_ids=[t['task_id'] for t in monitor])
    if a.dapo_config:
        identity['schema'] = 'kodcode-dapo-v1'
    binding = fingerprint(identity); out = a.output.resolve()
    if (out/'run.json').exists():
        if not a.resume or read_json(out/'run.json')['identity'] != identity: raise ValueError('Resume requires identical run identity')
    else:
        if a.resume or (out.exists() and any(out.iterdir())): raise ValueError('Use a fresh output or existing run with --resume')
        write_json(out/'run.json', {'identity': identity, 'fingerprint': binding, 'environment': env})
    from transformers import set_seed
    from peft import get_peft_model
    from grpo.train import lora_configuration
    set_seed(cfg['seed']); model, tok = load_model(model_path, cfg['dtype'], require_merge=False)
    model = get_peft_model(model, lora_configuration(cfg))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p=0.
    if any(p.requires_grad for name,p in model.named_parameters() if 'lora_' not in name): raise RuntimeError('Only new LoRA may train')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache=False; model.train()
    policy = Policy(model, tok, cfg, protocol['rl_evaluation']['stop_strings'])
    # Validate all prompts before the first exposure/optimizer update.
    lengths = [len(policy.encode(r)) for r in tasks + monitor + [t for t in eval_tasks if t['task_id'] in eval_ids]]
    write_json(out/'length-check.json', {'rows': len(lengths), 'max_tokens': max(lengths), 'truncated': False})
    optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=cfg['learning_rate'], weight_decay=0.)
    def evaluate(current, state, checkpoint):
        from grpo.kodcode_eval import evaluate as evaluate_dev
        if monitor:
            from grpo.kodcode_ab import evaluate_monitor
            evaluate_monitor(current,monitor_backend,monitor,out/'monitor'/checkpoint.name,policy_hash(current.model))
        return evaluate_dev(current, eval_backend, out/'evaluation'/checkpoint.name, eval_ids, policy_hash(current.model))
    run(policy, optimizer, tasks, schedule, cfg, out, binding, backend, evaluate,
        resume=a.resume, stop_after=a.stop_after_batch, dynamic=bool(a.dynamic_sha256))


if __name__=='__main__': main()
