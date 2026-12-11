"""Exact task exposure and rolling recovery; no sampler padding/replacement."""
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import torch
from grpo.common import ROOT, digest, fingerprint, read_json, write_json


def readlines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines()]


def load_pool(folder=ROOT/'data/processed/KodCode-RL-Pool-v1'):
    folder = Path(folder); manifest = read_json(folder/'manifest.json')
    if digest(folder/'manifest.json') != '6d0554367b461a071fb2eca90a688af1c055a402f6f322d5f0285554ea5abd2f':
        raise ValueError('Frozen KodCode pool manifest changed')
    if manifest['status'] != 'frozen' or manifest['tasks'] != 4000: raise ValueError('Expected frozen4000 pool')
    for name, value in manifest['artifacts'].items():
        if digest(folder/name) != value['sha256']: raise ValueError('Pool artifact changed')
    tasks = readlines(folder/'tasks.private.jsonl'); public = readlines(folder/'prompts.public.jsonl')
    schedule = readlines(folder/'schedule.jsonl')
    if len(tasks) != 4000 or len(public) != 4000 or len({t['task_id'] for t in tasks}) != 4000 or len(schedule) != 8000:
        raise ValueError('Wrong task/schedule size')
    for t, p in zip(tasks, public):
        if p != {'task_id': t['task_id'], 'split': 'train', 'prompt': t['prompt'], 'max_exposures': 2}:
            raise ValueError('Public/private routing mismatch')
        if t['split'] != 'train' or t['max_exposures'] != 2 or t['hidden_test_function_count'] < 2:
            raise ValueError('Invalid training task')
    ledger = Counter()
    for row in schedule:
        ledger[row['task_id']] += 1
        if ledger[row['task_id']] != row['exposure'] or ledger[row['task_id']] > 2:
            raise ValueError('Exposure cap exceeded')
    if set(ledger) != {t['task_id'] for t in tasks} or set(ledger.values()) != {2}: raise ValueError('Wrong schedule')
    return tasks, schedule, {'manifest_sha256': digest(folder/'manifest.json'), 'artifacts': manifest['artifacts']}


def trainable_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def policy_hash(model):
    import hashlib
    h = hashlib.sha256()
    for name, value in trainable_state(model).items():
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def rng_state():
    import numpy as np
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def save_tensor(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix+'.partial'); torch.save(value, partial); partial.replace(path)


class Recovery:
    def __init__(self, out, binding):
        self.out = Path(out); self.binding = binding

    def commit(self, model, optimizer, state):
        # Alternating slots preserve the previous complete state if a write dies.
        slot = 'AB'[state['batch_step'] % 2]
        path = self.out/'recovery'/f'{slot}.pt'
        save_tensor(path, {'binding': self.binding, 'state': state, 'trainable': trainable_state(model),
                           'optimizer': optimizer.state_dict(), 'rng': rng_state()})
        receipt = {'binding': self.binding, 'batch_step': state['batch_step'], 'file': path.name, 'sha256': digest(path)}
        write_json(path.with_suffix('.json'), receipt)
        write_json(self.out/'recovery/latest.json', receipt)

    def load(self, model, optimizer):
        receipt = read_json(self.out/'recovery/latest.json')
        path = self.out/'recovery'/receipt['file']
        if (receipt['binding'] != self.binding or receipt['file'] not in ('A.pt', 'B.pt')
                or digest(path) != receipt['sha256']): raise ValueError('Incomplete/foreign rolling checkpoint')
        # Only our SHA-bound, locally generated checkpoints are accepted.
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['binding'] != self.binding: raise ValueError('Wrong recovery binding')
        expected = trainable_state(model)
        if set(expected) != set(saved['trainable']): raise ValueError('Trainable parameter set changed')
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in saved['trainable'].items(): parameters[name].copy_(value)
        optimizer.load_state_dict(saved['optimizer']); restore_rng(saved['rng'])
        state = saved['state']
        if state['batch_step'] != receipt['batch_step']: raise ValueError('Checkpoint step differs')
        journal = self.out/'steps.jsonl'
        if journal.exists():
            rows = []
            for line in journal.read_text(encoding='utf8').splitlines():
                try: row = json.loads(line)
                except ValueError: break
                if row['batch_step'] <= state['batch_step']: rows.append(row)
            journal.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf8', newline='\n')
        return state

    def checkpoint(self, model, tokenizer, state):
        folder = self.out/f'checkpoint-{state["batch_step"]:06d}'
        if (folder/'complete.json').exists():
            receipt = read_json(folder/'complete.json')
            if receipt['binding'] != self.binding or receipt['policy_hash'] != policy_hash(model):
                raise ValueError('Existing checkpoint differs')
            for name, value in receipt['files'].items():
                if digest(folder/name) != value: raise ValueError('Checkpoint changed')
            return folder
        folder.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(folder); tokenizer.save_pretrained(folder)
        rolling = read_json(self.out/'recovery/latest.json')
        shutil.copyfile(self.out/'recovery'/rolling['file'], folder/'training-state.pt')
        write_json(folder/'trainer_state.json', state)
        files = {p.name: digest(p) for p in folder.iterdir() if p.is_file() and p.name != 'complete.json'}
        write_json(folder/'complete.json', {'binding': self.binding, 'policy_hash': policy_hash(model), 'files': files})
        return folder


def frozen_eval_ids(rows, mode, seed=42):
    validation = [r['task_id'] for r in rows if r['split'] == 'validation']
    training = [r['task_id'] for r in rows if r['split'] == 'train']
    if len(validation) != 87 or len(training) != 374: raise ValueError('Wrong frozen development split')
    if mode == 'pilot237': training = random.Random(seed).sample(training, 150)
    elif mode != 'full461': raise ValueError('Unknown evaluation mode')
    return validation + training
