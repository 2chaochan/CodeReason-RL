"""Build a deterministic new RL pool. CPU only; all code executes in SandboxFusion.

python scripts/prepare_kodcode_rl_pool.py --target 4000 --workers 4
Safe to resume: individual reference gates bind source, tests and runner hashes.
"""
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from grpo.kodcode_pool import convert, judge, judge_pair, fingerprint, exposure_schedule, RUNNER
from prepare_mbpp_grpo import read_sources, entity, sha256
from prepare_mbpp_test_comparison import alpha_code
from codereason.sandbox.client import InfrastructureError

REVISION = 'dcf78a8bbba9a613b596ce993c4921a38687dfcc'
PARQUET_SHA = 'cd777b078dd700d7e87c2f42ae2cb1d28de91625da92066fffda219eb9193c93'
OUT = ROOT / 'data/processed/KodCode-RL-Pool-v1'
REPORT = ROOT / 'reports/experiments/kodcode-rl-pool-v1'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8', newline='\n')
    temp.replace(path)


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8', newline='\n')


class Dedup:
    def __init__(self):
        self.text = defaultdict(list); self.code = defaultdict(list); self.alpha = defaultdict(list)
        self.words = {}; self.postings = defaultdict(set); self.texts = {}

    def add(self, tid, text, code):
        e = entity(tid, text, code); a = alpha_code(code)
        self.text[e['text_key']].append(tid)
        if e['code_key']: self.code[e['code_key']].append(tid)
        if a: self.alpha[a].append(tid)
        words = set(e['text_key'].split()); self.words[tid] = words; self.texts[tid] = e['text_key']
        for word in words: self.postings[word].add(tid)

    def hits(self, text, code):
        e = entity('', text, code); a = alpha_code(code); hits = []
        for reason, ids in [('normalized_text', self.text.get(e['text_key'], [])),
                            ('reference_ast', self.code.get(e['code_key'], [])),
                            ('reference_alpha_ast', self.alpha.get(a, []))]:
            hits.extend({'reason': reason, 'other': tid} for tid in ids)
        words = set(e['text_key'].split()); overlap = Counter()
        for word in words: overlap.update(self.postings.get(word, ()))
        for tid, common in overlap.items():
            if self.texts[tid] == e['text_key']: continue
            if common / max(1, len(words) + len(self.words[tid]) - common) < .7: continue
            ratio = difflib.SequenceMatcher(None, e['text_key'], self.texts[tid], autojunk=False).ratio()
            if ratio >= .9: hits.append({'reason': 'near_text', 'other': tid, 'ratio': ratio})
        return hits


def prepare():
    import pyarrow.parquet as pq
    source = ROOT / 'data/raw/KodCode-Light-RL-10K/data/train-00000-of-00001.parquet'
    if sha256(source) != PARQUET_SHA: raise ValueError('KodCode pinned parquet changed')
    cached = REPORT / 'preparation.json'
    if cached.exists() and (OUT / 'candidates.private.jsonl').exists():
        binding = json.loads(cached.read_text(encoding='utf8'))
        if sha256(OUT / 'candidates.private.jsonl') != binding['candidate_sha256']: raise ValueError('Static cache changed')
        # The conversion implementation must remain identical. Updating only the
        # runner for paired execution does not change static candidate contents.
        if binding.get('conversion_sha256') == fingerprint(__import__('inspect').getsource(convert)):
            for path, expected in binding['implementation'].items():
                if path not in ('scripts/prepare_kodcode_rl_pool.py', 'grpo/kodcode_pool.py') and sha256(ROOT/path) != expected:
                    raise ValueError('Dedup implementation changed')
            for value in binding['reserved']['sft']:
                if sha256(ROOT/value['path']) != value['sha256']: raise ValueError('Reserved SFT changed')
            binding['implementation'] = {path: sha256(ROOT/path) for path in binding['implementation']}
            dump(cached, binding)
            return [json.loads(line) for line in (OUT/'candidates.private.jsonl').read_text(encoding='utf8').splitlines()], binding
    rows = pq.read_table(source).to_pylist()
    if len(rows) != 10000: raise ValueError('Wrong source row count')
    splits, entities, raw, sources = read_sources(ROOT)
    reserved = sum((splits[s] for s in ('train', 'validation', 'test', 'prompt')), [])
    he = pq.read_table(ROOT / 'data/raw/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet').to_pylist()
    assert len(reserved) == 974 and len(he) == 164
    dedup = Dedup()
    for tid in reserved: dedup.add(tid, entities[tid]['text'], raw[tid]['code'])
    for r in he: dedup.add(r['task_id'], entities[r['task_id']]['text'], r['prompt'] + r['canonical_solution'])
    # Additional exact/near exclusion against both old and recovered SFT cohorts:
    # these are explicitly new RL tasks, not another pass over SFT instructions.
    sft_sources = []
    for relative in ['data/processed/CodeAlpaca-3K/train.jsonl', 'data/processed/CodeAlpaca-3K/test.jsonl',
                     'data/processed/CodeAlpaca-Wide-SFT/train.jsonl', 'data/processed/CodeAlpaca-Wide-SFT/validation.jsonl']:
        p = ROOT / relative
        sft_sources.append({'path': relative, 'sha256': sha256(p)})
        for i, line in enumerate(p.read_text(encoding='utf8').splitlines()):
            r = json.loads(line); dedup.add(relative + ':' + str(i), r['instruction'], r['output'])
    print('RESERVED MBPP974 HumanEval164 and old/wide SFT', flush=True)
    excluded = []; candidates = []
    order = sorted(enumerate(rows), key=lambda ir: hashlib.sha256(('42:' + ir[1]['question_id']).encode()).hexdigest())
    for ordinal, (index, row) in enumerate(order):
        if ordinal % 500 == 0: print('STATIC_PROGRESS', ordinal, 'candidates', len(candidates), flush=True)
        try:
            task = convert(row)
            # Ordinary CPU Python dependencies only. Restrict platform-dependent
            # tasks rather than silently patching original tests or references.
            imports = set()
            for source_code in (row['solution'], row['test']):
                for n in ast.walk(ast.parse(source_code)):
                    if isinstance(n, ast.Import): imports.update(a.name.split('.')[0] for a in n.names)
                    if isinstance(n, ast.ImportFrom): imports.add((n.module or '').split('.')[0])
            unsupported = imports - set(sys.stdlib_module_names) - {'pytest', 'numpy', 'solution'}
            if unsupported: raise ValueError('unsupported_dependency:' + ','.join(sorted(unsupported)))
            hits = dedup.hits(row['question'], row['solution'])
            if hits:
                excluded.append({'question_id': row['question_id'], 'source_row': index, 'reason': 'overlap', 'hits': hits})
                continue
            dedup.add(task['task_id'], row['question'], row['solution'])
            task['source_row'] = index; task['imports'] = sorted(imports)
            candidates.append(task)
        except (ValueError, SyntaxError) as exc:
            excluded.append({'question_id': row['question_id'], 'source_row': index, 'reason': str(exc)})
    lines(REPORT / 'static-exclusions.jsonl', excluded)
    lines(OUT / 'candidates.private.jsonl', candidates)
    binding = {'source': {'repo': 'KodCode/KodCode-Light-RL-10K', 'revision': REVISION,
                          'rows': 10000, 'sha256': PARQUET_SHA, 'license': 'CC-BY-NC-4.0'},
               'reserved': {'mbpp': 974, 'humaneval': 164, 'sources': sources, 'sft': sft_sources},
               'candidate_count': len(candidates), 'static_exclusions': dict(Counter(r['reason'] for r in excluded)),
               'conversion_sha256': fingerprint(__import__('inspect').getsource(convert)),
               'candidate_sha256': sha256(OUT / 'candidates.private.jsonl'),
               'static_exclusions_sha256': sha256(REPORT / 'static-exclusions.jsonl'),
               'implementation': {p: sha256(ROOT / p) for p in ['scripts/prepare_kodcode_rl_pool.py', 'grpo/kodcode_pool.py',
                                'scripts/prepare_mbpp_grpo.py', 'scripts/prepare_mbpp_test_comparison.py']}}
    dump(REPORT / 'preparation.json', binding)
    print('STATIC', len(candidates), binding['static_exclusions'], flush=True)
    return candidates, binding


def verify(task):
    binding = fingerprint({'task': task, 'runner': RUNNER})
    p = REPORT / 'reference-gates' / (fingerprint(task['task_id']) + '.json')
    if p.exists():
        cached = json.loads(p.read_text(encoding='utf8'))
        if cached['binding'] == binding: return cached
    # API failures do not become negative rewards or exclusions.
    for attempt in range(3):
        try:
            original, hidden, execution = judge_pair(task['reference_code'], task['original_pytest'], task['hidden_pytest'])
            result = {'task_id': task['task_id'], 'binding': binding, 'original': original, 'hidden': hidden,
                      'execution': execution,
                      'accepted': bool(original['all_pass'] and hidden and hidden['all_pass'])}
            dump(p, result)
            return result
        except InfrastructureError:
            if attempt == 2: raise
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--target', type=int, default=4000)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--static-only', action='store_true')
    args = p.parse_args()
    if not 3000 <= args.target <= 5000 or not 1 <= args.workers <= 8: raise ValueError('Unsupported target/workers')
    manifest = OUT / 'manifest.json'
    if manifest.exists():
        m = json.loads(manifest.read_text(encoding='utf8'))
        for name, value in m['artifacts'].items():
            if sha256(OUT / name) != value['sha256']: raise ValueError('Frozen pool changed: ' + name)
        print('Already frozen and verified; no writes.'); return
    candidates, preparation = prepare()
    if args.static_only: return
    control = judge('def control(x): return x + 1\n', 'from solution import control\ndef test_a(): assert control(1)==2\ndef test_b(): assert control(2)==3\n')
    negative = judge('def control(x): return 0\n', 'from solution import control\ndef test_a(): assert control(1)==2\ndef test_b(): assert control(2)==3\n')
    zero = judge('def control(x): return 0\n', 'from solution import control\n')
    if not control['all_pass'] or negative['all_pass'] or zero['all_pass']: raise ValueError('Sandbox gate controls failed')
    dump(REPORT / 'controls.json', {'positive': control, 'wrong_solution': negative, 'zero_tests': zero})
    selected = []; results = []; start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for offset in range(0, len(candidates), 32):
            batch = candidates[offset:offset + 32]
            for task, result in zip(batch, executor.map(verify, batch)):
                results.append(result)
                if result['accepted'] and len(selected) < args.target: selected.append(task)
            progress = {'status': 'reference_validation', 'checked': len(results), 'selected': len(selected),
                        'target': args.target, 'reference_failed': sum(not r['accepted'] for r in results),
                        'seconds': round(time.time() - start, 1), 'gpu_used': False}
            dump(REPORT / 'progress.json', progress); print(json.dumps(progress), flush=True)
            if len(selected) == args.target: break
    if len(selected) < args.target: raise ValueError('Insufficient verified tasks; pool not frozen')
    # Model-visible and private data are physically separate artifacts.
    public = [{'task_id': t['task_id'], 'split': 'train', 'prompt': t['prompt'], 'max_exposures': 2} for t in selected]
    lines(OUT / 'tasks.private.jsonl', selected); lines(OUT / 'prompts.public.jsonl', public)
    lines(OUT / 'schedule.jsonl', exposure_schedule(selected))
    lines(REPORT / 'reference-results.jsonl', results)
    summary = {'status': 'frozen', 'tasks': len(selected), 'target': args.target, 'gpu_used': False,
               'preparation': preparation, 'checked': len(results), 'reference_failed': sum(not r['accepted'] for r in results),
               'hidden_test_functions': dict(sorted(Counter(t['hidden_test_function_count'] for t in selected).items())),
               'hidden_collected_cases': dict(sorted(Counter(r['hidden']['collected'] for r in results if r['task_id'] in {t['task_id'] for t in selected}).items())),
               'schedule': {'epochs': 2, 'max_exposures_per_task': 2, 'total_prompt_visits': 2 * len(selected),
                            'seed': 42, 'samples_per_visit': 8,
                            'enforcement': 'Future trainer must consume schedule once with a persisted cursor. No repeat/resampling after2 exposures; skipped all-correct/all-wrong groups still consume their visit.'},
               'reference_gate': 'Original pytest AND hidden pytest all pass, no skipped cases, at least2 hidden functions/cases. Dataset code runs only inside network-disabled SandboxFusion.',
               'reward_policy': 'Future RL: strict binary all-hidden-tests pass. Public example is never rewarded. No model difficulty filtering in this preparation.',
               'dedup_policy': 'Reuse wide SFT normalized text / AST / alpha-AST + Jaccard>=0.7 and SequenceMatcher>=0.9; against all974 MBPP,164 HumanEval, old and wide SFT; same checks internally. Lexical/structural heuristics do not prove absence of all semantic/pretraining overlap.',
               'evaluation_protocol_sha256': sha256(ROOT / 'reports/experiments/public-example-protocol-v1/protocol.json'),
               'artifacts': {n: {'sha256': sha256(OUT / n)} for n in ['tasks.private.jsonl', 'prompts.public.jsonl', 'schedule.jsonl']},
               'reference_results_sha256': sha256(REPORT / 'reference-results.jsonl')}
    dump(manifest, summary); dump(REPORT / 'summary.json', summary)
    dump(REPORT / 'progress.json', {'status': 'complete', 'tasks': len(selected), 'gpu_used': False})
    print('FROZEN', len(selected), sha256(manifest), flush=True)


if __name__ == '__main__': main()
