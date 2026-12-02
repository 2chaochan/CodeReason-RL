"""Import selected SFT evidence and adapter bytes; never execute archive content."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--run-id', default='sft4090-20261202')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.run_id):
        parser.error('Invalid run ID')
    root = Path(__file__).resolve().parents[1]
    report = root / 'reports/experiments' / args.run_id
    adapter = root / 'models/adapters' / args.run_id
    raw_logs = root / 'outputs/imported' / args.run_id
    if report.exists() or adapter.exists():
        raise FileExistsError('Run already imported; choose a new run ID')
    train_files = {'run.json', 'metrics.json', 'trainer_state.json', 'length-report.json',
                   'requirements.actual.txt', 'source-train.py', 'source-data_utils.py',
                   'source-config.json', 'generation-check.txt'}
    eval_files = {'run.json', 'summary.json', 'base.jsonl', 'sft.jsonl'}
    adapter_files = {'README.md', 'adapter_model.safetensors', 'adapter_config.json',
                     'chat_template.jinja', 'tokenizer_config.json', 'special_tokens_map.json',
                     'added_tokens.json', 'vocab.json', 'merges.txt', 'tokenizer.json'}
    files, skipped = [], []
    with tarfile.open(args.archive, 'r|gz') as archive:
        for member in archive:
            source = PurePosixPath(member.name)
            if source.is_absolute() or '..' in source.parts:
                raise ValueError('Unsafe archive path')
            if not member.isfile():
                continue
            name = member.name
            path = None
            if source.parent.as_posix() == 'outputs/sft4090' and source.name in train_files:
                path = report / 'training' / source.name
            elif source.parent.as_posix() == 'outputs/sft4090/adapter' and source.name in adapter_files:
                path = adapter / source.name
            elif re.fullmatch(r'outputs/sft4090-comparison[^/]*/(?:run|summary|base|sft)\.jsonl?', name) and source.name in eval_files:
                path = report / 'evaluation' / source.name
            elif name == 'codereason-sft/sft/evaluate_sft.py':
                path = report / 'evaluation/source-evaluate_sft.py'
            elif name == 'codereason-sft/sft/config.4090.json':
                path = report / 'training/config.4090.json'
            elif name == 'outputs/sft4090-console.log':
                path = raw_logs / 'training-console.log'
            elif re.fullmatch(r'outputs/sft4090-comparison[^/]*\.log', name):
                path = raw_logs / 'evaluation-console.log'
            if path is None:
                skipped.append({'path': name, 'bytes': member.size})
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            hasher, count = hashlib.sha256(), 0
            with archive.extractfile(member) as stream, path.open('wb') as output:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    output.write(block)
                    hasher.update(block)
                    count += len(block)
            if count != member.size:
                raise ValueError('Incomplete archive member')
            files.append({'source_member': name, 'local_path': path.relative_to(root).as_posix(),
                          'bytes': count, 'sha256': hasher.hexdigest()})
    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    run = load(report / 'training/run.json')
    metrics = load(report / 'training/metrics.json')
    evaluation = load(report / 'evaluation/run.json')
    for key in ('train', 'validation'):
        name = 'train.jsonl' if key == 'train' else 'test.jsonl'
        assert digest(root / 'data/processed/CodeAlpaca-3K' / name) == run['data'][key]['sha256']
    for name, sha in run['code_sha256'].items():
        assert digest(report / 'training' / ('source-' + name)) == sha
    assert digest(report / 'evaluation/source-evaluate_sft.py') == evaluation['script_sha256']
    assert evaluation['training_fingerprint'] == run['fingerprint']
    assert evaluation['model'] == run['model']
    assert evaluation['data']['sha256'] == run['data']['validation']['sha256']
    state = load(report / 'training/trainer_state.json')
    assert state['best_model_checkpoint'] == metrics['best_checkpoint']
    assert state['best_metric'] == metrics['best_validation_loss']
    assert state['global_step'] == 366 and metrics['adapter_parameters_changed']
    # Keep a small, reviewable adapter configuration in Git, without weights/tokenizer duplication.
    (report / 'training/adapter_config.json').write_bytes((adapter / 'adapter_config.json').read_bytes())
    # Retain raw console bytes locally; export only structured metric events for Git.
    raw = (raw_logs / 'training-console.log').read_text(encoding='utf-8', errors='replace')
    clean = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', raw)
    events = [line.strip() for line in clean.splitlines()
              if line.strip().startswith(("{'loss':", "{'eval_loss':", "{'train_runtime':"))]
    (report / 'training/console-metrics.log').write_text('\n'.join(events) + '\n', encoding='utf-8', newline='\n')
    manifest = {'source_archive': args.archive.name, 'source_bytes': args.archive.stat().st_size,
                'source_sha256': digest(args.archive), 'run_id': args.run_id,
                'files': files, 'skipped_members': skipped,
                'verification': {'archive_read_to_end': True, 'training_data_hashes_match': True,
                    'training_source_hashes_match': True, 'evaluation_source_hash_matches': True,
                    'evaluation_matches_training_fingerprint': True, 'checkpoint_metadata_matches': True},
                'note': 'Model/tokenizer and raw logs stored locally in ignored paths. Nested archives not extracted. No code or pickle loaded.'}
    (report / 'import-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({'report': str(report), 'adapter': str(adapter), 'files': len(files), 'skipped': len(skipped)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
