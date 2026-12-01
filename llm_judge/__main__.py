"""CLI: python -m llm_judge --help. Original dataset files are read-only inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from . import PROMPT_VERSION
from .client import Client
from .config import Config, ConfigError, load_env
from .judge import Judge, digest, run_fingerprint, validate_row

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'data/processed/CodeAlpaca-20k/code_alpaca_20k_case5_logic.json'


def previous_results(path, run_id):
    """Validate provenance before resuming; repair only a torn final JSONL write."""
    previous, offset, truncate_at = {}, 0, None
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            item = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i == len(lines) - 1 and not line.endswith(b'\n') and previous:
                truncate_at = offset
                break
            raise ValueError('结果文件包含损坏记录，未覆盖；请使用新的输出路径') from None
        if not isinstance(item, dict) or item.get('tool') != 'codereason_llm_judge' or item.get('run_id') != run_id:
            raise ValueError('结果文件的数据来源、模型配置或提示词版本不一致；请使用新输出路径')
        if not isinstance(item.get('record_id'), str) or type(item.get('completed')) is not bool:
            raise ValueError('结果文件缺少断点续跑字段')
        previous[item['record_id']] = item
        offset += len(line)
    if truncate_at is not None:
        with path.open('r+b') as stream:
            stream.truncate(truncate_at)
    elif raw and not raw.endswith(b'\n'):
        with path.open('ab') as stream:
            stream.write(b'\n')
    return previous


def parser():
    p = argparse.ArgumentParser(description='LLM-as-judge：静态语义审查与测试建议；不会执行代码或修改/筛除原数据。',
        epilog='首次使用：复制 llm_judge/.env.example 为 .env 并填入配置；先 --dry-run，再默认评审 10 条。')
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='Alpaca JSON 数组输入')
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/llm_judge/results.jsonl', help='独立评审记录，仅接受 .jsonl')
    p.add_argument('--env-file', type=Path, default=Path(__file__).with_name('.env'), help='API 配置文件，默认 llm_judge/.env')
    p.add_argument('--start', type=int, default=1, help='起始序号，从 1 开始，默认 1')
    p.add_argument('--limit', type=int, default=10, help='最多评审多少条，默认 10')
    p.add_argument('--all', action='store_true', help='显式评审从 start 到文件末尾的全部数据')
    p.add_argument('--resume', action='store_true', help='断点续跑；已完成的跳过，API/格式失败的重试')
    p.add_argument('--overwrite', action='store_true', help='明确覆盖已有评审结果，不影响输入数据')
    p.add_argument('--dry-run', action='store_true', help='只检查数据与处理范围，不需要 API、不发请求、不写结果')
    p.add_argument('--check', action='store_true', help='仅检查 API 配置是否齐全，不发请求、不打印密钥')
    p.epilog += '\n严格评审及独立沙盒测试：python -m llm_judge pipeline --help'
    return p


def run(args):
    if args.resume and args.overwrite:
        raise ValueError('--resume 和 --overwrite 不能同时使用')
    load_env(args.env_file)
    config = Config.from_env()
    if args.check:
        config.validate_api()
        print(json.dumps({'configuration_ready': True, 'model': config.model, 'network_request_sent': False}, ensure_ascii=False))
        return 0
    if args.start < 1 or args.limit < 1:
        raise ValueError('--start 和 --limit 必须大于 0')
    input_path, output_path = args.input.resolve(), args.output.resolve()
    if input_path == output_path or output_path.suffix.lower() != '.jsonl':
        raise ValueError('输出必须是与输入不同的 .jsonl 评审记录文件')
    raw = input_path.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError('输入必须是 JSON 数组')
    for row in rows:
        validate_row(row)
    if args.start > len(rows) + 1:
        raise ValueError('--start 超出数据范围')
    end = len(rows) if args.all else min(len(rows), args.start - 1 + args.limit)
    indices = range(args.start - 1, end)
    source_hash = hashlib.sha256(raw).hexdigest()
    scope = {'source_rows': len(rows), 'selected_rows': len(indices), 'start_1based': args.start,
             'end_1based': end, 'max_api_calls_before_http_retries': len(indices) * (1 + config.review_passes),
             'source_sha256': source_hash, 'data_will_be_modified': False}
    if args.dry_run:
        print(json.dumps(dict(scope, dry_run=True, network_request_sent=False), ensure_ascii=False, indent=2))
        return 0
    config.validate_api()
    run_id = run_fingerprint(source_hash, config)
    previous = {}
    if output_path.exists() and not args.overwrite:
        if not args.resume:
            raise ValueError('评审结果已存在：使用 --resume 继续，或 --overwrite 明确覆盖')
        previous = previous_results(output_path, run_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    judge = Judge(config, Client(config))
    counts, written, skipped = Counter(), 0, 0
    print(json.dumps(scope, ensure_ascii=False), flush=True)
    with output_path.open('w' if args.overwrite else 'a', encoding='utf-8', newline='\n') as stream:
        for index in indices:
            row = validate_row(rows[index])
            record_hash = digest(row)
            record_id = f'{index+1}:{record_hash}'
            old = previous.get(record_id)
            if old and old['completed']:
                skipped += 1
                counts[old['status']] += 1
                continue
            result = judge.assess(row)
            result.update(tool='codereason_llm_judge', run_id=run_id, record_id=record_id,
                source_index=index, source_number=index+1, source_path=str(input_path),
                source_sha256=source_hash, record_sha256=record_hash, prompt_version=PROMPT_VERSION,
                model=config.model, settings=config.public(), timestamp_utc=datetime.now(timezone.utc).isoformat())
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            written += 1
            counts[result['status']] += 1
            print(f"{index+1}/{len(rows)}: {result['status']}", flush=True)
    # Read-only by implementation; detect concurrent external changes as well.
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != source_hash:
        raise ValueError('处理期间输入文件发生变化；本次结果带有旧来源哈希，请勿混用')
    print(json.dumps({'written': written, 'skipped': skipped, 'statuses': dict(counts),
                      'output': str(output_path), 'execution_verified': False,
                      'dataset_filtered': False}, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    try:
        arguments=list(sys.argv[1:] if argv is None else argv)
        if arguments and arguments[0]=='pipeline':
            from .strict_review import main as pipeline_main
            return pipeline_main(arguments[1:]) or 0
        return run(parser().parse_args(argv))
    except (ConfigError, ValueError, OSError) as error:
        print(f'错误：{error}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('已中断；已写入的评审记录可用 --resume 继续。', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
