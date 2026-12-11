"""Verify frozen pool provenance, prompt privacy, reference gates and exposure cap."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts')]
from grpo.kodcode_pool import fingerprint, RUNNER, exposure_schedule, convert
from prepare_mbpp_grpo import sha256, entity, read_sources
from prepare_mbpp_test_comparison import alpha_code
from grpo.public_example_protocol import load_contract


def readlines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def main():
    import pyarrow.parquet as pq
    folder = ROOT/'data/processed/KodCode-RL-Pool-v1'
    report = ROOT/'reports/experiments/kodcode-rl-pool-v1'
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    assert manifest['status']=='frozen' and 3000 <= manifest['tasks'] <= 5000
    for name, record in manifest['artifacts'].items(): assert sha256(folder/name)==record['sha256']
    assert sha256(report/'reference-results.jsonl')==manifest['reference_results_sha256']
    for path, expected in manifest['preparation']['implementation'].items(): assert sha256(ROOT/path)==expected
    tasks=readlines(folder/'tasks.private.jsonl'); public=readlines(folder/'prompts.public.jsonl')
    schedule=readlines(folder/'schedule.jsonl'); results=readlines(report/'reference-results.jsonl')
    by_id={r['task_id']:r for r in results}
    assert len(tasks)==manifest['tasks']==len(public)==len({t['task_id'] for t in tasks})
    assert schedule==exposure_schedule(tasks)
    assert set(Counter(x['task_id'] for x in schedule).values())=={2}
    source=ROOT/'data/raw/KodCode-Light-RL-10K/data/train-00000-of-00001.parquet'
    assert sha256(source)==manifest['preparation']['source']['sha256']
    rows=pq.read_table(source).to_pylist()
    hidden_counts=[]; totals=Counter(); seen=[set(),set(),set()]
    for task, prompt in zip(tasks,public):
        assert prompt=={'task_id':task['task_id'],'split':'train','prompt':task['prompt'],'max_exposures':2}
        assert task['split']=='train' and task['max_exposures']==2
        original=rows[task['source_row']]
        assert fingerprint(original)==task['source_record_sha256']
        assert all(task[key]==value for key,value in convert(original).items())
        assert original['solution']==task['reference_code'] and original['test']==task['original_pytest']
        before=ast.parse(task['original_pytest']); after=ast.parse(task['hidden_pytest'])
        before.body=[n for n in before.body if not isinstance(n,ast.FunctionDef) or n.name not in task['removed_public_duplicate_tests']]
        assert ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False)
        key=ast.dump(ast.parse(task['public_example']).body[0].test,include_attributes=False)
        assert not any(isinstance(n,ast.Assert) and ast.dump(n.test,include_attributes=False)==key for n in ast.walk(after))
        fs=[n for n in after.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test')]
        for f in fs:f.name='test_normalized'
        assert len({ast.dump(f,include_attributes=False) for f in fs})>=2
        result=by_id[task['task_id']]
        assert result['binding']==fingerprint({'task':task,'runner':RUNNER}) and result['accepted']
        for name in ('original','hidden'):
            gate=result[name]
            assert gate['all_pass'] and gate['collected']==gate['passed'] and not gate['skipped'] and not gate['failed']
            totals[name]+=gate['collected']
        assert result['hidden']['collected']>=2
        hidden_counts.append(result['hidden']['collected'])
        e=entity('',task['text'],task['reference_code'])
        for keys,value in zip(seen,[e['text_key'],e['code_key'],alpha_code(task['reference_code'])]):
            if value:assert value not in keys;keys.add(value)
    # Independent exact benchmark check, including MBPP train and original90 val.
    splits, entities, raw, sources=read_sources(ROOT)
    assert sources==manifest['preparation']['reserved']['sources']
    for source_record in manifest['preparation']['reserved']['sft']:
        assert sha256(ROOT/source_record['path'])==source_record['sha256']
    reserved=[(entities[k]['text'],r['code']) for k,r in raw.items()]
    he=pq.read_table(ROOT/'data/raw/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet').to_pylist()
    reserved += [(entities[r['task_id']]['text'],r['prompt']+r['canonical_solution']) for r in he]
    assert len(reserved)==1138
    for text,code in reserved:
        e=entity('',text,code)
        assert e['text_key'] not in seen[0] and e['code_key'] not in seen[1] and alpha_code(code) not in seen[2]
    load_contract()
    assert sha256(ROOT/'reports/experiments/public-example-protocol-v1/protocol.json')==manifest['evaluation_protocol_sha256']
    summary={'passed':True,'tasks':len(tasks),'original_pytest_cases_passed':totals['original'],
             'hidden_pytest_cases_passed':totals['hidden'],'minimum_hidden_cases':min(hidden_counts),
             'prompt_visits':len(schedule),'max_exposures':2,'benchmark_exact_overlaps':0,
             'benchmark_reserved':1138,'frozen_evaluation_unchanged':True,'gpu_used':False,
             'pool_manifest_sha256':sha256(folder/'manifest.json')}
    failures=Counter()
    for result in results:
        if result['accepted']:continue
        execution=result.get('execution',{}); detail=json.dumps(execution)
        if 'File too large' in detail:category='file_size_limit'
        elif execution.get('exit_code')==124:category='timeout'
        elif 'MemoryError' in detail or 'Cannot allocate memory' in detail:category='memory_limit'
        elif 'ModuleNotFoundError' in detail or 'ImportError' in detail:category='import_or_dependency'
        elif 'NameError' in detail:category='missing_name_in_reference_or_test'
        elif 'TypeError' in detail:category='type_or_interface_error'
        elif 'AssertionError' in detail:category='assertion_failure'
        else:category='other_execution_or_test_error'
        failures[category]+=1
    summary['failed_reference_gate_categories']=dict(failures)
    (report/'audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8',newline='\n')
    (report/'README.md').write_text(
        '# KodCode RL 题池 v1\n\n'
        f'已冻结 **{len(tasks):,} 道**新训练题；纯 CPU 准备与 SandboxFusion 参考解验证，没有启动模型推理或训练。\n\n'
        '| 阶段 | 数量 |\n|---|---:|\n'
        f'| 作者 RL 来源 | 10,000 |\n| 静态候选 | {manifest["preparation"]["candidate_count"]:,} |\n'
        f'| 已检查参考解 | {manifest["checked"]:,} |\n| 参考解门禁未通过 | {manifest["reference_failed"]:,} |\n'
        f'| 冻结入池 | {len(tasks):,} |\n| 预排候选组访问 | {len(schedule):,} |\n'
        f'| 入池参考解原始测试通过用例 | {totals["original"]:,} |\n| 入池参考解隐藏测试通过用例 | {totals["hidden"]:,} |\n\n'
        '每题1条公开assert，至少2个隐藏测试函数且至少2个实际pytest用例；仅隐藏测试决定未来奖励。'
        '与MBPP974和HumanEval164、旧版及宽版SFT以及题池内部进行标准化文本/AST/alpha-AST和保守近文本去重。\n\n'
        '来源 [KodCode/KodCode-Light-RL-10K](https://huggingface.co/datasets/KodCode/KodCode-Light-RL-10K)，'
        '作者 Zhangchen Xu、Yang Liu、Yueqin Yin、Mingyuan Zhou、Radha Poovendran；'
        '本筛选衍生题池沿用 CC BY-NC4.0。\n\n'
        '数据：`data/processed/KodCode-RL-Pool-v1/`；运行方法与训练路由见 `grpo/KODCODE_POOL.md`。'
        '本报告目录保存去重排除、参考解执行、运行时和独立审计记录。未跑到的静态候选不代表失败；'
        '末批可能多验证少量题，固定来源顺序中前4,000道通过者入池。\n\n'
        '固定schedule每题两次访问，跳过全对/全错组仍消耗一次，训练恢复须持久化游标。'
        '本步骤仅准备题池，尚需下一步将pytest奖励与曝光限制接入训练器，不能直接复用旧MBPP equality adapter。'
        '冻结461题评测协议及旧SFT基线未修改。\n',encoding='utf8',newline='\n')
    print(json.dumps(summary))


if __name__=='__main__': main()
