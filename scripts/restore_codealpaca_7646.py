"""Restore the retained broad cohort with provenance; never overwrite SFT baselines."""
import ast,hashlib,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,digest,read_json,write_json

def record_hash(row):return hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def features(row):
    try:tree=ast.parse(row['output'])
    except SyntaxError:return {'ast_valid':False}
    nodes=list(ast.walk(tree))
    def qualified(n):
        if isinstance(n,ast.Name):return n.id
        if isinstance(n,ast.Attribute):return qualified(n.value)+'.'+n.attr
        return ''
    return {'ast_valid':True,'has_function':any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) for n in nodes),
      'has_class':any(isinstance(n,ast.ClassDef) for n in nodes),
      'reads_stdin':any(isinstance(n,ast.Call) and qualified(n.func) in ('input','sys.stdin.read','sys.stdin.readline','sys.stdin.readlines','sys.stdin.buffer.read','sys.stdin.buffer.readline','sys.stdin.buffer.readlines') for n in nodes),
      'prints':any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='print' for n in nodes)}

def main():
    source=ROOT/'data/processed/CodeAlpaca-20k/code_alpaca_20k_case5_logic.json';passed=ROOT/'outputs/llm_judge/case5_test_passed.jsonl';review=ROOT/'outputs/llm_judge/case5_review_queue.jsonl'
    source_manifest=read_json(ROOT/'data/manifests/code_alpaca_20k.cleaning.json')
    for path in (source,passed,review):
        entry=next(x for x in source_manifest['artifacts'] if x['path']==path.relative_to(ROOT).as_posix())
        if digest(path)!=entry['sha256']:raise ValueError('Historical source changed: '+str(path))
    rows=read_json(source);old=[json.loads(x) for x in passed.read_text(encoding='utf8').splitlines()];queue=[json.loads(x) for x in review.read_text(encoding='utf8').splitlines()]
    assert len(rows)==7646 and len(old)==3069 and len(queue)==4577
    labels={}
    for q in queue:
        i=q['current_number']-1
        if i in labels or record_hash(rows[i])!=q['record_sha256']:raise ValueError('Review index/source mismatch')
        labels[i]=q
    restored_pass=Counter(record_hash(r) for i,r in enumerate(rows) if i not in labels)
    if restored_pass!=Counter(record_hash(r) for r in old):raise ValueError('Passed cohort differs from original3069')
    out=ROOT/'data/processed/CodeAlpaca-7646-Recovered';out.mkdir(parents=True,exist_ok=True)
    report=ROOT/'reports/experiments/sft-data-recovery-20261208';report.mkdir(parents=True,exist_ok=True)
    outputs={'all.jsonl':rows,'added4577.jsonl':[r for i,r in enumerate(rows) if i in labels]}
    sidecars=[];stats={};groups={'original3069':[],'restored4577':[]}
    for i,r in enumerate(rows):
        q=labels.get(i);group='restored4577' if q else 'original3069';f=features(r);groups[group].append(f)
        sidecars.append({'source_row':i+1,'record_sha256':record_hash(r),'cohort':group,
          'verification_status':'needs_further_verification' if q else 'recorded_tests_passed',
          'review_category':q['category'] if q else None,'historical_execution_status':q['execution_status'] if q else 'PASS',
          'historical_reason':q.get('execution_reason','') if q else '', 'static_features':f})
    outputs['provenance.jsonl']=sidecars
    # These are candidate exports, deliberately not automatic train/validation splits.
    for name,records in outputs.items():
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8',newline='\n')
    for group,fs in groups.items():
        stats[group]={'rows':len(fs),**{k:sum(f.get(k,False) for f in fs) for k in ('ast_valid','has_function','has_class','reads_stdin','prints')}}
    manifest={'dataset':'CodeAlpaca-7646-Recovered','rows':7646,'original_test_passed':3069,'restored_needs_review':4577,
      'review_categories':dict(Counter(q['category'] for q in queue)),'historical_execution_statuses':dict(Counter(q['execution_status'] for q in queue)),
      'sources':{p.relative_to(ROOT).as_posix():digest(p) for p in (source,passed,review)},
      'artifacts':{name:{'rows':len(records),'sha256':digest(out/name)} for name,records in outputs.items()},
      'baseline_preserved':{'all_sha256':digest(ROOT/'data/processed/CodeAlpaca-3K/all.jsonl'),'train_sha256':digest(ROOT/'data/processed/CodeAlpaca-3K/train.jsonl'),'validation_sha256':digest(ROOT/'data/processed/CodeAlpaca-3K/test.jsonl')},
      'static_comparison':stats,'ready_for_training':False,'training_started':False,
      'notes':['Exact7646 historical retained cohort, not an invented7910 count. Raw answers and original ordering preserved.',
       'Unverifiable/interface failures are not treated as proven wrong. Historical FAIL records remain flagged as disputed, not upgraded to PASS.',
       'Known163 strict-review exclusions outside retained7646 are not restored by this choice.',
       'Before new SFT: decontaminate against heldout benchmarks, group duplicates, freeze a new split and training protocol. Current observed MBPP test scores cannot serve as unseen final tuning validation.']}
    write_json(out/'manifest.json',manifest);write_json(report/'analysis.json',manifest)
    lines=['# SFT宽版数据恢复：CodeAlpaca7646','','已恢复用户指定的Case5保留版完整7646条，不覆盖原3069条基线，不启动训练。7910仅见于文档描述，未找到对应可校验文件；本次明确恢复实际可验证的7646条版本。','','| 来源 | 数量 | 状态 |','|---|---:|---|','| 原测试通过样本 | 3069 | 保留原标记，不等于证明绝对正确 |','| 新恢复样本 | 4577 | 保留待审及争议标签 |','| 合计 | 7646 | 未划分新训练/验证集 |','','## 补回的样本原来为何未进入3K','','| 原复核类别 | 数量 |','|---|---:|']
    for k,n in manifest['review_categories'].items():lines.append(f'|{k}|{n}|')
    lines+=['','其中1079条历史执行标记为FAIL（有争议测试失败），3498条为REVIEW。不能把4577条统称为错误答案，也不能把它们全部升级成正确答案。此前163条明确剔除记录不属于本次7646条保留版，未恢复。','','## 内容结构对照','','静态标签允许重叠，仅用于检查筛选偏差；不是题型或质量的人工结论。','','| 静态特征 | 原3069 | 补回4577 |','|---|---:|---:|']
    for k in ('ast_valid','has_function','has_class','reads_stdin','prints'):lines.append(f"|{k}|{stats['original3069'][k]}|{stats['restored4577'][k]}|")
    lines+=['','恢复目录：data/processed/CodeAlpaca-7646-Recovered。all.jsonl是完整7646条，added4577.jsonl只含补回样本，provenance.jsonl逐条保存来源、质量状态和静态特征，manifest.json保存哈希和边界。全部原答案与原始顺序保持不变。','','目前只恢复候选数据，不修改现有SFT/GRPO权重。训练数据变宽是否改善效果，需要后续固定Base、训练预算与评估协议做独立对照。新增SFT前还需重新去重、隔离测试集重叠并冻结数据划分；不能直接把7646条全部当作训练集，也不能把已观测的MBPP测试分数继续当未见数据用于调参。']
    (report/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({k:manifest[k] for k in ('rows','original_test_passed','restored_needs_review','review_categories','static_comparison','ready_for_training')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
