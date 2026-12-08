"""Finish the three-model diagnostic after the Base scoring job completes."""
import csv,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest

def main():
    out=ROOT/'reports/experiments/mbpp374-base-20261208';protocol=read_json(out/'protocol.json');source=ROOT/protocol['comparison_source']['path']
    while not (out/'summary.json').exists():time.sleep(30)
    base=read_json(out/'summary.json');wide=read_json(source/'summary.json')
    if not base['complete'] or not wide['complete']:raise ValueError('Incomplete scoring')
    for name,key in [('summary.json','summary_sha256'),('tasks.json','tasks_sha256')]:
        if digest(source/name)!=protocol['comparison_source'][key]:raise ValueError('Comparison source changed')
    old_protocol=read_json(source/'protocol.json')
    if any(protocol[k]!=old_protocol[k] for k in ('catalog_sha256','prompts_sha256','decoding','judge_identity','old_generations')):raise ValueError('Incompatible diagnostic protocols')
    metrics={'Base':base['metrics']['new'],'Old SFT':wide['metrics']['old'],'Wide SFT':wide['metrics']['new']}
    if base['metrics']['old']!=metrics['Old SFT']:raise ValueError('Inherited old SFT scoring differs')
    rows=read_json(out/'tasks.json');previous={r['task_id']:r for r in read_json(source/'tasks.json')}
    flagged={r['task_id'] for r in read_json(out/'sft-training-overlaps.json')['tasks']}
    cleaned=[r for r in rows if r['task_id'] not in flagged]
    clean_metrics={}
    for label,key in [('Base','new'),('Old SFT','old'),('Wide SFT',None)]:
        candidates=[r[key] if key else previous[r['task_id']]['new'] for r in cleaned]
        clean_metrics[label]={'tasks':len(candidates),'candidate_accuracy':sum(r['fully_passed'] for r in candidates)/(8*len(candidates)),'mean_dense_reward':sum(r['mean_dense_reward'] for r in candidates)/len(candidates)}
    summary={'complete':True,'scope':'All official MBPP train374; 8 candidates per task; training-pool diagnostic, not held-out generalization','metrics':metrics,'exclude_static_wide_sft_overlap_flags':clean_metrics,'notes':['Base evaluated without any SFT/GRPO adapter.','Same generation parameters and per-task seeds, same SandboxFusion runtime.','One sampling seed; prompt format fixed to the SFT-compatible interface prompt for all models.','SFT training hardware/precision differs; causal effects cannot be assigned solely to dataset breadth.','Unknown pretraining contamination is not ruled out.']}
    write_json(out/'three-model-summary.json',summary)
    with (out/'three-model-per-task.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['task_id','base_passed_of_8','old_sft_passed_of_8','wide_sft_passed_of_8','wide_sft_overlap_flag'])
        for r in rows:w.writerow([r['task_id'],r['new']['fully_passed'],r['old']['fully_passed'],previous[r['task_id']]['new']['fully_passed'],r['task_id'] in flagged])
    lines=['# Base、旧 SFT、宽版 SFT：MBPP 训练集对比','','374题，每题8候选。相同提示词、逐题种子、temperature=.8/top_p=.95/top_k=0/max_new_tokens=512，SandboxFusion Binary/Dense奖励。Base不加载适配器。','','| 模型 | 候选完全通过 | 平均 Dense | 0/8题 | 1–7/8题 | 8/8题 |','|---|---:|---:|---:|---:|---:|']
    for label,m in metrics.items():lines.append(f"|{label}|{m['fully_passed_candidates']}/2992 ({m['candidate_accuracy']:.2%})|{m['mean_dense_reward']:.4f}|{m['difficulty_counts'].get('Extreme Hard',0)}|{m['binary_mixed_tasks']}|{m['difficulty_counts'].get('Mastered',0)}|")
    lines+=['','详见 three-model-summary.json、three-model-per-task.csv；旧版配对字段中 new 代表此次 Base 模型。另提供排除11道宽版SFT静态重叠标记后的分数。这是训练池诊断，不是未见题泛化结果。单种子0/8不证明不会。训练精度和硬件不同，不能把差异只归因为数据。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write_json(ROOT/'outputs/corex-control/active-sft-evaluation.json',{'state':'finished','report':str(out),'scope':summary['scope']})
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
