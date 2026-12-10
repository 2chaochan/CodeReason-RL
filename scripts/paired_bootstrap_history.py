import sys,json,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path('scripts').resolve()))
import paired_bootstrap_results as b
R=Path.cwd();H=R/'reports/experiments';out=H/'paired-bootstrap-20261210'
def val(root,step):
 ps=list((H/root/'validation'/f'step-{step:06d}').rglob('predictions.jsonl'))
 assert len(ps)==1,(root,step,len(ps));return ps[0]
v1='grpo4090-20261202';v2='grpo4090-v2-20261203';v3='grpo-v3-middle128-20261204';v4='grpo-v4-full341-recovery-20261207';high='grpo4090-v2-lr2e5-20261203'
paths={'v1_base':H/v1/'sft-baseline/predictions.jsonl','v1_final':val(v1+'/dense',300),'v1_best':val(v1+'/dense',50),'v2_base':H/v2/'sft-baseline/predictions.jsonl','v2_final':val(v2+'/dense',300),'v2_step100':val(v2+'/dense',100),'high_final':val(high,100),'v3_base':H/v3/'baseline/predictions.jsonl','v3_final':val(v3+'/train',128),'v3_best':val(v3+'/train',64),'v4_base':H/v4/'baseline/predictions.jsonl','v4_final':val(v4+'/train',341),'v4_best':val(v4+'/train',170)}
names={'v1_base':'v1 SFT','v1_final':'v1最终300','v1_best':'v1选优50','v2_base':'v2 SFT','v2_final':'v2最终300','v2_step100':'v2正常LR100','high_final':'v2高LR100','v3_base':'v3 SFT','v3_final':'v3最终128','v3_best':'v3选优64','v4_base':'v4 SFT','v4_final':'v4最终341','v4_best':'v4选优170'}
b.LABELS.update(names);lookup={};signatures={}
for model,p in paths.items():
 rows=[json.loads(x) for x in p.read_text(encoding='utf8').splitlines()];assert len(rows)==87
 lookup[model]={r['task_id']:float(r['judgement']['status']=='pass') for r in rows};signatures[model]={r['task_id']:r['judgement']['tests_sha256'] for r in rows}
ids=sorted(lookup['v1_base']);assert all(set(v)==set(ids) for v in lookup.values());assert all(v==signatures['v1_base'] for v in signatures.values())
models=list(paths);x=np.array([[[lookup[m][tid]] for m in models] for tid in ids])
pairs=[('v1_final','v1_base'),('v1_best','v1_base'),('v2_final','v2_base'),('high_final','v2_base'),('high_final','v2_step100'),('v3_final','v3_base'),('v3_best','v3_base'),('v4_final','v4_base'),('v4_best','v4_base')]
rs=b.intervals(x,models,pairs,['Greedy Accuracy'],200000,42,'historical87_exploratory')
with (out/'historical-paired-per-task.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['task_id']+models)
 for tid in ids:w.writerow([tid]+[int(lookup[m][tid]) for m in models])
with (out/'historical-bootstrap.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
(out/'historical-results.json').write_text(json.dumps({'results':rs,'sources':{str(p.relative_to(R)):b.sha(p) for p in paths.values()},'note':'Historical predictions exported to paired CSV before bootstrap. Same87 task/test hashes checked; scoring environments differ. Selected checkpoints and repeated validation introduce selection bias not repaired by bootstrap.'},ensure_ascii=False,indent=2),encoding='utf8')
lines=['','## 历史GRPO各轮（探索性，9项单独校正）','','历史逐题预测先导出historical-paired-per-task.csv，核对87个task_id及测试哈希一致。选优checkpoint属于事后选择，CI不能修复其选择偏差；不同历史环境不能混作同一模型。','','| 比较 | 差值pp | 95% CI pp | 校正CI pp |','|---|---:|---:|---:|']
for r in rs:lines.append(f"|{r['comparison']}|{r['delta_pp']:+.2f}|[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]|[{r['family95_low_pp']:+.2f}, {r['family95_high_pp']:+.2f}]|")
prior=(out/'README.md').read_text(encoding='utf8').split('\n## 历史GRPO各轮')[0]
(out/'README.md').write_text(prior+'\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps(rs,ensure_ascii=True))
