"""CPU-only paired task bootstrap for frozen archived model comparisons."""
import argparse,csv,hashlib,itertools,json,math,platform
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LABELS={'base':'Base','old_sft':'旧SFT','wide_sft':'宽版SFT','old_sft_grpo':'旧SFT+GRPO'}
PAIRS=[('old_sft','base'),('wide_sft','base'),('old_sft_grpo','base'),('wide_sft','old_sft'),('old_sft_grpo','old_sft'),('old_sft_grpo','wide_sft')]
METRICS=['Greedy Accuracy','采样Pass@1','Pass@8','Pass@32']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def bootstrap(x,pairs,repeats,seed):
    # One common task-index sample for every model and metric: preserve pairing.
    rng=np.random.default_rng(seed);n=len(x);b=np.empty((repeats,len(pairs),x.shape[2]))
    for start in range(0,repeats,1000):
        size=min(1000,repeats-start);idx=rng.integers(0,n,size=(size,n))
        means=x[idx].mean(axis=1)
        for j,(a,c) in enumerate(pairs):b[start:start+size,j,:]=means[:,a,:]-means[:,c,:]
    return b
def intervals(x,models,pairs,metrics,repeats,seed,scope):
    pos={k:i for i,k in enumerate(models)};pp=[(pos[a],pos[b]) for a,b in pairs]
    draws=bootstrap(x,pp,repeats,seed);m=len(pairs)*len(metrics)
    result=[]
    for j,(a,b) in enumerate(pairs):
        for k,metric in enumerate(metrics):
            d=x[:,pos[a],k]-x[:,pos[b],k];v=draws[:,j,k]
            lo,hi=np.quantile(v,[.025,.975],method='linear')
            flo,fhi=np.quantile(v,[.05/(2*m),1-.05/(2*m)],method='linear')
            result.append({'scope':scope,'comparison':LABELS[a]+' − '+LABELS[b],'metric':metric,'tasks':len(x),
              'model':a,'reference':b,'model_score':float(x[:,pos[a],k].mean()),'reference_score':float(x[:,pos[b],k].mean()),
              'delta_pp':float(d.mean()*100),'ci95_low_pp':float(lo*100),'ci95_high_pp':float(hi*100),
              'family95_low_pp':float(flo*100),'family95_high_pp':float(fhi*100),'family_size':m,
              'pointwise_excludes_zero':bool(lo>0 or hi<0),'family_excludes_zero':bool(flo>0 or fhi<0),
              'improved_tasks':int((d>1e-12).sum()),'regressed_tasks':int((d< -1e-12).sum())})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--replicates',type=int,default=200000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=ROOT/'reports/experiments/paired-bootstrap-20261210');a=p.parse_args()
    if a.replicates<10000:raise ValueError('Insufficient draws for multiplicity-adjusted tail quantiles')
    vp=ROOT/'reports/experiments/validation87-four-model-20261209/per-task.csv'
    tp=ROOT/'reports/experiments/mbpp374-base-20261208/three-model-per-task.csv'
    raw=read_csv(vp);models=list(LABELS);lookup={m:{} for m in models}
    for r in raw:
        m=r['model'];tid=r['task_id']
        if tid in lookup[m]:raise ValueError('Duplicate model/task')
        c=int(r['sampled_correct_of_32']);assert 0<=c<=32
        values=[float(r['greedy_pass']=='True'),c/32,1. if 32-c<8 else 1-math.comb(32-c,8)/math.comb(32,8),float(c>0)]
        assert all(abs(v-float(r[key]))<1e-12 for v,key in zip(values[1:],['pass_at_1','pass_at_8','pass_at_32']))
        lookup[m][tid]=values
    ids=sorted(lookup['base']);assert len(ids)==87 and all(set(v)==set(ids) for v in lookup.values())
    x=np.array([[lookup[m][tid] for m in models] for tid in ids]);assert np.isfinite(x).all()
    validation=intervals(x,models,PAIRS,METRICS,a.replicates,a.seed,'validation87')
    raw_train=read_csv(tp);assert len(raw_train)==374 and len({r['task_id'] for r in raw_train})==374
    train=[]
    for scope,rr in [('train374',raw_train),('train363_excluding_wide_sft_overlap',[r for r in raw_train if r['wide_sft_overlap_flag']=='False'])]:
        assert len(rr)==(374 if scope=='train374' else 363)
        xx=[]
        for r in sorted(rr,key=lambda r:r['task_id']):
            values=[]
            for key in ('base_passed_of_8','old_sft_passed_of_8','wide_sft_passed_of_8'):
                c=int(r[key]);assert 0<=c<=8;values.append([c/8,float(c>0)])
            xx.append(values)
        train+=intervals(np.array(xx),models[:3],PAIRS[:2]+[PAIRS[3]],['采样Pass@1','8次经验覆盖率'],a.replicates,a.seed,scope)
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    run={'method':'paired task-level nonparametric percentile bootstrap','replicates':a.replicates,'seed':a.seed,'rng':'numpy default_rng PCG64','numpy':np.__version__,'python':platform.python_version(),
      'confidence':.95,'multiple_comparisons':'Bonferroni: validation family24; each training scope separate family6. Quantile intervals remain bootstrap approximations.',
      'sources':{str(vp.relative_to(ROOT)):sha(vp),str(tp.relative_to(ROOT)):sha(tp)},'script_sha256':sha(Path(__file__)),'validation_task_ids':ids,
      'limits':['Task bootstrap conditional on these frozen model weights and already-generated candidates; not training-seed or generation-seed uncertainty.',
      '32 candidates per task stay together. Candidates are not treated as independent sample units.',
      'Repeatedly used validation87 and selected historical models limit confirmatory interpretation; intervals do not remove selection bias.',
      'Zero-containing interval means insufficient directional evidence, not equivalence or proof of noise.',
      'Training374/363 are diagnostic only, not unseen generalization. No GPU, generation, judging or training was used.']}
    (out/'run.json').write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'results.json').write_text(json.dumps({'validation87':validation,'training_diagnostics':train},ensure_ascii=False,indent=2),encoding='utf8')
    for name,rows in [('validation87.csv',validation),('training-diagnostics.csv',train)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def table(rows):
        lines=['| 模型差值（前者−后者） | 指标 | 差值 pp | 95%配对CI pp | 多重比较校正CI pp | 判读 |','|---|---|---:|---:|---:|---|']
        for r in rows:
            verdict='校正后仍排除0' if r['family_excludes_zero'] else '仅逐项区间排除0' if r['pointwise_excludes_zero'] else '区间跨0，证据不足'
            lines.append(f"|{r['comparison']}|{r['metric']}|{r['delta_pp']:+.2f}|[{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]|[{r['family95_low_pp']:+.2f}, {r['family95_high_pp']:+.2f}]|{verdict}|")
        return lines
    lines=['# 旧结果的配对bootstrap误差范围','','按题目成对有放回抽样20万次，seed42，百分位区间；每题所有模型与所有候选一起保留。pp=百分点，负值表示前者较差。未使用GPU、未生成/判题/训练。','','## 固定87道验证题（24项比较为一个校正族）','']+table(validation)
    for scope in ('train374','train363_excluding_wide_sft_overlap'):lines+=['','## '+scope+'（题池诊断，不是泛化成绩）','']+table([r for r in train if r['scope']==scope])
    lines+=['','## 解释边界','']+['- '+s for s in run['limits']]
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(validation,ensure_ascii=True))

if __name__=='__main__':main()
