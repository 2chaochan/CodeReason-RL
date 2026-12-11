"""Run at most50 GRPO batches, evaluate25/50 and write the predeclared decision.

Negative development point estimate at25 pauses before consuming more tasks.
Diagnostics use cached answers only. No test split or extra SFT generation.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def rows(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf8').splitlines()]
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n');temp.replace(path)


def training_summary(fit):
    steps=rows(fit/'steps.jsonl');k=min(5,len(steps));zero=Counter();statuses=Counter()
    for path in sorted((fit/'batches').glob('*/rewards.json')):
        rr=read(path)['results'];statuses.update(r['status'] for r in rr)
        for start in range(0,len(rr),8):
            n=sum(r['reward'] for r in rr[start:start+8]);zero['all_wrong' if n==0 else 'all_right' if n==8 else 'effective']+=1
    return {'batches':len(steps),'optimizer_updates':steps[-1]['optimizer_steps'],
            'first5_reward':sum(r['train_reward'] for r in steps[:k])/k,
            'last5_reward':sum(r['train_reward'] for r in steps[-k:])/k,
            'mean_effective_groups':sum(r['effective_groups'] for r in steps)/len(steps),
            'unique_training_tasks':steps[-1]['unique_training_tasks'],'max_exposures':steps[-1]['max_exposures'],
            'groups':dict(zero),'candidate_statuses':dict(statuses)}


def diagnose_public(repo,fit,step,baseline_path,url,out):
    from grpo.backend import LocalJudge
    from codereason.rewards.execution import rewards
    from grpo.common import fingerprint
    tasks={r['task_id']:r for r in rows(repo/'reports/experiments/public-example-protocol-v1/hidden-tasks.jsonl')}
    samples=fit/'evaluation'/f'checkpoint-{step:06d}'
    hidden=read(samples/'per-task.json');old=read(baseline_path);old_by={r['task_id']:r for r in old['per_task']}
    backend=LocalJudge(execution_backend='sandboxfusion',url=url);points=[]
    for record in hidden:
        tid=record['task_id'];task=tasks[tid];g=read(samples/'samples'/(tid+'.json'))
        public_task={**task,'tests':[task['public_example']]}
        target=out/'public-diagnostic'/f'step-{step}'/(tid+'.json')
        binding=fingerprint({'generation':g,'public_task':public_task,'judge':backend.identity})
        if target.exists():
            j=read(target)
            if j['binding']!=binding:raise ValueError('Public diagnostic cache differs')
        else:
            rr=backend.batch([(c['completion'],public_task) for c in g['candidates']])
            j={'binding':binding,'results':rr};write(target,j)
        passed=[bool(rewards(r)['binary']) for r in j['results']]
        if len(passed)!=8:raise ValueError('Incomplete public diagnostic')
        old_row=old_by[tid]
        points.append({'task_id':tid,'rl_public_pass8':sum(passed),
             'rl_public_only8':sum(p and not h for p,h in zip(passed,record['hidden_pass'])),
             'sft_public_pass32':old_row['public_pass32'],'sft_public_only32':old_row['public_only32']})
    n=len(points)
    result={'scope':'CPU diagnostic only; public tests never used in training reward',
            'tasks':n,'rl_public_pass_rate':sum(r['rl_public_pass8'] for r in points)/(8*n),
            'rl_public_pass_hidden_fail_rate':sum(r['rl_public_only8'] for r in points)/(8*n),
            'sft_public_pass_rate32':sum(r['sft_public_pass32'] for r in points)/(32*n),
            'sft_public_pass_hidden_fail_rate32':sum(r['sft_public_only32'] for r in points)/(32*n),
            'per_task':points}
    result['public_only_rate_increased']=result['rl_public_pass_hidden_fail_rate']>result['sft_public_pass_hidden_fail_rate32']
    write(out/f'public-diagnostic-step-{step}.json',result)
    return {k:v for k,v in result.items() if k!='per_task'}


def assess(repo,fit,step,baseline,url,out):
    evaluation=read(fit/'evaluation'/f'checkpoint-{step:06d}'/'metrics.json')
    metric=evaluation['metrics']['combined'];train=training_summary(fit)
    delta=metric['rl_minus_sft_pp'];ci=metric['paired_bootstrap95_pp']
    if delta>0:
        branch='development_point_estimate_up';next_step='Proceed to the user-defined step5; no additional training auto-started.'
    elif delta<0:
        branch='development_down_pause';next_step='Stop and inspect hidden-only reward and public-pass/hidden-fail diagnostic.'
    elif train['last5_reward']>train['first5_reward']:
        branch='reward_up_development_flat';next_step='Recommend a separate50-batch trial at LoRA LR5e-6.'
    else:
        groups=train['groups'];total=sum(groups.values())
        branch='reward_and_development_flat'
        next_step=('Harder tasks recommended.' if groups.get('all_right',0)>total/2 else
                   'Easier tasks recommended.' if groups.get('all_wrong',0)>total/2 else
                   'Mixed effective groups exist; inspect gradient/reward trajectory before changing the pool.')
    result={'step':step,'branch':branch,'development':evaluation['metrics'],'training':train,
            'positive_ci':ci[0]>0,'negative_ci':ci[1]<0,'uncertain_ci':ci[0]<=0<=ci[1],
            'scope':'fixed pilot237 development subset; not full461 confirmatory score',
            'next_step':next_step,'budget_note':'First50 batches visit800 distinct tasks once. Lowering the epoch cap from2to1 would not change these first50 batches.'}
    write(out/f'step-{step}-assessment.json',result)
    if delta<0:
        write(out/'job.json',{'state':'diagnosing_decline','step':step,'time':time.time()})
        result['public_diagnostic']=diagnose_public(repo,fit,step,baseline,url,out)
        write(out/f'step-{step}-assessment.json',result)
    return result


def archive(out,fit):
    with tarfile.open(out/'logs-and-predictions.tar.gz','w:gz') as tar:
        for p in fit.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.log') and 'recovery' not in p.parts:
                tar.add(p,arcname=str(p.relative_to(out)),recursive=False)
        for p in out.glob('*.log'):tar.add(p,arcname=p.name,recursive=False)


def report(out,assessments,state):
    text=['# KodCode50批试跑','','固定旧SFT起点；16题×8候选，LR1e-5、KL0，仅隐藏测试Binary。',
          '开发集为固定validation87+MBPP train150，每题8次；SFT基线复用已有32次结果。',
          '下面是开发子集的探索性对照，不替代冻结full461主指标。','',
          '| 批次 | 隐藏Pass@1 | 旧SFT | 差值(pp) | 配对95%CI(pp) | Pass@8 | 0/8题数 |',
          '|---|---:|---:|---:|---|---:|---:|']
    for a in assessments:
        m=a['development']['combined'];ci=m['paired_bootstrap95_pp']
        text.append(f"|{a['step']}|{m['hidden_sampled_pass_at_1']:.4%}|{m['sft_hidden_pass_at_1_32']:.4%}|{m['rl_minus_sft_pp']:+.3f}|[{ci[0]:+.3f},{ci[1]:+.3f}]|{m['pass_at_8']:.4%}|{m['zero_of_eight']}|")
    a=assessments[-1];t=a['training']
    text+=['',f"状态：{state}；分支：{a['branch']}。",f"下一步：{a['next_step']}",
       f"训练奖励前5批均值{t['first5_reward']:.4f}，末5批{t['last5_reward']:.4f}；平均有效组{t['mean_effective_groups']:.2f}/16；实际更新{t['optimizer_updates']}次。",
       f"全错/全对/有效组：{t['groups']}。独立训练题{t['unique_training_tasks']}道，最多访问{t['max_exposures']}次。",
       '若区间覆盖0，不能把点估计涨跌称作可信提升或退化。',a['budget_note']]
    if 'public_diagnostic' in a:
        d=a['public_diagnostic'];text+=[f"公开示例过而隐藏不过：RL {d['rl_public_pass_hidden_fail_rate']:.4%}，既有SFT {d['sft_public_pass_hidden_fail_rate32']:.4%}。此诊断没有进入奖励。"]
    (out/'README.md').write_text('\n'.join(text)+'\n',encoding='utf8',newline='\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','python','model','output','baseline-public'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sandboxfusion-url',default='http://127.0.0.1:18081')
    p.add_argument('--continue-after25',action='store_true',help='Explicit user instruction to continue the paused25-batch trial to50')
    a=p.parse_args()
    repo=a.repo.resolve();out=a.output.resolve();fit=out/'fit';sys.path.insert(0,str(repo));out.mkdir(parents=True,exist_ok=True)
    policy={'max_batches':50,'evaluate_at':[25,50],'eval_mode':'pilot237','lr':1e-5,'beta':0,'prompts':16,'candidates':8,
            'pause_at25_if_point_estimate_negative':True,'no_auto_full_training':True}
    if (out/'pilot-policy.json').exists() and read(out/'pilot-policy.json')!=policy:raise ValueError('Pilot decision rules changed')
    write(out/'pilot-policy.json',policy)
    base=[str(a.python),'-u','-m','grpo.kodcode_train','--model',str(a.model),'--config','grpo/configs/kodcode16.json',
          '--eval-mode','pilot237','--output',str(fit),'--sandboxfusion-url',a.sandboxfusion_url]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        SANDBOXFUSION_URL=a.sandboxfusion_url,CODEREASON_SANDBOX_BACKEND='sandboxfusion',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    points=[];state='running';targets=(25,50)
    if a.continue_after25:
        previous=read(out/'step-25-assessment.json')
        if previous['step']!=25 or not (fit/'recovery/latest.json').exists():raise ValueError('Missing25-batch recovery/assessment')
        points=[previous];targets=(50,)
        write(out/'continue-after25.json',{'authorized':True,'instruction':'Continue same trial from25 to50; no configuration or evaluation changes','time':time.time()})
    try:
        for step in targets:
            for attempt in range(3):
                command=base+['--stop-after-batch',str(step)]
                if (fit/'run.json').exists():command+=['--resume']
                write(out/'job.json',{'state':'training','target_batch':step,'attempt':attempt,'command':command,'time':time.time()})
                log=out/f'training-to-{step}-attempt-{attempt}.log'
                with log.open('ab') as f:r=subprocess.run(command,cwd=repo,env=env,stdout=f,stderr=f)
                if r.returncode==0:break
                if 'InfrastructureError' not in log.read_text(errors='replace')[-20000:] or attempt==2:
                    raise RuntimeError(f'Training failed: {log.name}, returncode={r.returncode}')
                time.sleep(10)
            point=assess(repo,fit,step,a.baseline_public,a.sandboxfusion_url,out);points.append(point)
            if point['branch']=='development_down_pause':state='paused_for_development_decline';break
        else:state='finished_50'
        report(out,points,state);archive(out,fit)
        write(out/'decision.json',{'state':state,'assessments':points,'policy':policy,'finished_at':time.time()})
        write(out/'job.json',{'state':state,'last_step':points[-1]['step'],'finished_at':time.time()})
    except BaseException as error:
        write(out/'job.json',{'state':'failed','error':str(error),'time':time.time()});raise


if __name__=='__main__':main()
