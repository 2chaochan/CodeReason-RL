"""Mirror background pilot results to this workspace; no extra GPU work/jobs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n');temp.replace(path)


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps=[json.loads(x) for x in (out/'steps.jsonl').read_text(encoding='utf8').splitlines()]
    if not steps:return
    points=[]
    for n in (25,50):
        path=out/f'step-{n}-assessment.json'
        if path.exists():points.append(json.loads(path.read_text(encoding='utf8')))
    fig,axes=plt.subplots(2,2,figsize=(12,8));xs=[r['batch_step'] for r in steps]
    reward=[r['train_reward'] for r in steps];smooth=[sum(reward[max(0,i-4):i+1])/len(reward[max(0,i-4):i+1]) for i in range(len(reward))]
    axes[0,0].plot(xs,reward,alpha=.35,label='Batch binary reward');axes[0,0].plot(xs,smooth,label='5-batch mean')
    axes[0,0].set(title='Training: hidden-test reward',ylim=(0,1));axes[0,0].legend()
    axes[0,1].plot(xs,[r['effective_groups'] for r in steps],label='Effective groups')
    axes[0,1].set(title='Training: effective groups /16',ylim=(0,16));axes[0,1].legend()
    if points:
        for scope,label,color in [('combined','Development237','C0'),('validation','Validation87','C1')]:
            baseline=points[0]['development'][scope]['sft_hidden_pass_at_1_32']*100
            axes[1,0].plot([0]+[p['step'] for p in points],[baseline]+[p['development'][scope]['hidden_sampled_pass_at_1']*100 for p in points],'o-',color=color,label=label)
            axes[1,0].axhline(baseline,color=color,linestyle='--',alpha=.5)
        m=[p['development']['combined'] for p in points]
        axes[1,1].errorbar([p['step'] for p in points],[p['rl_minus_sft_pp'] for p in m],
            yerr=[[max(0,p['rl_minus_sft_pp']-p['paired_bootstrap95_pp'][0]) for p in m],
                  [max(0,p['paired_bootstrap95_pp'][1]-p['rl_minus_sft_pp']) for p in m]],fmt='o-',capsize=5)
    axes[1,0].set(title='Generalization: sampled hidden Pass@1',ylabel='Percent',ylim=(0,100));axes[1,0].legend()
    axes[1,1].axhline(0,color='gray',linestyle='--');axes[1,1].set(title='Development237 delta vs SFT: paired95%CI',ylabel='Percentage points')
    for ax in axes.flat:ax.set_xlabel('Batch step');ax.grid(alpha=.2)
    fig.suptitle('KodCode pilot: development subset, not final test');fig.tight_layout()
    temp=out/'training-development-curves.partial.png';fig.savefig(temp,dpi=160);temp.replace(out/'training-development-curves.png');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',required=True,type=Path)
    p.add_argument('--remote-directory',required=True);p.add_argument('--report',required=True,type=Path)
    p.add_argument('--bridge-stop',required=True,type=Path);a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from grpo.jupyter_transport import ContentsTransport
    api=ContentsTransport(json.loads(a.session.read_text()));root=a.remote_directory.strip('/');out=a.report;out.mkdir(parents=True,exist_ok=True)
    last_plot=None
    def sync(remote,local):
        try:text=api.get(root+'/'+remote)
        except HTTPError as e:
            if e.code==404:return False
            raise
        path=out/local;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf8',newline='\n');return True
    while True:
        try:
            sync('job.json','job.json');sync('fit/steps.jsonl','steps.jsonl')
            for step in (25,50):sync(f'step-{step}-assessment.json',f'step-{step}-assessment.json')
            job=json.loads((out/'job.json').read_text()) if (out/'job.json').exists() else {'state':'preparing'}
            steps=(out/'steps.jsonl').read_text().splitlines() if (out/'steps.jsonl').exists() else []
            key=(len(steps),*(p.exists() for p in [out/'step-25-assessment.json',out/'step-50-assessment.json']))
            if steps and key!=last_plot:
                try:plot(out);last_plot=key
                except Exception as e:print('PLOT_FAILED',type(e).__name__,flush=True)
            write(out/'progress.json',{'job':job,'completed_batches':len(steps),'last_batch':json.loads(steps[-1]) if steps else None,'synced_at':time.time()})
            if job['state'] in ('finished_50','paused_for_development_decline','failed'):
                for name in ('README.md','decision.json','pilot-policy.json','preflight.log','preflight.json','judge-acceptance.json','model-ready.json','deployment.json'):
                    sync(name,name)
                sync('fit/run.json','run.json')
                for n in (25,50):
                    sync(f'fit/evaluation/checkpoint-{n:06d}/metrics.json',f'evaluation/step-{n}/metrics.json')
                    sync(f'fit/evaluation/checkpoint-{n:06d}/per-task.json',f'evaluation/step-{n}/per-task.json')
                    sync(f'public-diagnostic-step-{n}.json',f'public-diagnostic-step-{n}.json')
                    for attempt in range(3):sync(f'training-to-{n}-attempt-{attempt}.log',f'training-to-{n}-attempt-{attempt}.log')
                try:
                    from urllib.parse import quote
                    raw=api.request('/api/contents/'+quote(root+'/logs-and-predictions.tar.gz',safe='/')+'?content=1&format=base64')
                    blob=base64.b64decode(raw['content']);(out/'logs-and-predictions.tar.gz').write_bytes(blob)
                    write(out/'archive-receipt.json',{'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()})
                except HTTPError as e:
                    if e.code!=404:raise
                if (out/'README.md').exists() and (out/'training-development-curves.png').exists():
                    with (out/'README.md').open('a',encoding='utf8',newline='\n') as f:f.write('\n![训练与开发曲线](training-development-curves.png)\n')
                a.bridge_stop.write_text('pilot finished; relay may stop\n',encoding='utf8')
                print('PILOT_TERMINAL_STATE',job['state'],flush=True);break
        except Exception as e:print('WATCH_RETRY',type(e).__name__,flush=True)
        time.sleep(20)


if __name__=='__main__':main()
