"""Collect the inference-only expansion and publish only authorized experiment files."""
import argparse,base64,json,sys,time,subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote


def main():
    p=argparse.ArgumentParser();p.add_argument('--session',required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
    from grpo.jupyter_transport import ContentsTransport
    api=ContentsTransport(json.loads(Path(a.session).read_text()));remote='outputs/grpo-kodcode-pilot50-20261211/'
    out=root/'reports/experiments/kodcode-full461-step50';out.mkdir(parents=True,exist_ok=True)
    def sync(name,dest):
        try:value=api.get(remote+name)
        except HTTPError as e:
            if e.code==404:return False
            raise
        (out/dest).write_text(value,encoding='utf8',newline='\n');return True
    while True:
        try:
            sync('full461-job.json','job.json');state=json.loads((out/'job.json').read_text())
            sync('full461-step50/reuse-audit.json','reuse-audit.json')
            if state['state']=='failed':
                sync('full461.log','evaluation.log');break
            if state['state']=='finished':
                for name in ('metrics.json','per-task.json','identity.json'):sync('full461-step50/'+name,name)
                sync('full461.log','evaluation.log')
                archive=api.request('/api/contents/'+quote(remote+'full461-evidence.tar.gz',safe='/')+'?content=1&format=base64')
                (out/'full461-evidence.tar.gz').write_bytes(base64.b64decode(archive['content']))
                result=json.loads((out/'metrics.json').read_text());m=result['metrics']['combined'];ci=m['paired_bootstrap95_pp']
                lines=['# 第50批模型：冻结461题开发评测','','只评现有模型，无参数更新。核验继承237题8候选，仅补224题1792候选；原237题答案和判题结果未改。','',
                       '|范围|旧SFT隐藏Pass@1|GRPO隐藏Pass@1|差值(pp)|配对95%CI(pp)|','|---|---:|---:|---:|---|']
                for label in ('combined','validation','train'):
                    r=result['metrics'][label];c=r['paired_bootstrap95_pp']
                    lines.append(f"|{label}|{r['sft_hidden_pass_at_1_32']:.4%}|{r['hidden_sampled_pass_at_1']:.4%}|{r['rl_minus_sft_pp']:+.3f}|[{c[0]:+.3f},{c[1]:+.3f}]|")
                lines+=['',f"完整主指标见metrics.json的frozen_primary.development461。Pass@8={m['pass_at_8']:.4%}，0/8题数={m['zero_of_eight']}。",
                        '判定：'+('区间下限大于0，支持本开发集上的正差异。' if ci[0]>0 else '区间上限小于0，支持本开发集上的负差异。' if ci[1]<0 else '区间包含0，未能确认提升或退化。'),
                        '这是预先冻结的开发集评测，不是最终未见测试集成绩。没有修改学习率或新增训练。']
                (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
                paths=['reports/experiments/kodcode-pilot50-20261211','reports/experiments/kodcode-full461-step50']
                subprocess.run(['git','add','--',*paths],cwd=root,check=True)
                subprocess.run(['git','commit','--only','-m','Archive full461 frozen evaluation and recent KodCode pilot results','--',*paths],cwd=root,check=True)
                r=subprocess.run(['git','-c','http.proxy=http://127.0.0.1:12002','-c','http.sslBackend=schannel','-c','http.version=HTTP/1.1','push','origin','main'],cwd=root,capture_output=True,text=True)
                (root/'outputs/corex-control/full461-git-sync.json').write_text(json.dumps({'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}),encoding='utf8')
                (root/'outputs/corex-control/kodcode50-fusion.stop').write_text('full461 finished\n')
                print('FULL461_FINISHED_GIT_PUSH',r.returncode,flush=True);break
        except Exception as e:print('FULL461_WATCH_RETRY',type(e).__name__,flush=True)
        time.sleep(20)


if __name__=='__main__':main()
