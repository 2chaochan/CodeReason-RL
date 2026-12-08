"""Uniform SandboxFusion scoring and pass@k estimates for four frozen models."""
import argparse,csv,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from grpo.backend import LocalJudge
from codereason.rewards.execution import rewards

def estimate_pass_k(n,c,k):
    if n<k or not 0<=c<=n:raise ValueError('Invalid pass@k counts')
    return 1. if n-c<k else 1-math.comb(n-c,k)/math.comb(n,k)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);p.add_argument('--remote-root',required=True);a=p.parse_args();out=a.output
    protocol=read_json(out/'protocol.json');tasks=[json.loads(x) for x in (out/'private-tasks.jsonl').read_text(encoding='utf8').splitlines()]
    if fingerprint(tasks)!=protocol['tasks_sha256']:raise ValueError('Validation tasks changed')
    backend=LocalJudge(execution_backend='sandboxfusion')
    if backend.identity!=protocol['judge_identity']:raise ValueError('Judge changed')
    identity={'protocol_sha256':digest(out/'protocol.json'),'scorer':digest(__file__),'runtime':backend.identity}
    if (out/'run.json').exists() and read_json(out/'run.json')!=identity:raise ValueError('Scoring run changed')
    write_json(out/'run.json',identity)
    for row in tasks:
        path=out/'references'/(row['task_id']+'.json')
        if path.exists():r=read_json(path)
        else:r=backend.batch([(row['reference_code'],row)])[0];write_json(path,r)
        if r['status']!='pass':raise RuntimeError('Reference gate failed: '+row['task_id'])
    write_json(out/'reference-gate.json',{'passed':True,'tasks':87})
    sys.path.insert(0,str(ROOT/'outputs/corex-control'))
    from jupyter_files import get_json
    from urllib.error import HTTPError
    def wait(path):
        deadline=time.monotonic()+48*3600
        while time.monotonic()<deadline:
            try:return get_json(a.remote_root+'/'+path)
            except HTTPError as e:
                if e.code!=404:raise
                if get_json(a.remote_root+'/job.json')['state']=='failed':raise RuntimeError('GPU job failed')
                time.sleep(5)
        raise TimeoutError('GPU generation timed out')
    allmetrics={};allrows=[]
    for label,model in protocol['models'].items():
        run=wait(label+'/run.json')
        if run['model']!=model or run['protocol_sha256']!=identity['protocol_sha256'] or run['generator_sha256']!=protocol['generator_sha256']:raise ValueError('Wrong generation model/protocol')
        write_json(out/label/'generation-run.json',run);results=[]
        for row in tasks:
            tid=row['task_id'];gp=out/label/'generations'/(tid+'.json')
            if gp.exists():g=read_json(gp)
            else:g=wait(label+'/'+tid+'.json');write_json(gp,g)
            cs=g['candidates']
            if g['prompt_sha256']!=fingerprint(row['prompt']) or g['candidates_sha256']!=fingerprint(cs) or len(cs)!=33 or cs[0]['kind']!='greedy' or [c['sample_index'] for c in cs[1:]]!=list(range(32)):raise ValueError('Bad generated task')
            binding={'protocol':identity['protocol_sha256'],'record':fingerprint(row),'candidates':g['candidates_sha256']};jp=out/label/'judgements'/(tid+'.json')
            if jp.exists():
                j=read_json(jp)
                if j['binding']!=binding:raise ValueError('Stale score')
                rs=j['results']
            else:rs=backend.batch([(c['completion'],row) for c in cs]);write_json(jp,{'binding':binding,'results':rs})
            if len(rs)!=33 or any(r['task_id']!=tid or r['tests_sha256']!=fingerprint(row['tests']) for r in rs):raise ValueError('Judgement alignment mismatch')
            rr=[rewards(r) for r in rs];c=sum(r['all_pass'] for r in rr[1:])
            result={'model':label,'task_id':tid,'greedy_pass':rr[0]['all_pass'],'sampled_correct_of_32':c,'pass_at_1':c/32,'pass_at_8':estimate_pass_k(32,c,8),'pass_at_32':int(c>0),'first8_any':any(r['all_pass'] for r in rr[1:9]),'truncated_candidates':sum(x['truncated'] for x in cs)}
            results.append(result);allrows.append(result)
            write_json(out/'progress.json',{'stage':'scoring','model':label,'judged_tasks':len(results),'tasks_per_model':87,'models_completed':list(allmetrics)})
            if len(results)%10==0:print(label,len(results),flush=True)
        metrics={'tasks':87,'greedy_passed':sum(r['greedy_pass'] for r in results),'greedy_accuracy':sum(r['greedy_pass'] for r in results)/87,
          'sampled_pass_at_1':sum(r['sampled_correct_of_32'] for r in results)/(87*32),'pass_at_8':sum(r['pass_at_8'] for r in results)/87,'pass_at_32':sum(r['pass_at_32'] for r in results)/87,
          'first8_empirical_pass_rate':sum(r['first8_any'] for r in results)/87,'truncated_candidates':sum(r['truncated_candidates'] for r in results)}
        allmetrics[label]=metrics;write_json(out/label/'metrics.json',metrics);write_json(out/'partial-summary.json',allmetrics)
    write_json(out/'summary.json',{'complete':True,'metrics':allmetrics,'protocol_sha256':identity['protocol_sha256'],'notes':protocol['notes']})
    with (out/'per-task.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    lines=['# 固定87题：四模型统一验证','','| 模型 | Greedy Accuracy | 采样 Pass@1 | Pass@8 | Pass@32 |','|---|---:|---:|---:|---:|']
    for label,m in allmetrics.items():lines.append(f"|{label}|{m['greedy_accuracy']:.2%} ({m['greedy_passed']}/87)|{m['sampled_pass_at_1']:.2%}|{m['pass_at_8']:.2%}|{m['pass_at_32']:.2%}|")
    lines+=['','每题1次贪心+32次采样，四个8候选批次。Pass@k=mean[1-C(32-c,k)/C(32,k)]；另存first8经验覆盖率，不能与估计Pass@8混淆。','','本轮没有训练或按分数挑选checkpoint。87题曾参与配方开发，不能称为全新最终测试；未知预训练污染未排除。硬件/训练精度等差异限制因果解释。']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(allmetrics),flush=True)

if __name__=='__main__':main()
