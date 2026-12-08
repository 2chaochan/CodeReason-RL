"""Detached cloud supervisor: smoke first, then the frozen full SFT run."""
import json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path('/private/outputs/sft-wide7646-20261208')
CODE=Path('/private/CodeReason-migration/codereason-sft-wide')
PY='/private/grpo-env-corex/bin/python'
ENV={**os.environ,'CUDA_VISIBLE_DEVICES':'0','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'}
def publish(**data):
 data.update(updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),supervisor_pid=os.getpid())
 p=ROOT/'job.json';q=p.with_suffix('.partial');q.write_text(json.dumps(data,indent=2));q.replace(p)
def run(stage,extra):
 cmd=[PY,'-m','sft_wide.train','--model-path','/private/CodeReason-migration/models/Qwen3-4B-Base','--dataset-dir',str(CODE/'data'),'--output-dir',str(ROOT/stage),*extra]
 with (ROOT/(stage+'.log')).open('a') as log:
  p=subprocess.Popen(cmd,cwd=CODE,env=ENV,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
  publish(state='running',stage=stage,pid=p.pid,command=cmd)
  rc=p.wait()
 if rc:raise RuntimeError(f'{stage} exited {rc}; see {stage}.log')
 return json.loads((ROOT/stage/'metrics.json').read_text())
try:
 smoke=run('smoke',['--smoke'])
 if not smoke['adapter_parameters_changed'] or smoke['steps']!=3:raise RuntimeError('Smoke failed')
 full=run('train',[])
 publish(state='finished',stage='train',metrics=full)
except BaseException as e:
 publish(state='failed',error=repr(e),traceback=traceback.format_exc())
 raise
