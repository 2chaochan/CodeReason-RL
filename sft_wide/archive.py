"""Archive the detached SFT job after completion; requires the local tunnel."""
import hashlib,json,sys,time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'outputs/corex-control'))
import jupyter_files as j
ROOT='outputs/sft-wide7646-20261208'
LOCAL=Path(__file__).resolve().parents[2]/'reports/experiments/sft-wide7646-20261208'
LOCAL.mkdir(parents=True,exist_ok=True)
def binary(remote,local):
 local=Path(local);local.parent.mkdir(parents=True,exist_ok=True)
 tmp=local.with_suffix(local.suffix+'.partial')
 with j.opener.open(Request(j.BASE+'/files/'+quote(remote,safe='/'),headers=j.headers),timeout=180) as r,tmp.open('wb') as f:
  while b:=r.read(1024**2):f.write(b)
 tmp.replace(local)
while True:
 try:
  job=j.get_json(ROOT+'/job.json')
  (LOCAL/'job.json').write_text(json.dumps(job,indent=2),encoding='utf8')
  if job['state'] in ('finished','failed'):
   for n in ('smoke.log','train.log','supervisor.log'):
    try:(LOCAL/n).write_text(j.get(ROOT+'/'+n),encoding='utf8')
    except Exception:pass
   if job['state']=='finished':
    for n in ('metrics.json','run.json','length-report.json','trainer_state.json','loss-history.json','requirements.actual.txt','update-confirmed.json','loss-curves.png'):
     binary(ROOT+'/train/'+n,LOCAL/n)
    for entry in j.list_directory(ROOT+'/train/adapter'):
     if entry['type']=='file':binary(entry['path'],LOCAL/'adapter'/entry['name'])
    actual=hashlib.sha256((LOCAL/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    expected=json.loads((LOCAL/'metrics.json').read_text())['adapter_sha256']
    if actual!=expected:raise RuntimeError('Downloaded adapter checksum mismatch')
    (LOCAL/'archive-complete.json').write_text(json.dumps({'state':'finished','adapter_sha256':actual,'remote':ROOT}),encoding='utf8')
   print(json.dumps(job),flush=True);break
 except Exception as e:print(repr(e),flush=True)
 time.sleep(45)
