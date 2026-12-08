"""SandboxFusion execution adapter retaining trusted-host answer comparison."""
import hashlib,json,os,urllib.request
from urllib.parse import urlsplit
from .client import DockerSandbox,InfrastructureError,Limits
from .protocol import decode,encode,VERSION
from .stdio import DockerStdioSandbox

class FusionTransport:
    def configure(self,url):
        self.url=(url or os.environ.get('SANDBOXFUSION_URL','http://127.0.0.1:18080')).rstrip('/')
        parsed=urlsplit(self.url)
        if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost') or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise ValueError('Use the loopback SandboxFusion endpoint or SSH reverse tunnel')
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self,code,stdin='',timeout=15):
        payload={'language':'python','code':code,'stdin':stdin,'run_timeout':timeout,'memory_limit_MB':0}
        try:
            req=urllib.request.Request(self.url+'/run_code',data=json.dumps(payload,allow_nan=False).encode(),headers={'Content-Type':'application/json'})
            with self.opener.open(req,timeout=timeout+20) as response:
                body=response.read(4*1024**2+1)
            if len(body)>4*1024**2:raise ValueError('response limit')
            reply=json.loads(body)
            if not isinstance(reply,dict) or reply.get('status') not in ('Success','Failed'):raise ValueError('SandboxFusion infrastructure error')
            run=reply.get('run_result')
            if not isinstance(run,dict) or run.get('status') not in ('Finished','TimeLimitExceeded','Error'):raise ValueError('invalid run result')
            if run['status']=='Error':raise ValueError('SandboxFusion executor error')
            if run['status']=='Finished' and type(run.get('return_code')) is not int:raise ValueError('missing return code')
            if reply['status']=='Success' and (run['status']!='Finished' or run['return_code']!=0):raise ValueError('inconsistent execution status')
            if type(run.get('stdout')) is not str:raise ValueError('missing stdout')
            return reply
        except (OSError,ValueError,KeyError,TypeError,TimeoutError):
            raise InfrastructureError('SandboxFusion unavailable or invalid response; no reward assigned') from None

    def invoke(self,payload):
        reply=self.request(self.runner,json.dumps(payload,allow_nan=False),self.limits.container_seconds)
        r=reply['run_result']
        if r['status']=='TimeLimitExceeded':return {'status':'timeout'}
        if r.get('return_code')!=0:return {'status':'runtime_error','error_type':'worker_exit_'+str(r.get('return_code'))}
        try:
            if len(r['stdout'].encode())>self.limits.output_bytes:return {'status':'output_limit'}
            result=json.loads(r['stdout'])
            if not isinstance(result,dict) or result.get('status') not in ('ok','runtime_error','timeout','memory_limit','output_limit'):raise ValueError()
            if result['status']=='ok':decode(result['value'])
            return result
        except (ValueError,KeyError,TypeError,RecursionError):return {'status':'runtime_error','error_type':'invalid_candidate_response'}

    def preflight(self):
        code='''import json,sys,os,hashlib,pathlib
root=pathlib.Path('/app/sandbox')
print(json.dumps({'python':sys.version,'uid':os.getuid(),'server_files':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'runners/major.py',root/'server/sandbox_api.py',root/'configs/codereason.yaml'] if p.exists()}}))
'''
        r=self.request(code)
        try:
            assert r['status']=='Success' and r['run_result']['return_code']==0
            remote=json.loads(r['run_result']['stdout'])
            assert isinstance(remote['server_files'],dict) and remote['server_files']
        except (ValueError,KeyError,TypeError,AssertionError):raise InfrastructureError('SandboxFusion identity probe failed') from None
        probe=self.invoke(self.probe_payload())
        if probe.get('status')!='ok':raise InfrastructureError('SandboxFusion worker probe failed')
        return {'engine':'sandboxfusion','endpoint':self.url,'remote':remote,'runner_sha256':hashlib.sha256(self.runner.encode()).hexdigest(),'protocol_version':VERSION,'limits':vars(self.limits)}

class FusionSandbox(FusionTransport,DockerSandbox):
    def __init__(self,limits=None,url=None):
        DockerSandbox.__init__(self,limits);self.configure(url)
    def probe_payload(self):return {'mode':'sizeof','value':encode((1,2,3))}

class FusionStdioSandbox(FusionTransport,DockerStdioSandbox):
    def __init__(self,url=None):
        DockerStdioSandbox.__init__(self);self.configure(url)
    def probe_payload(self):return {'code':'print(input())','inputs':['fusion-probe\n'],'seconds':self.limits.test_seconds}
