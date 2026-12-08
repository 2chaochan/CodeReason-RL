"""Standard-input/output judging; expected outputs stay in the trusted host."""
import ast,time
from pathlib import Path
from .client import DockerSandbox,Limits,InfrastructureError,IMAGE
from .protocol import decode
from .judge import extract_code,ALLOWED_IMPORTS

class DockerStdioSandbox(DockerSandbox):
    def __init__(self):
        super().__init__(Limits(test_seconds=3,container_seconds=25,output_bytes=1048576))
        directory=Path(__file__).parent
        self.runner=(directory/'protocol.py').read_text(encoding='utf8')+'\n'+(directory/'stdio_worker.py').read_text(encoding='utf8')

    def preflight(self):
        import hashlib
        runtime=DockerSandbox().preflight()
        result=self.invoke({'code':'print(input())','inputs':['stdio-probe\n'],'seconds':3})
        if result['status']!='ok' or decode(result['value'])!=[{'status':'ok','stdout':'stdio-probe\n'}]:
            raise InfrastructureError('stdio execution probe failed')
        return {**runtime,'stdio_runner_sha256':hashlib.sha256(self.runner.encode()).hexdigest(),
                'stdio_limits':vars(self.limits),'comparator':'exact whitespace tokens'}

    def judge(self,completion,tests,stop_on_failure=False):
        started=time.monotonic()
        try:code=extract_code(completion);tree=ast.parse(code)
        except (ValueError,SyntaxError):return {'status':'syntax_error','passed':0,'total':len(tests),'wall_seconds':time.monotonic()-started}
        for node in ast.walk(tree):
            if isinstance(node,ast.Import) and any(a.name.split('.')[0] not in ALLOWED_IMPORTS for a in node.names):return {'status':'unsupported_import','passed':0,'total':len(tests)}
            if isinstance(node,ast.ImportFrom) and (node.level or (node.module or '').split('.')[0] not in ALLOWED_IMPORTS):return {'status':'unsupported_import','passed':0,'total':len(tests)}
        passed=0;status='pass';failures=[]
        for start in range(0,len(tests),4):
            batch=tests[start:start+4]
            result=self.invoke({'code':code,'inputs':[t['input'] for t in batch],'seconds':self.limits.test_seconds})
            if result['status']!='ok':status=result['status'];break
            values=decode(result['value'])
            if len(values)!=len(batch):raise InfrastructureError('stdio batch alignment')
            for i,(r,t) in enumerate(zip(values,batch)):
                ok=r['status']=='ok' and r['stdout'].split()==t['output'].split()
                if ok:passed+=1
                else:
                    failure=r['status'] if r['status']!='ok' else 'wrong_answer'
                    failures.append({'test':start+i,'status':failure});status=failure
            if stop_on_failure and failures:break
        return {'status':'pass' if passed==len(tests) else status,'passed':passed,'total':len(tests),'failures':failures,'wall_seconds':time.monotonic()-started}

def StdioSandbox():
    """Compatibility entry point; all new stdio judging follows the default factory."""
    from .factory import stdio_sandbox
    return stdio_sandbox()
