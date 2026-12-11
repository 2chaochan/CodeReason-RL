"""Relay raw SandboxFusion HTTP through an existing private Jupyter connection.

Neither side executes candidate code; only the isolated SandboxFusion does.
Remote endpoint is loopback-only. Session cookies stay in the local state file.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote,urlsplit
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError
import uuid


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False),encoding='utf8',newline='\n');tmp.replace(path)


def validate(payload):
    if not isinstance(payload,dict) or set(payload)-{'language','code','stdin','run_timeout','memory_limit_MB'}:
        raise ValueError('Unsupported SandboxFusion request')
    if payload.get('language')!='python' or not isinstance(payload.get('code'),str) or not isinstance(payload.get('stdin',''),str):
        raise ValueError('Only Python code/stdin forwarding is supported')
    if not 0 < payload.get('run_timeout',15) <= 30 or payload.get('memory_limit_MB',0)!=0:
        raise ValueError('Unsupported execution limits')
    if len(json.dumps(payload).encode())>2*1024**2:raise ValueError('Request too large')


def serve(directory,port):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    root=Path(directory).resolve()
    for name in ('requests','responses','acks','committed'):(root/name).mkdir(parents=True,exist_ok=True)
    def clean():
        while True:
            for flag in (root/'committed').glob('*.json'):
                if (root/'acks'/flag.name).exists():
                    for folder in ('requests','responses','acks','committed'):
                        try:(root/folder/flag.name).unlink(missing_ok=True)
                        except OSError:pass
            time.sleep(.2)
    import threading
    threading.Thread(target=clean,daemon=True).start()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,value):
            body=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):self.reply(200,{'bridge':'jupyter-to-loopback-sandboxfusion'})
        def do_POST(self):
            if self.path!='/run_code':self.reply(404,{'error':'route'});return
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=2*1024**2:raise ValueError('size')
                payload=json.loads(self.rfile.read(n));validate(payload)
            except (ValueError,TypeError):self.reply(400,{'error':'unsupported request'});return
            nonce=uuid.uuid4().hex;request=root/'requests'/(nonce+'.json');response=root/'responses'/(nonce+'.json')
            write(request,{'nonce':nonce,'payload':payload})
            deadline=time.monotonic()+payload.get('run_timeout',15)+65
            while not response.exists() and time.monotonic()<deadline:time.sleep(.1)
            if response.exists():
                value=json.loads(response.read_text());write(root/'acks'/(nonce+'.json'),{'nonce':nonce})
                request.unlink(missing_ok=True)
                try:self.reply(200 if value.get('ok') else 502,value.get('reply',{'bridge_error':value.get('error','infrastructure')}))
                except (BrokenPipeError,ConnectionResetError):pass
            else:
                # Timed-out requests are not negative rewards. Mark for cleanup;
                # the GPU client will raise InfrastructureError and keep samples.
                write(root/'acks'/(nonce+'.json'),{'nonce':nonce,'timed_out':True})
                request.unlink(missing_ok=True)
                try:self.reply(502,{'bridge_error':'local worker unavailable; no reward assigned'})
                except (BrokenPipeError,ConnectionResetError):pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.daemon_threads=True
    print('BRIDGE_LISTENING',port,flush=True);server.serve_forever()


def relay(session_path,remote_directory,sandbox_url,status_path,stop_file):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from grpo.jupyter_transport import ContentsTransport
    session=json.loads(Path(session_path).read_text());main=ContentsTransport(session)
    parsed=urlsplit(sandbox_url)
    if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost'):raise ValueError('Local SandboxFusion required')
    root=remote_directory.strip('/');active={};completed=set();count=0
    def transport():return ContentsTransport(session)
    def one(nonce):
        api=transport();request=api.get_json(root+'/requests/'+nonce+'.json')
        if request['nonce']!=nonce:raise ValueError('Request nonce differs')
        payload=request['payload'];validate(payload)
        try:
            opener=build_opener(ProxyHandler({}))
            with opener.open(Request(sandbox_url.rstrip('/')+'/run_code',data=json.dumps(payload).encode(),
                             headers={'Content-Type':'application/json'}),timeout=payload.get('run_timeout',15)+20) as response:
                raw=response.read(4*1024**2+1)
            if len(raw)>4*1024**2:raise ValueError('Response too large')
            result={'ok':True,'reply':json.loads(raw)}
        except (OSError,ValueError):result={'ok':False,'error':'SandboxFusion forwarding failed; no reward assigned'}
        api.publish(root+'/responses/'+nonce+'.json',result)
        # Jupyter DELETE may call send2trash on a network filesystem and block
        # its event loop. A remote janitor unlinks only after publication AND
        # response consumption, using ordinary filesystem unlink instead.
        api.request('/api/contents/'+quote(root+'/committed/'+nonce+'.json',safe='/'),'PUT',
                    {'type':'file','format':'text','content':json.dumps({'nonce':nonce})})
        return nonce
    with ThreadPoolExecutor(max_workers=4) as executor:
        while not Path(stop_file).exists():
            for nonce,future in list(active.items()):
                if future.done():
                    try:future.result();completed.add(nonce);count+=1
                    except Exception as e:print('BRIDGE_REQUEST_FAILED',type(e).__name__,flush=True)
                    del active[nonce]
            try:entries=main.list_directory(root+'/requests')
            except HTTPError as error:
                if error.code!=404:raise
                # The Contents API can race a janitor unlink while constructing
                # a directory listing. Retry; never terminate the reward relay.
                time.sleep(.3);continue
            for entry in entries:
                nonce=Path(entry['name']).stem
                if entry['name'].endswith('.json') and re.fullmatch('[0-9a-f]{32}',nonce) and nonce not in active and nonce not in completed and len(active)<4:
                    active[nonce]=executor.submit(one,nonce)
            write(status_path,{'state':'running','forwarded':count,'active':len(active),'time':time.time()})
            time.sleep(.2)
    write(status_path,{'state':'stopped','forwarded':count,'time':time.time()})


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    r=sub.add_parser('serve');r.add_argument('--directory',required=True);r.add_argument('--port',type=int,default=18081)
    l=sub.add_parser('relay');l.add_argument('--session',required=True);l.add_argument('--remote-directory',required=True)
    l.add_argument('--sandbox-url',default='http://127.0.0.1:18080');l.add_argument('--status',required=True);l.add_argument('--stop-file',required=True)
    a=p.parse_args()
    if a.mode=='serve':serve(a.directory,a.port)
    else:relay(a.session,a.remote_directory,a.sandbox_url,a.status,a.stop_file)


if __name__=='__main__':main()
