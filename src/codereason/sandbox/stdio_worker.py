"""Container-only controller; each input starts a fresh isolated Python child."""
import json,resource,subprocess,sys,threading,time

def execute(code,text,seconds):
    p=subprocess.Popen([sys.executable,'-I','-B','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    buffers=[bytearray(),bytearray()];overflow=threading.Event()
    def drain(pipe,buf):
        while True:
            b=pipe.read(4096)
            if not b:break
            if len(buf)+len(b)>32768:overflow.set()
            else:buf.extend(b)
    def feed():
        try:p.stdin.write(text.encode());p.stdin.close()
        except (BrokenPipeError,OSError):pass
    threads=[threading.Thread(target=drain,args=(s,b),daemon=True) for s,b in zip((p.stdout,p.stderr),buffers)]
    threads.append(threading.Thread(target=feed,daemon=True))
    for t in threads:t.start()
    deadline=time.monotonic()+seconds;status='ok'
    while p.poll() is None:
        if overflow.is_set():status='output_limit';break
        if time.monotonic()>deadline:status='timeout';break
        time.sleep(.01)
    if p.poll() is None:p.kill()
    p.wait()
    for t in threads:t.join(timeout=1)
    if overflow.is_set():status='output_limit'
    if status=='ok' and p.returncode:status='runtime_error'
    return {'status':status,'stdout':buffers[0].decode('utf8',errors='replace') if status=='ok' else ''}

resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
payload=json.load(sys.stdin)
results=[execute(payload['code'],s,payload['seconds']) for s in payload['inputs']]
sys.stdout.write(json.dumps({'status':'ok','value':encode(results)},allow_nan=False))
