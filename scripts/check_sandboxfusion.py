"""Probe the deployed loopback SandboxFusion service using official run_code API."""
import argparse,json,time,urllib.request,urllib.error
from pathlib import Path

def rpc(url,code,stdin='',timeout=3,language='python'):
    request=urllib.request.Request(url+'/run_code',data=json.dumps({'language':language,'code':code,'stdin':stdin,'run_timeout':timeout}).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=60) as r:return json.load(r)

def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:18080');a=p.parse_args();results={}
    for attempt in range(60):
        try:
            r=rpc(a.url,'print("SandboxFusion ready")');assert r['status']=='Success';break
        except (OSError,AssertionError):time.sleep(2)
    else:raise RuntimeError('SandboxFusion did not become ready')
    cases=[('python_stdio','import sys\nprint(sum(map(int,sys.stdin.buffer.read().split())))','3 4\n','7'),
      ('python_function','def add(a,b): return a+b\nassert add(3,4)==7\nprint("passed")','','passed'),
      ('main_guard','if __name__=="__main__":\n print(input()[::-1])','abc\n','cba')]
    for name,code,stdin,expected in cases:
        r=rpc(a.url,code,stdin);assert r['status']=='Success' and r['run_result']['stdout'].strip()==expected,(name,r);results[name]=r
    r=rpc(a.url,'raise ValueError("probe")');assert r['status']=='Failed' and r['run_result']['return_code']!=0,r;results['runtime_error']=r
    r=rpc(a.url,'while True: pass',timeout=1);assert r['run_result']['status']=='TimeLimitExceeded',r;results['timeout']=r
    r=rpc(a.url,'print("recovered")');assert r['status']=='Success' and r['run_result']['stdout'].strip()=='recovered';results['recovery_after_timeout']=r
    out=Path(__file__).resolve().parents[1]/'outputs/sandboxfusion/acceptance.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'passed':True,'url':a.url,'checks':results},ensure_ascii=False,indent=2),encoding='utf8');print('SandboxFusion acceptance passed:',', '.join(results))
if __name__=='__main__':main()
