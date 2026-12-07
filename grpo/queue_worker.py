"""Durable local Docker worker reached through the user's private Jupyter session."""
import argparse
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from grpo.common import read_json,write_json,fingerprint,source_hashes,load_data
from grpo.jupyter_transport import ContentsTransport
from grpo.local_judge import JudgeApplication
from codereason.sandbox.client import InfrastructureError

def process_one(request,app,frozen):
    if request['binding']!=fingerprint(frozen):raise ValueError('Foreign worker binding')
    payload=request['payload'];op=payload.get('op')
    reply={'binding':request['binding'],'request_sha256':fingerprint(request)}
    try:
        if payload=={'op':'health'}:result=frozen
        elif op=='evaluate' and set(payload)=={'op','items','data_version'}:
            version=payload['data_version']
            if load_data(version)[1]!=frozen['datasets'][version]:raise ValueError('Frozen data changed')
            result=app.evaluate({k:v for k,v in payload.items() if k!='op'})
        else:raise ValueError('Unknown queue operation')
        reply['result']=result
    except (InfrastructureError,ValueError,KeyError,TypeError) as e:reply['error']=type(e).__name__
    return reply

def durable_reply(request,path,app,frozen):
    path=Path(path)
    if path.exists():
        cached=read_json(path);reply=cached['reply']
        if cached['sha256']!=fingerprint(reply):raise ValueError('Local judgement cache content changed')
        if reply.get('request_sha256')!=fingerprint(request) or reply.get('binding')!=fingerprint(frozen):raise ValueError('Stale local response cache')
        return reply
    reply=process_one(request,app,frozen);write_json(path,{'reply':reply,'sha256':fingerprint(reply)});return reply

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session-file',required=True,type=Path)
    p.add_argument('--queue',required=True);p.add_argument('--cache',required=True,type=Path);p.add_argument('--stop-file',required=True,type=Path)
    a=p.parse_args();api=ContentsTransport(read_json(a.session_file));app=JudgeApplication();frozen=app.health
    if api.get_json(a.queue+'/identity.json')!=frozen:raise ValueError('Worker and remote code/data differ')
    done=set()
    while not a.stop_file.exists():
        if source_hashes()!=frozen['grpo_code']:raise ValueError('Online worker source changed')
        for item in sorted(api.list_directory(a.queue+'/requests'),key=lambda x:x['created']):
            name=item['name']
            if not re.fullmatch(r'[a-f0-9]{64}\.json',name) or name in done:continue
            request=api.get_json(a.queue+'/requests/'+name)
            if fingerprint(request)!=name[:-5]:raise ValueError('Queue request hash mismatch')
            write_json(a.cache/'requests'/name,request)
            try:existing=api.get_json(a.queue+'/responses/'+name)
            except HTTPError as e:
                if e.code!=404:raise
            else:
                if existing.get('request_sha256')!=name[:-5] or existing.get('binding')!=fingerprint(frozen):raise ValueError('Foreign published response')
                write_json(a.cache/'responses'/name,{'reply':existing,'sha256':fingerprint(existing)})
                done.add(name);continue
            reply=durable_reply(request,a.cache/'responses'/name,app,frozen)
            api.publish(a.queue+'/responses/'+name,reply)
            done.add(name)
            print({'done':len(done),'op':request['payload']['op'],'items':len(request['payload'].get('items',[])),'error':reply.get('error')},flush=True)
        time.sleep(1)
if __name__=='__main__':main()
