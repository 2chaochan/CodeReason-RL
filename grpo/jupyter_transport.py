"""Retry transient Jupyter transport failures; publish identical replies idempotently."""
import json
import time
from urllib.error import HTTPError,URLError
from urllib.parse import quote
from urllib.request import Request,build_opener,ProxyHandler

class ContentsTransport:
    def __init__(self,session,base='http://127.0.0.1:18888',sleep=time.sleep):
        self.base=base;self.sleep=sleep
        self.opener=build_opener(ProxyHandler({}))
        self.headers={'Content-Type':'application/json','Origin':base,'Cookie':'; '.join(c['name']+'='+c['value'] for c in session['cookies'])}
        for c in session['cookies']:
            if c['name']=='_xsrf':self.headers['X-XSRFToken']=c['value']

    def request(self,path,method='GET',payload=None):
        data=json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None
        attempt=0
        while True:
            try:
                with self.opener.open(Request(self.base+path,data=data,headers=self.headers,method=method),timeout=25) as response:
                    raw=response.read()
                return json.loads(raw) if raw else None
            except HTTPError as e:
                if e.code not in (408,429,500,502,503,504):raise
            except (OSError,URLError,TimeoutError):pass
            attempt+=1
            if method=='PATCH':raise PublicationUncertain('Check final reply before retrying rename')
            print(f'Jupyter transport retry {attempt}; no reward assigned',flush=True)
            self.sleep(min(30,2**min(attempt,5)))

    def get(self,path):return self.request('/api/contents/'+quote(path,safe='/')+'?content=1&format=text')['content']
    def get_json(self,path):return json.loads(self.get(path))
    def list_directory(self,path):return self.request('/api/contents/'+quote(path,safe='/')+'?content=1')['content']
    def publish(self,path,value):
        partial=path+'.relay-partial'
        while True:
            try:
                old=self.get_json(path)
            except HTTPError as e:
                if e.code!=404:raise
            else:
                if old!=value:raise ValueError('Existing response differs from cached judgement')
                return
            self.request('/api/contents/'+quote(partial,safe='/'),'PUT',{'type':'file','format':'text','content':json.dumps(value,ensure_ascii=False)+'\n'})
            try:self.request('/api/contents/'+quote(partial,safe='/'),'PATCH',{'path':path})
            except PublicationUncertain:pass
            except HTTPError as e:
                if e.code not in (404,409):raise
            # A lost rename acknowledgement is resolved by reading the final
            # destination, never by evaluating candidate code again.

class PublicationUncertain(OSError):pass
