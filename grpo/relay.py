"""Synchronous real-reward RPC over a private Jupyter-relayed file queue."""
from pathlib import Path
import time
import uuid
from grpo.common import fingerprint,load_data,read_json,source_hashes,write_json
from codereason.sandbox.client import InfrastructureError


class QueueJudge:
    def __init__(self,directory,data_version):
        if directory is None:raise ValueError('--relay-dir required')
        self.directory=Path(directory).resolve();self.data_version=data_version
        frozen=read_json(self.directory/'identity.json')
        _,data=load_data(data_version)
        if frozen['grpo_code']!=source_hashes() or frozen['datasets'][data_version]!=data:
            raise InfrastructureError('Queue worker code/data differs')
        self.binding=fingerprint(frozen)
        if self.rpc({'op':'health'},60)!=frozen:
            raise InfrastructureError('Queue worker health identity differs')
        self.identity={**frozen,'kind':'jupyter-queue-local-docker','data_version':data_version,'data':data}

    def rpc(self,payload,timeout):
        request={'binding':self.binding,'payload':payload,'nonce':uuid.uuid4().hex}
        identifier=fingerprint(request)
        write_json(self.directory/'requests'/(identifier+'.json'),request)
        response=self.directory/'responses'/(identifier+'.json')
        deadline=time.monotonic()+timeout
        while not response.exists():
            if time.monotonic()>=deadline:raise InfrastructureError('Jupyter judge queue timed out; no reward assigned')
            time.sleep(.5)
        reply=read_json(response)
        if reply.get('request_sha256')!=identifier or reply.get('binding')!=self.binding or reply.get('error'):
            raise InfrastructureError('Invalid or failed queue response; no reward assigned')
        return reply['result']

    def batch(self,requests):
        if len(requests)>128:
            return [r for start in range(0,len(requests),128) for r in self.batch(requests[start:start+128])]
        items=[{'task_id':r['task_id'],'completion':c} for c,r in requests]
        reply=self.rpc({'op':'evaluate','items':items,'data_version':self.data_version},60+len(items)*100)
        if (reply.get('request_sha256')!=fingerprint(items) or reply.get('data_version')!=self.data_version
                or len(reply['results'])!=len(items)
                or any(a['task_id']!=b['task_id'] for a,b in zip(items,reply['results']))):
            raise InfrastructureError('Queue judgement alignment differs')
        return reply['results']
