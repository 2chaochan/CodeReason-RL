"""Complete-checkpoint receipts and journal rollback for exact-run recovery."""
from contextlib import contextmanager
import json
from pathlib import Path
import random
import shutil
import uuid
from grpo.common import digest,read_json,write_json

REQUIRED=('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json')

def seal_checkpoint(folder,binding):
    folder=Path(folder);step=read_json(folder/'trainer_state.json')['global_step']
    if folder.name!=f'checkpoint-{step}':raise ValueError('Checkpoint step/path differs')
    hashes={name:digest(folder/name) for name in REQUIRED}
    write_json(folder/'recovery_complete.json',{'run_fingerprint':binding,'step':step,'files':hashes})

def verify_checkpoint(folder,binding):
    folder=Path(folder);receipt=read_json(folder/'recovery_complete.json')
    if receipt['run_fingerprint']!=binding or set(receipt['files'])!=set(REQUIRED):raise ValueError('Incomplete or foreign checkpoint')
    for name,value in receipt['files'].items():
        if digest(folder/name)!=value:raise ValueError('Checkpoint content changed: '+name)
    if read_json(folder/'trainer_state.json')['global_step']!=receipt['step'] or folder.name!=f"checkpoint-{receipt['step']}":raise ValueError('Checkpoint step differs')
    return receipt['step']

def rollback_journals(output,step):
    out=Path(output);archive=out/'resume-history'/uuid.uuid4().hex
    for name in ('groups.jsonl','rollouts.jsonl'):
        path=out/name
        if not path.exists():continue
        lines=path.read_text(encoding='utf8').splitlines();keep=[]
        for i,line in enumerate(lines):
            try:row=json.loads(line)
            except ValueError:
                if i==len(lines)-1:break
                raise
            index=row['optimizer_step_before_update']
            if type(index) is not int:raise ValueError('Cannot recover unindexed training journal')
            if index<step:keep.append(line)
        archive.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,archive/name)
        tmp=path.with_suffix('.rollback-partial');tmp.write_text(''.join(x+'\n' for x in keep),encoding='utf8',newline='\n');tmp.replace(path)
    if archive.exists():write_json(archive/'receipt.json',{'resume_step':step,'original_logs_preserved':True})

@contextmanager
def preserved_rng():
    import numpy as np
    import torch
    python_state=random.getstate();numpy_state=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):yield
    finally:
        random.setstate(python_state);np.random.set_state(numpy_state)

def reliable_trainer_class(base):
    class ReliableTrainer(base):
        def _save_checkpoint(self,model,trial):
            result=super()._save_checkpoint(model,trial)
            if self.args.should_save:
                folder=Path(self.args.output_dir)/f'checkpoint-{self.state.global_step}'
                seal_checkpoint(folder,read_json(Path(self.args.output_dir)/'run.json')['fingerprint'])
            return result
    return ReliableTrainer
