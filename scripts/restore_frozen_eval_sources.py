"""Restore ONLY newline variants to the original frozen source SHA256.

Git may check out LF while the original freeze recorded CRLF. Never changes
protocol.json, Python statements, prompts, data, or reward semantics.
"""
import argparse
import hashlib
import json
from pathlib import Path


def restore(root,expected):
    root=Path(root).resolve();proof=[]
    sha=lambda b:hashlib.sha256(b).hexdigest()
    for name,target_hash in expected.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Source path outside checkout')
        raw=path.read_bytes()
        if sha(raw)==target_hash:continue
        lf=raw.replace(b'\r\n',b'\n')
        candidates=[b for b in (lf,lf.replace(b'\n',b'\r\n')) if sha(b)==target_hash]
        if not candidates:raise ValueError('Content changed beyond line endings: '+name)
        value=candidates[0];path.write_bytes(value)
        proof.append({'path':name,'before_sha256':sha(raw),'after_sha256':sha(value),'change':'newline-only restoration of frozen original bytes'})
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--report',type=Path);a=p.parse_args()
    path=a.root/'reports/experiments/public-example-protocol-v1/protocol.json';before=path.read_bytes()
    protocol=json.loads(before);proof=restore(a.root,protocol['implementation_sha256'])
    assert path.read_bytes()==before
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps({'restored':proof,'protocol_unchanged':True},indent=2)+'\n',encoding='utf8',newline='\n')
    print('Frozen source hashes verified; newline-only restorations:',len(proof))


if __name__=='__main__':main()
