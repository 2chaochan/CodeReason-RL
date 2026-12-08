"""Assemble all official training tasks, reusing verified parent tasks and audits."""
import json,sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).parent))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from grpo.profile_train import load_pool
from prepare_mbpp_grpo import inspect_task,prompt_for
from codereason.sandbox.fixtures import CONTRACTS
from codereason.sandbox.factory import function_sandbox
from codereason.sandbox.judge import evaluate

def main():
    dest=ROOT/'data/processed/MBPP374';dest.mkdir(parents=True,exist_ok=True)
    path=ROOT/'data/raw/mbpp/full/train-00000-of-00001.parquet';raw=pq.read_table(path).to_pylist()
    audit=ROOT/'reports/experiments/mbpp-official-sandboxfusion-20261208-v2'
    if read_json(audit/'run.json')['sources'][path.relative_to(ROOT).as_posix()]!=digest(path):raise ValueError('Reference audit has different raw source')
    parents,_=load_pool();parents={r['source_task_id']:r for r in parents};exclusions={r['task_id']:r for r in map(json.loads,(ROOT/'data/processed/MBPP-GRPO/exclusions.jsonl').read_text(encoding='utf8').splitlines())}
    catalog=[];missing=[];s=function_sandbox(backend='sandboxfusion')
    for r in raw:
        evidence=read_json(audit/'tasks'/f'train-{r["task_id"]}.json')
        if evidence['official_record_sha256']!=fingerprint(r) or not evidence['primary_passed']:raise ValueError('Reference proof missing')
        tid=f'mbpp_train_{r["task_id"]}';row=parents.get(r['task_id']);fixture=[]
        if row is None:
            interface,reasons=inspect_task(r)
            if reasons and reasons!=['custom_class_requires_fixture_adapter']:raise ValueError((tid,reasons))
            if r['task_id']==601:fixture=['Pair']
            if r['task_id']==927:fixture=['Node']
            prompt=prompt_for(r['text'],interface['signature'])
            if fixture:prompt=prompt.replace('### Answer\n','### Public input types\nThe runtime supplies these input types; implement the required function.\n'+ '\n'.join(CONTRACTS[x] for x in fixture)+'\n### Answer\n')
            row={'task_id':tid,'source_task_id':r['task_id'],'split':'train','text':r['text'],'prompt':prompt,
              'entry_point':interface['entry_point'],'signature':interface['signature'],'reference_code':r['code'],'tests':r['test_list'],
              'test_setup_code':r['test_setup_code'],'fixture_types':fixture,'reference_record_sha256':fingerprint(r),'sampling_weight':1}
            if fixture:
                result=evaluate(row['reference_code'],row,s)
                if result['status']!='pass':raise ValueError((tid,result))
                write_json(dest/'fixture-reference-checks'/(tid+'.json'),result)
            missing.append(row)
        reasons=exclusions.get(tid,{}).get('reasons',[])
        overlaps=[x for x in reasons if x['reason'] in ('exclude_exact_overlap','exclude_overlap')]
        catalog.append({'record':row,'previously_profiled':r['task_id'] in parents,'known_overlap_reasons':overlaps,
          'quarantined':r['task_id']==743,'reference_audit_sha256':digest(audit/'tasks'/f'train-{r["task_id"]}.json')})
    assert len(catalog)==374 and len(missing)==32
    for name,rows in [('catalog.jsonl',catalog),('missing32.jsonl',missing),('generation-inputs.jsonl',[{k:r[k] for k in ('task_id','prompt')} for r in missing])]:
        (dest/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8',newline='\n')
    write_json(dest/'preparation.json',{'total':374,'reference_audits_reused':374,'old_profiles_reused':342,'missing_profiles':32,
      'new_fixture_adapters':2,'missing_with_known_overlap':sum(bool(r['known_overlap_reasons']) for r in catalog if not r['previously_profiled']),
      'raw_sha256':digest(path),'catalog_sha256':digest(dest/'catalog.jsonl')})
    print(read_json(dest/'preparation.json'))
if __name__=='__main__':main()
