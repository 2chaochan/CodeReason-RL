"""Broad SFT cohort: remove benchmark overlaps, group duplicates, freeze 95/5 split."""
import ast,difflib,json,random,re,sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from prepare_mbpp_grpo import read_sources,entity
from prepare_mbpp_test_comparison import alpha_code

def main():
    source=ROOT/'data/processed/CodeAlpaca-7646-Recovered';m=read_json(source/'manifest.json')
    if digest(source/'all.jsonl')!=m['artifacts']['all.jsonl']['sha256']:raise ValueError('Recovered source changed')
    rows=[json.loads(x) for x in (source/'all.jsonl').read_text(encoding='utf8').splitlines()]
    provenance=[json.loads(x) for x in (source/'provenance.jsonl').read_text(encoding='utf8').splitlines()]
    splits,entities,raw,sources=read_sources(ROOT)
    reserved=splits['test']+splits['validation']+splits['prompt']+[k for k in entities if k.startswith('HumanEval/')]
    text=defaultdict(list);code=defaultdict(list);alpha=defaultdict(list);words={k:set(entities[k]['text_key'].split()) for k in reserved}
    for k in reserved:
        e=entities[k];text[e['text_key']].append(k)
        if e['code_key']:code[e['code_key']].append(k)
        if k in raw:a=alpha_code(raw[k]['code'])
        else:a=alpha_code(next(r['prompt']+r['canonical_solution'] for r in __import__('pyarrow.parquet',fromlist=['read_table']).read_table(ROOT/'data/raw/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet').to_pylist() if r['task_id']==k))
        if a:alpha[a].append(k)
    retained=[];excluded=[];seen=set();keys=[]
    for i,row in enumerate(rows):
        e=entity('wide_'+str(i+1),row['instruction'],row['output']);a=alpha_code(row['output']);hits=[]
        for reason,ids in [('benchmark_text',text.get(e['text_key'],[])),('benchmark_ast',code.get(e['code_key'],[])),('benchmark_alpha_ast',alpha.get(a,[]))]:
            hits.extend({'reason':reason,'other':k} for k in ids)
        x=set(e['text_key'].split())
        for k in reserved:
            y=words[k]
            if len(x&y)/max(1,len(x|y))>=.7 and difflib.SequenceMatcher(None,e['text_key'],entities[k]['text_key'],autojunk=False).ratio()>=.9:
                if e['text_key']!=entities[k]['text_key']:hits.append({'reason':'conservative_benchmark_near_text','other':k})
        h=fingerprint(row)
        if h in seen:hits.append({'reason':'exact_record_duplicate'})
        seen.add(h)
        if hits:excluded.append({'source_row':i+1,'cohort':provenance[i]['cohort'],'hits':hits});continue
        retained.append((i,row));keys.append([('instruction',e['text_key']),('answer',row['output'].strip())]+([('alpha_ast',a)] if a else []))
    parent=list(range(len(retained)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    owner={}
    for i,ks in enumerate(keys):
        for k in ks:
            if k in owner:parent[find(i)]=find(owner[k])
            else:owner[k]=i
    groups=defaultdict(list)
    for i in range(len(retained)):groups[find(i)].append(i)
    ids=list(groups);random.Random(42).shuffle(ids);target=round(len(retained)*.05);val=set();n=0
    for k in ids:
        if n+len(groups[k])<=target:val.add(k);n+=len(groups[k])
    out=ROOT/'data/processed/CodeAlpaca-Wide-SFT';out.mkdir(parents=True,exist_ok=True)
    selected={'train':[],'validation':[]};lineage=[]
    for j,(i,row) in enumerate(retained):
        split='validation' if find(j) in val else 'train';selected[split].append(row)
        lineage.append({'split':split,'source_row':i+1,'record_sha256':fingerprint(row),'cohort':provenance[i]['cohort'],
          'verification_status':provenance[i]['verification_status'],'review_category':provenance[i]['review_category'],'historical_execution_status':provenance[i]['historical_execution_status'],'group':find(j)})
    for split,rs in selected.items():(out/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf8',newline='\n')
    (out/'lineage.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in lineage),encoding='utf8',newline='\n')
    write_json(out/'exclusions.json',excluded)
    binding={'source_sha256':digest(source/'all.jsonl'),'reserved':reserved,'reserved_sources':sources,'seed':42,'grouping':'normalized instruction, identical answer, identifier-normalized AST','quality_policy':'retain unverified and disputed samples; only benchmark overlap and exact duplicate filtering',
      'artifacts':{s:{'rows':len(rs),'sha256':digest(out/(s+'.jsonl'))} for s,rs in selected.items()},'lineage_sha256':digest(out/'lineage.jsonl'),'exclusions_sha256':digest(out/'exclusions.json')}
    manifest={'ready':True,'source_rows':7646,'retained':len(retained),'excluded':len(excluded),'binding':binding,'fingerprint':fingerprint(binding),
      'split_counts':{s:len(rs) for s,rs in selected.items()},'split_cohorts':{s:dict(Counter(r['cohort'] for r in lineage if r['split']==s)) for s in selected},
      'notes':['No quality-filter rerun; unverified/disputed answers remain deliberately included in this broad-data experiment.','All masks and internal validation split frozen before training; no MBPP/HumanEval scores used for model selection.','Known/possible benchmark overlaps removed by lexical/structural heuristics, not a guarantee against all semantic or unknown pretraining contamination.','Already observed MBPP test results are development diagnostics, not a fresh unseen final-test claim.']}
    write_json(out/'manifest.json',manifest);print(json.dumps({k:manifest[k] for k in ('source_rows','retained','excluded','split_counts','split_cohorts')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
