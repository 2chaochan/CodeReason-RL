"""Deterministic initial CodeContests screening, with no execution of dataset code."""
import hashlib,json,re,sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grpo.common import ROOT,write_json,fingerprint

def main():
    raw=ROOT/'data/raw/code_contests/data';out=ROOT/'data/processed/CodeContests-Profile100';out.mkdir(parents=True,exist_ok=True)
    reserved=set()
    norm=lambda s:re.sub(r'\W+',' ',s.lower()).strip()
    for pattern in ('valid-*','test-*'):
        for path in raw.glob(pattern):
            reserved.update(norm(r['description']) for r in pq.read_table(path,columns=['description']).to_pylist())
    counts={'raw_train':0,'rating800_1200':0,'python3':0,'standard_io':0,'strict_unique_output_candidates':0};candidates=[];seen=set();sources=[]
    for path in sorted(raw.glob('train-*')):
        counts['raw_train']+=pq.ParquetFile(path).metadata.num_rows
        rows=pq.read_table(path,filters=[('cf_rating','>=',800),('cf_rating','<=',1200)]).to_pylist()
        sources.append({'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size})
        for r in rows:
            counts['rating800_1200']+=1
            refs=[c for lang,c in zip(r['solutions']['language'],r['solutions']['solution']) if lang==3]
            if not refs:continue
            counts['python3']+=1;desc=r['description'];lower=desc.lower()
            if r['input_file'] or r['output_file'] or re.search(r'\binteractive\b',lower):continue
            counts['standard_io']+=1
            # Conservative first version: reject constructive, multi-answer and precision-checker cues.
            output=lower.split('output',1)[-1]
            if re.search(r'any (?:valid|suitable|correct|one|of)|multiple (?:answers|solutions)|several (?:answers|solutions)|print any|output any|absolute or relative|relative or absolute|10\s*\^?\s*[-−]|special judge|construct|permutation',output):continue
            key=norm(desc)
            if key in reserved or key in seen:continue
            seen.add(key);tests=[];inputs={};conflict=False
            for partition in ('public_tests','private_tests','generated_tests'):
                x=r[partition]
                if len(x['input'])!=len(x['output']):conflict=True;break
                for inp,expected in zip(x['input'],x['output']):
                    if inp in inputs:
                        if inputs[inp].split()!=expected.split():conflict=True
                        continue
                    inputs[inp]=expected;tests.append({'input':inp,'output':expected,'partition':partition})
            if conflict or not tests:continue
            wrong=[c for lang,c in zip(r['incorrect_solutions']['language'],r['incorrect_solutions']['solution']) if lang==3]
            tid='cc_'+fingerprint({'name':r['name'],'description':desc})[:16]
            candidates.append({'task_id':tid,'name':r['name'],'rating':r['cf_rating'],'tags':r['cf_tags'],
              'description':desc,'prompt':'### Problem\n'+desc+'\n\nWrite a complete Python 3 program reading standard input and writing standard output. Return only Python code.\n### Answer\n',
              'tests':tests,'references':refs[:3],'incorrect_solutions':wrong[:2],
              'source_file':path.relative_to(ROOT).as_posix(),'source_record_sha256':fingerprint(r),
              'comparator':'exact whitespace-token sequence; no float tolerance; no special checker'})
        print(path.name,len(candidates),flush=True)
    candidates.sort(key=lambda r:fingerprint({'seed':20261208,'task':r['task_id']}))
    counts['strict_unique_output_candidates']=len(candidates)
    target=out/'candidates.jsonl'
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in candidates),encoding='utf8')
    write_json(out/'screening.json',{'counts':counts,'ratings':{n:sum(r['rating']==n for r in candidates) for n in (800,900,1000,1100,1200)},
      'candidates_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'sources':sources,
      'note':'Heuristic strict screening is not proof of unique answers. Full reference checks determine usability; no training/validation/test source mixing.'})
    print(counts)
if __name__=='__main__':main()
