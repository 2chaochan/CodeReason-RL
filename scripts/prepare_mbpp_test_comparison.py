"""Freeze a blinded test protocol and conservative leakage exclusions before scoring."""
import ast,builtins,json,sys,difflib
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).parent))
from grpo.common import ROOT,read_json,write_json,digest,fingerprint
from prepare_mbpp_grpo import read_sources,inspect_task,prompt_for
from codereason.sandbox.judge import validate_task
from codereason.sandbox.fixtures import CONTRACTS

def alpha_code(code):
    try:tree=ast.parse(code)
    except SyntaxError:return None
    reserved=set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            reserved.update((x.asname or x.name.split('.')[0]) for x in node.names)
    names={}
    def name(x):
        if x in reserved:return x
        if x not in names:names[x]='identifier_'+str(len(names))
        return names[x]
    class Canon(ast.NodeTransformer):
        def visit_FunctionDef(self,n):n.name=name(n.name);return self.generic_visit(n)
        def visit_arg(self,n):n.arg=name(n.arg);return self.generic_visit(n)
        def visit_Name(self,n):n.id=name(n.id);return n
    return ast.dump(Canon().visit(tree),include_attributes=False)

def main():
    out=ROOT/'data/processed/MBPP-Test-Comparison';out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise ValueError('Protocol already frozen; do not redefine after viewing scores')
    splits,entities,raw,sources=read_sources(ROOT)
    # Conservative exclusion uses all official train/development tasks, not merely the 64 gradient tasks.
    reserved=splits['train']+splits['validation']+splits['prompt']+[k for k in entities if k.startswith('sft_')]
    alpha={k:alpha_code(raw[k]['code']) if k in raw else None for k in entities}
    for split in ('train','test'):
        for i,line in enumerate((ROOT/f'data/processed/CodeAlpaca-3K/{split}.jsonl').read_text(encoding='utf8').splitlines(),1):alpha[f'sft_{split}_{i}']=alpha_code(json.loads(line)['output'])
    wordsets={k:set(v['text_key'].split()) for k,v in entities.items()}
    texts=defaultdict(list);codes=defaultdict(list);alphas=defaultdict(list)
    for k in reserved:
        e=entities[k];texts[e['text_key']].append(k)
        if e['code_key']:codes[e['code_key']].append(k)
        if alpha[k]:alphas[alpha[k]].append(k)
    exclusions=[];tasks=[];seen_text=set();seen_code=set()
    for tid in splits['test']:
        e=entities[tid];r=raw[tid];hits=[]
        for reason,ids in [('normalized_text_overlap',texts.get(e['text_key'],[])),('reference_ast_overlap',codes.get(e['code_key'],[])),('alpha_reference_ast_overlap',alphas.get(alpha[tid],[]))]:
            hits.extend({'reason':reason,'other':k} for k in ids)
        x=wordsets[tid]
        for k in reserved:
            y=wordsets[k];j=len(x&y)/max(1,len(x|y))
            if j>=.7:
                similarity=difflib.SequenceMatcher(None,e['text_key'],entities[k]['text_key'],autojunk=False).ratio()
                if similarity>=.9 and e['text_key']!=entities[k]['text_key']:hits.append({'reason':'conservative_near_text','other':k,'ratio':similarity})
        if e['text_key'] in seen_text or e['code_key'] in seen_code:hits.append({'reason':'within_test_duplicate','other':'earlier official test row'})
        seen_text.add(e['text_key']);seen_code.add(e['code_key'])
        interface,reasons=inspect_task(r)
        if not interface or any(reason!='custom_class_requires_fixture_adapter' for reason in reasons):raise ValueError((tid,reasons))
        fixture=['Node'] if r['task_id']==367 else []
        prompt=prompt_for(r['text'],interface['signature'])
        if fixture:prompt=prompt.replace('### Answer\n','### Public input types\nThe runtime supplies these input types; implement the required function.\n'+CONTRACTS['Node']+'\n### Answer\n')
        task={'task_id':tid,'source_task_id':r['task_id'],'prompt':prompt,'entry_point':interface['entry_point'],'tests':r['test_list'],
          'test_setup_code':r['test_setup_code'],'fixture_types':fixture,'reference_code':r['code'],'strict_clean':not hits}
        validate_task(task);tasks.append(task)
        if hits:exclusions.append({'task_id':tid,'text':r['text'],'hits':hits})
    fit=ROOT/'reports/experiments/grpo-fit64-20261208';post=read_json(fit/'post-check.json');model=read_json(fit/'fit/run.json')['identity']['model']
    protocol={'frozen_before_model_test_scoring':True,'models':{'sft':{'merged_sft':model},'grpo':{'merged_sft':model,'experiment':'grpo-fit64-20261208','step':512,'adapter_sha256':post['adapter_sha256']}},
      'official_tasks':500,'strict_clean_tasks':sum(t['strict_clean'] for t in tasks),'excluded_tasks':len(exclusions),
      'decoding':{'do_sample':False,'max_new_tokens':512,'max_prompt_tokens':512,'dtype':'bf16','seed':42},
      'judging':{'engine':'sandboxfusion','test_seconds':10,'container_seconds':20,'memory_MiB':256,'comparison':'source Python equality; exact floats; typed function inputs'},
      'sources':sources,'reserved_scope':'all MBPP train374/validation90/prompt10 plus actual CodeAlpaca SFT train and checkpoint-selection validation; actual GRPO fit64 train and validation are contained in these sets',
      'dedup':'normalized text / function-normalized AST / identifier-normalized AST / Jaccard>=.7 and text ratio>=.9; conservative exclusions are not all confirmed semantic duplicates',
      'limits':'Auditable train/development overlaps excluded. Unknown foundation-model pretraining contamination cannot be certified absent. Official500 results are secondary; strict-clean paired comparison is primary. No test-score checkpoint selection.',
      'tasks_sha256':fingerprint(tasks),'exclusions_sha256':fingerprint(exclusions)}
    for name,rs in [('private-tasks.jsonl',tasks),('public-prompts.jsonl',[{k:t[k] for k in ('task_id','prompt')} for t in tasks])]:
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf8',newline='\n')
    write_json(out/'exclusions.json',exclusions);write_json(out/'protocol.json',protocol)
    print('FROZEN',protocol['official_tasks'],protocol['strict_clean_tasks'],'excluded',len(exclusions),flush=True)
if __name__=='__main__':main()
