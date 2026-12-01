"""Case 5: deterministic reference tests in a restricted Docker container.

Only demonstrated test failures and explicit task-quality defects are removed.
Untested/ambiguous records remain without a correctness claim. No intermediate
dataset or Markdown report is generated.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import string
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data/processed/CodeAlpaca-20k'
SOURCE = FOLDER / 'code_alpaca_20k_case4_syntax.json'
TARGET = FOLDER / 'code_alpaca_20k_case5_logic.json'
IMAGE = 'sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534'
SEED = 20261201


def match(pattern, text):
    return bool(re.search(pattern, text, re.I))


def quality_rejection(row):
    """Require explicit evidence; absence of a test contract is not a defect."""
    task=row['instruction'].strip()
    if match(r'DOM manipulation',task) and match(r'document\.querySelector\(',row['output']):
        return 'non_python_dom_api'
    if (not row['input'].strip() and not match(r'regex|regular expression',task)
            and match(r'(?:following|given) patterns?(?: in python)?[.!:]?\s*$|(?:star )?pattern below(?: in python)?[.!:]?\s*$',task)):
        return 'missing_required_pattern'
    # A constant assignment is valid for initialization tasks. Only reject it
    # when a supplied input must be transformed and no operation is implemented.
    if row['input'].strip() and match(r'\b(?:sort|split|replace|convert|remove|reverse|filter|extract|calculate|compute)\b',task) and not match(r'\b(?:initialize|initialise|declare|assign|hardcode|hard.code|regex|regular expression|syntax|statement|expression|json|paragraph|set (?:the |a )?variable)\b|replace the content of the variable|convert.*(?:code|matrix.*list of lists)',task):
        body=[n for n in ast.parse(row['output']).body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))]
        simple_targets=lambda n:all(isinstance(v,ast.Name) for v in (n.targets if isinstance(n,ast.Assign) else [n.target]))
        if body and all(isinstance(n,(ast.Assign,ast.AnnAssign)) and n.value is not None and simple_targets(n) for n in body):
            try:
                for node in body:ast.literal_eval(node.value)
            except (ValueError,TypeError,SyntaxError):pass
            else:return 'hardcoded_transformation_without_computation'
    return None


def special_plan(row):
    t=row['instruction'].lower();kind=None;mode='exact';hints=[];cases=[]
    is_prime=lambda n:n>=2 and all(n%d for d in range(2,math.isqrt(n)+1))
    if match(r'maximum (?:absolute )?difference',t) and match(r'array|list',t) and not match(r'adjacent|consecutive|index|indices|order|after|before|subarray|pair of arrays|two arrays|two lists|lower element|numpy',t):
        kind='maximum_pair_difference';hints=['diff'];arrays=[[1,4,9],[10,5,1],[1,10,2],[2,2],[3,3,1],[-8,-2,-5],[-3,0,7,1],[9,1,9,1],[0,0,0]]
        cases=[([a],max(a)-min(a)) for a in arrays]
    elif match(r'prime numbers|primes',t) and match(r'array|list',t) and match(r'filter|extract|select|all the prime numbers in|prime numbers (?:from|in) (?:the |a |an |given |input )*(?:array|list)|array with all the prime',t) and not match(r'first|nth|sum|count|range|between|up to|less than|below',t):
        kind='filter_primes';hints=['prime'];arrays=[[],[2,3,4,5],[0,1,2],[-3,2,4],[1,0,-7],[-1,-2,-3],[2,2,3,3,4],[11,2,11,0,-3,4,2],[49,97,121,25],[5]]
        cases=[([a],[n for n in a if is_prime(n)]) for a in arrays]
    elif match(r'prime numbers|primes',t) and match(r'all|list|generate|find',t) and not match(r'first|nth|sum|count|array of|list of integers|list of numbers|data structure|million|1000',t) and (match(r'up to|less than|below|less than or equal|between 2 and 100',t)):
        kind='prime_sequence';hints=['prime'];exclusive=match(r'less than|below',t) and not match(r'less than or equal',t)
        cases=[([n],[k for k in range(2,n if exclusive else n+1) if is_prime(k)]) for n in [5,0,1,2,3,10,25,49,100]]
    elif match(r'punctuation',t) and match(r'string|text',t) and match(r'replace',t) and match(r'with (?:a |an |one |single )?space',t):
        kind='replace_punctuation';hints=['punct','replace'];texts=['','abc','a,b','a.b!','@#','hello, world!','a_b-c','x:y;z?','  a,b  ',string.punctuation]
        cases=[([s],''.join(' ' if c in string.punctuation else c for c in s)) for s in texts]
    elif match(r'punctuation',t) and match(r'string|text',t) and match(r'remove|delete',t) and not match(r'space|whitespace|digit|special|except',t):
        kind='remove_punctuation';hints=['punct','remove'];texts=['','abc','a,b','a.b!','@#','hello, world!','a_b-c','x:y;z?','  a,b  ',string.punctuation]
        cases=[([s],''.join(c for c in s if c not in string.punctuation)) for s in texts]
    elif match(r'matrix',t) and match(r'revers',t) and match(r'rows and columns|rows and (?:the )?columns|row and column',t) and not match(r'each row|transpose|diagonal|spiral',t):
        kind='reverse_matrix_axes';hints=['revers'];mode='matrix'
    elif match(r'matrix|matrices',t) and match(r'transpos',t) and not match(r'in.place|multiply|product|sum|sparse|diagonal|and (?:also|reverse)',t):
        kind='transpose_matrix';hints=['transpos'];mode='matrix'
    if mode=='matrix':
        matrices=[[[1]],[[1,2,3]],[[1],[2],[3]],[[1,2,3],[4,5,6]],[[1,2],[3,4],[5,6]],[[1,2,3],[4,5,6],[7,8,9]],[[-1,2],[0,3]],[[2,2],[1,0]]]
        cases=[([m],[r[::-1] for r in m[::-1]] if kind=='reverse_matrix_axes' else [list(r) for r in zip(*m)]) for m in matrices]
    if not kind:return None
    return finish_plan(row,kind,mode,hints,cases)


def plan(row):
    """Map only specific, unambiguous task contracts; never use answers as oracles."""
    t = row['instruction'].lower()
    special=special_plan(row)
    if special is not None:return special
    # Compound, fixed-example, web, matrix, linked-list and constrained variants
    # require a separate contract rather than an approximate generic oracle.
    if match(r'\b(?:matrix|matrices|linked|tree|graph|dataframe|database|api|website|web |json|csv|file|tensor|numpy|pandas|class|regex|regular expression|nested|2-?d|3-?d|two.dimensional|2.dimensional|two dimensional|three.dimensional|multi.threaded|unit test|test case)\b|\balso\b', t):
        return None
    kind, mode, hints = None, 'exact', []
    arrays = [[], [1], [3,1,2], [3,3,1], [2,2,2], [-3,0,-1,2,0], [1,2,3,4], [4,3,2,1]]
    rng = random.Random(SEED)
    arrays += [[rng.randrange(-8,9) for _ in range(n)] for n in (2,3,5,8,12,17)]
    texts = ['', 'a', 'abba', 'abc', 'racecar', 'abca', 'hello world', 'aabbcc', '12321']
    cases = []
    # Explicit algorithm names or sorting a whole numeric sequence.
    if (match(r'(?:quick[ -]?sort|bubble[ -]?sort|merge[ -]?sort|insertion sort|selection sort|heap[ -]?sort|shell sort)\b',t)
            or (match(r'\bsort(?:s|ing)?\b',t) and match(r'\b(?:array|list|numbers|integers|arguments)\b',t))) and not match(r'\b(?:dictionary|dictionaries|string|strings|words|length|key|index|indices|second|kth|unique|duplicates|absolute|squares|frequency|criteria|custom|pairs|tuples|subarray|sublist|stack|objects|price|reverse|remove|delete|negative|digit|digits|alphabetically|alphabetical|0s|1s|2s)\b|first \d|last \d',t):
        kind='sort'; hints=['sort']; mode='sort'
        descending=match(r'descending|largest to smallest|highest to lowest|non.increasing|decreasing',t) and not match(r'non.decreasing',t)
        cases=[([a],sorted(a,reverse=descending)) for a in arrays]
    elif match(r'palindrome',t) and match(r'check|whether|\bif\b|boolean|determine',t) and not match(r'longest|substring|permut|anagram|ignore|ignoring|case.insensitive|remove|alphanumeric|rearrang|vowels|list of words|palindrome words|sentence',t):
        kind='palindrome'; hints=['palind']; mode='boolean'
        if match(r'list|array',t):
            values=[[],[1],[1,2],[1,2,1],[2,2,2],[1,2,3,2,1],[1,2,3],[0,0],[-1,2,-1]]
            cases=[([v],v==v[::-1]) for v in values]
        elif match(r'number|integer',t):
            cases=[([n],str(n)==str(n)[::-1]) for n in [0,1,11,12,121,123,1001,1221,12321,100]]
        else:
            cases=[([s],s==s[::-1]) for s in texts]
    elif match(r'\bfactorial\b',t) and not match(r'zeros|zeroes|digits|sum|recursive.*and.*iterative|both|all the|numbers|from 1',t):
        kind='factorial'; hints=['fact']; cases=[([n],math.factorial(n)) for n in range(0,10)]
    elif match(r'fibonacci',t) and match(r'nth|n-th|n th|given position',t) and not match(r'first|series|sequence up|list|array|numbers|terms|index of|sum|range',t):
        kind='fibonacci'; hints=['fib']; fib=[0,1]
        for _ in range(12):fib.append(sum(fib[-2:]))
        cases=[([n],fib[n]) for n in [1,2,3,4,5,6,7,8,9,10]]
    elif match(r'\bprime\b',t) and match(r'whether|\bif\b|check|boolean|test|determine',t) and not match(r'primes|all prime|prime numbers|between|range|factor|next|nth|first|sum|count|list|array|largest|smallest|number of',t):
        kind='prime'; hints=['prime']; mode='boolean'
        cases=[([n],n>=2 and all(n%d for d in range(2,math.isqrt(n)+1))) for n in [0,1,2,3,4,5,9,11,25,49,97,121]]
    elif match(r'\banagram',t) and match(r'whether|\bif\b|check|boolean|determine|compare|test',t) and not match(r'group|list|array|substring|ignore|case.insensitive',t):
        kind='anagram'; hints=['anagram']; mode='boolean'
        cases=[([a,b],Counter(a)==Counter(b)) for a,b in [('', ''),('a','a'),('a','b'),('ab','ba'),('listen','silent'),('aab','abb'),('aa','a'),('abc','cba'),('abc','abcc')]]
    elif match(r'\b(?:gcd|greatest common (?:divisor|factor)|highest common factor|gcf)\b',t) and not match(r'list|array|multiple|more than two|extended',t):
        kind='gcd'; hints=['gcd','gcf','hcf']; cases=[([a,b],math.gcd(a,b)) for a,b in [(1,1),(1,7),(7,1),(12,18),(18,12),(17,19),(24,36),(100,25),(8,8)]]
    elif match(r'\b(?:lcm|least common multiple|lowest common multiple)\b',t) and not match(r'list|array|gcd|greatest',t):
        kind='lcm';hints=['lcm'];cases=[([a,b],math.lcm(a,b)) for a,b in [(1,1),(1,7),(7,1),(12,18),(18,12),(17,19),(24,36),(100,25),(8,8)]]
    elif match(r'\brevers',t) and match(r'\b(?:string|list|array)\b',t) and not match(r'words|each|every|order of.*words|word order|integer|number|vowels|recursive.*and|first|last|part|substring|sublist|in groups|chunks|k elements|concat|copy of|sentence|white.?spaces|remove|sort|length|four elements',t):
        kind='reverse'; hints=['reverse']; mode='reverse'
        values=arrays if match(r'\b(?:list|array)\b',t) and not match(r'\bstrings\b',t) else texts
        cases=[([v],v[::-1]) for v in values]
    elif match(r'(?:remove|delete|eliminate|without|unique|distinct)',t) and match(r'duplicat',t) and match(r'list|array|string',t) and not match(r'all occurrences|all the occurrences|sort|adjacent|consecutive|dictionary|dictionaries|second|twice|count|number of|case.insensitive|permut|words|sum|objects',t):
        kind='deduplicate';hints=['duplicate','unique','distinct'];mode='unique_ordered' if match(r'preserv|original order|same order|first occurrence',t) else 'unique'
        values=texts if match(r'string|characters',t) and not match(r'list|array',t) else arrays
        if match(r'list of strings|duplicate strings|unique strings',t):values=[[],['a'],['a','a'],['b','a','b'],['foo','bar','foo'],['x','x','x'],['b','c','a','b','c'],['a','b','c']]
        cases=[([v],list(dict.fromkeys(v))) for v in values]
    elif match(r'\bsum\b',t) and match(r'\b(?:list|array)\b',t) and not match(r'even|odd|square|cube|prime|positive|negative|target|subset|subarray|sublist|pair|two arrays|two lists|digits|nested|largest|smallest|maximum|minimum|product|except|diagonal|consecutive|cumulative|prefix|running|unique|distinct|any two|softmax|divisib|equilibrium|normali|each row|separate|multiply|first|average|partition|second|words|split|strings|neighbors|column|before|all the arrays',t):
        kind='sum_list';hints=['sum','total'];cases=[([a],sum(a)) for a in arrays]
    elif match(r'\b(?:maximum|largest|minimum|smallest)\b',t) and match(r'\b(?:list|array)\b',t) and not match(r'second|third|kth|k-th|missing|positive|negative|difference|distance|product|sum|sub|pair|two|three|frequency|frequent|consecutive|common|index|indices|position|length|number of|peak|first|last|distinct|unique|absolute|greater than|less than|average|strings|palindrom|depth|maximum 3|and.*(?:minimum|maximum|smallest|largest)|maximum, minimum',t):
        kind='extreme';hints=['max','min','largest','smallest']; f=max if match(r'maximum|largest',t) else min
        cases=[([a],f(a)) for a in arrays if a]
    elif match(r'count|number of',t) and match(r'unique characters|distinct characters',t) and not match(r'sort|list|array|each',t):
        kind='unique_char_count';hints=['unique','distinct','count'];cases=[([s],len(set(s))) for s in texts]
    elif match(r'(?:remove|delete)\b.{0,40}\bvowels',t) and match(r'string',t) and not match(r'list|array|first|last|except',t):
        kind='remove_vowels';hints=['vowel','remove'];cases=[([s],''.join(c for c in s if c not in 'aeiou')) for s in ['', 'a','b','aeiou','hello world','banana','rhythm','aabbcee','coding']]
    elif match(r'count|number of',t) and match(r'vowels',t) and match(r'string',t) and not match(r'consonant|each|distinct|unique|words|list|array',t):
        kind='count_vowels';hints=['vowel','count'];cases=[([s],sum(c in 'aeiou' for c in s)) for s in ['', 'a','b','aeiou','hello world','banana','rhythm','aabbcee','coding']]
    elif match(r'remove|delete',t) and match(r'whitespace|white space|spaces',t) and match(r'string',t) and not match(r'leading|trailing|beginning|\bend\b|duplicate|extra|multiple|consecutive|first|last|replace|words|reverse|punctuation|special|split',t):
        kind='remove_spaces';hints=['space','strip','remove']; whitespace=match(r'whitespace|white space',t)
        cases=[([s],''.join(c for c in s if not c.isspace()) if whitespace else s.replace(' ','')) for s in ['', 'abc',' a b ','   ','hello world','a  b  c','x y z','ab cd ef']]
        if whitespace:cases.extend([(['a\tb\nc'],'abc'),(['\t x \n'],'x')])
    elif match(r'uppercase|upper case|lowercase|lower case',t) and match(r'convert|change|make',t) and match(r'string',t) and not match(r'first|each word|every word|capitalize|alternate|alternat|vowels|list|array|commonly|disregard|non.alphabet',t):
        kind='string_case';hints=['upper','lower','case']; f=str.upper if match(r'uppercase|upper case',t) else str.lower
        cases=[([s],f(s)) for s in ['', 'a','ABC','AbCd','hello World','123 abc!','aBcD123','python','X y Z']]
    elif match(r'\bsum\b.{0,20}\bdigits\b|\bdigits\b.{0,20}\bsum\b',t) and not match(r'square|cube|power|recursive.*and|even|odd|between|1 to',t):
        kind='digit_sum';hints=['digit','sum'];cases=[([n],sum(map(int,str(n)))) for n in [0,1,9,10,101,123,999,10203,98765]]
    elif match(r'\bleap year\b',t) and match(r'check|whether|\bif\b|determine|boolean|test',t) and not match(r'list|range|all|next|first|count',t):
        kind='leap_year';hints=['leap'];mode='boolean';cases=[([n],n%4==0 and (n%100!=0 or n%400==0)) for n in [1600,1700,1800,1900,1996,1999,2000,2001,2004,2024,2100]]
    if not kind or not cases:
        return None
    if match(r'positive (?:integers|numbers)|positive integer',t) and kind in ('sort','sum_list','extreme','deduplicate','reverse'):
        cases=[(a,e) for a,e in cases if not any(isinstance(v,list) and any(isinstance(n,(int,float)) and n<=0 for n in v) for v in a)]
    if match(r'non.negative',t) and kind in ('sort','sum_list','extreme','deduplicate','reverse'):
        cases=[(a,e) for a,e in cases if not any(isinstance(v,list) and any(isinstance(n,(int,float)) and n<0 for n in v) for v in a)]
    if kind=='sum_list' and match(r'float',t):
        cases.extend([([[0.5,1.25]],1.75),([[-1.5,2.25,0.25]],1.0)])
    if kind=='sort' and match(r'float',t):
        for a in [[0.5,1.25,-1.5],[2.25,0.25,2.25]]:cases.append(([a],sorted(a,reverse=descending)))
    # Respect clearly stated input-domain restrictions.
    if match(r'non.empty|at least one',t):cases=[(a,e) for a,e in cases if all(v!=[] and v!='' for v in a)]
    if match(r'positive (?:integer|number)',t):cases=[(a,e) for a,e in cases if all(not isinstance(v,int) or v>0 for v in a)]
    if match(r'positive (?:integers|numbers)',t):cases=[(a,e) for a,e in cases if not any(isinstance(v,list) and any(n<=0 for n in v) for v in a)]
    return finish_plan(row,kind,mode,hints,cases)


def finish_plan(row,kind,mode,hints,cases):
    t=row['instruction'].lower()
    if not cases:return None
    functions=[n for n in ast.parse(row['output']).body if isinstance(n,ast.FunctionDef)]
    arity=len(cases[0][0])
    candidates=[]
    for fn in functions:
        params=fn.args.posonlyargs+fn.args.args
        if fn.args.kwonlyargs or fn.args.kwarg or any(a.arg in ('self','cls') for a in params):continue
        if not (len(params)-len(fn.args.defaults)<=arity<=len(params)):continue
        if fn.args.vararg:continue
        candidates.append(fn)
    if len(candidates)>1:
        ranked=sorted(candidates,key=lambda n:sum(h in n.name.lower() for h in hints),reverse=True)
        scores=[sum(h in n.name.lower() for h in hints) for n in ranked]
        if scores[0]==scores[1]:return None
        candidates=ranked[:1]
    if len(candidates)!=1 or len(cases)<6:return None
    body_nodes=[n for fn in functions for n in ast.walk(fn)]
    calls=[n.func.id for n in body_nodes if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    recursive=any(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==fn.name for n in ast.walk(fn)) for fn in functions)
    if match(r'non.recursive|without (?:using )?recursion',t) and recursive:return None
    if match(r'using recursion|using (?:a )?recursive|recursive (?:function|algorithm|solution)',t) and not match(r'non.recursive',t) and not recursive:return None
    if match(r'using (?:a )?while loop',t) and not any(isinstance(n,ast.While) for n in body_nodes):return None
    if match(r'using (?:a )?for.loop',t) and not any(isinstance(n,ast.For) for n in body_nodes):return None
    if match(r'without (?:using )?(?:any )?loop',t) and any(isinstance(n,(ast.For,ast.While,ast.comprehension)) for n in body_nodes):return None
    if match(r'without.*(?:built.in|inbuilt|in.built|predefined)',t):
        named=[name for name in ['sum','max','min','reverse','sorted','sort','factorial','set'] if match(r'\b'+name+r'\b',t.split('without',1)[1])]
        forbidden=named or [name for name in calls if name in dir(__builtins__ if not isinstance(__builtins__,dict) else __import__('builtins'))]
        if any(c in forbidden for c in calls):return None
        if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in forbidden for n in body_nodes):return None
    return {'kind':kind,'mode':mode,'entry':candidates[0].name,
            'require_return':match(r'\breturns?\b',t),
            'in_place':match(r'in.place|without creating (?:a )?(?:new list|copy)',t),
            'no_mutation':match(r'without modifying|without changing|original.*unchanged',t),
            'string_output':kind in ('reverse','deduplicate') and isinstance(cases[0][0][0],str),
            'cases':[{'args':a,'expected':e} for a,e in cases]}


# This worker source runs only inside the restricted Linux container.
WORKER = r'''
import ast,contextlib,io,json,math,resource,sys,traceback
resource.setrlimit(resource.RLIMIT_AS,(192*1024**2,192*1024**2))
resource.setrlimit(resource.RLIMIT_CPU,(2,2))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
SAFE={'math','collections','itertools','functools','heapq','bisect','statistics','re','string','typing','operator','random','decimal','fractions','array','copy'}
class Capture(io.StringIO):
 def write(self,s):
  if self.tell()+len(s)>32768:raise RuntimeError('output limit')
  return super().write(s)
def main(task):
 tree=ast.parse(task['code']);body=[];globals_nodes=[]
 for node in tree.body:
  if isinstance(node,(ast.Import,ast.ImportFrom)):
   mods=[a.name.split('.')[0] for a in node.names] if isinstance(node,ast.Import) else [(node.module or '').split('.')[0]]
   if any(m not in SAFE for m in mods):return {'status':'unverified','reason':'unsupported_import'}
   body.append(node)
  elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):body.append(node)
  elif isinstance(node,(ast.Assign,ast.AnnAssign)):globals_nodes.append(node)
 env={'__name__':'__case5__'}
 with contextlib.redirect_stdout(Capture()),contextlib.redirect_stderr(Capture()):
  exec(compile(ast.Module(body=body,type_ignores=[]),'<sample>','exec'),env)
  # Initialize constants only. Calls, I/O and demo loops are not setup code.
  for node in globals_nodes:
   try:ast.literal_eval(node.value)
   except (ValueError,TypeError,SyntaxError):continue
   try:exec(compile(ast.Module(body=[node],type_ignores=[]),'<constants>','exec'),env)
   except Exception:pass
 fn=env[task['entry']]
 for index,test in enumerate(task['cases']):
  args=json.loads(json.dumps(test['args']));original=json.loads(json.dumps(args));expected=test['expected'];capture=Capture()
  try:
   with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(Capture()):actual=fn(*args)
  except NameError:return {'status':'unverified','reason':'unresolved_global_or_name'}
  except Exception as exc:return {'status':'failed','reason':'runtime_'+type(exc).__name__,'test':index,'args':original,'expected':expected,'actual':repr(exc)[:300]}
  mode=task['mode']
  if actual is None:
   printed=capture.getvalue()
   if printed:
    if isinstance(expected,str):actual=printed[:-1] if printed.endswith('\n') else printed
    else:
     try:actual=ast.literal_eval(printed.strip())
     except (ValueError,SyntaxError):
      if isinstance(expected,list):
       try:actual=[ast.literal_eval(token) for token in (printed.splitlines() if mode=='matrix' else printed.split())]
       except (ValueError,SyntaxError):return {'status':'unverified','reason':'unsupported_print_protocol'}
      else:return {'status':'unverified','reason':'unsupported_print_protocol'}
     if isinstance(expected,list) and isinstance(actual,(int,float)):actual=[actual]
     if mode=='matrix' and isinstance(actual,list) and actual and not isinstance(actual[0],(list,tuple)):actual=[actual]
   elif mode in ('sort','reverse') and not task['require_return'] and args and isinstance(args[0],list):actual=args[0]
   elif task['kind']=='prime_sequence' and expected==[] and not task['require_return']:actual=[]
   else:return {'status':'unverified','reason':'no_return_or_print_protocol'}
  if task['no_mutation'] and args!=original:return {'status':'failed','reason':'unexpected_input_mutation','test':index,'args':original}
  if task['in_place'] and isinstance(expected,list) and args[0]!=expected:return {'status':'failed','reason':'in_place_contract','test':index,'args':original,'expected':expected,'actual':repr(args[0])[:300]}
  if task['string_output'] and not isinstance(actual,str):return {'status':'failed','reason':'string_output_contract','test':index,'args':original,'actual':repr(actual)[:300]}
  if mode=='boolean':
   # Strings are not silently coerced with bool("False").
   if not isinstance(actual,bool):return {'status':'unverified','reason':'ambiguous_boolean_protocol'}
   correct=actual==expected
  elif mode in ('unique','unique_ordered'):
   if not isinstance(actual,(list,tuple,set,str)):correct=False
   else:
    try:
     correct=len(actual)==len(expected) and set(actual)==set(expected)
     if mode=='unique_ordered':correct=correct and list(actual)==expected
    except TypeError:correct=False
  elif isinstance(expected,list):
   def sequence(v):return [sequence(x) for x in v] if isinstance(v,(list,tuple)) else v
   correct=isinstance(actual,(list,tuple)) and sequence(actual)==expected
  elif isinstance(expected,(int,float)):
   correct=isinstance(actual,(int,float)) and not isinstance(actual,bool) and math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-9)
  else:correct=actual==expected
  if not correct:
   if task['kind']=='fibonacci':return {'status':'unverified','reason':'fibonacci_indexing_or_logic_requires_review'}
   if task['kind']=='palindrome' and original==['']:return {'status':'unverified','reason':'empty_string_convention_requires_review'}
   return {'status':'failed','reason':'counterexample','test':index,'args':original,'expected':expected,'actual':repr(actual)[:300]}
 return {'status':'passed','tests':len(task['cases'])}
try:
 result=main(json.load(sys.stdin))
except Exception as e:result={'status':'unverified','reason':'setup_'+type(e).__name__}
print(json.dumps(result,ensure_ascii=True))
'''


def container_main():
    from concurrent.futures import ThreadPoolExecutor
    tasks=json.load(sys.stdin)
    def run(task):
        try:
            p=subprocess.run([sys.executable,'-I','-c',WORKER],input=json.dumps(task),text=True,capture_output=True,timeout=3)
            result=json.loads(p.stdout) if p.returncode==0 else {'status':'unverified','reason':'worker_resource_exit'}
        except subprocess.TimeoutExpired:result={'status':'unverified','reason':'timeout'}
        except (ValueError,OSError):result={'status':'unverified','reason':'worker_protocol'}
        return dict(result,index=task['index'],kind=task['kind'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(run,tasks):
            print(json.dumps(result,ensure_ascii=True),flush=True)


def run_container(tasks):
    script=Path(__file__).resolve()
    command=['docker','run','-i','--rm','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--user','65534:65534',
             '--memory','512m','--memory-swap','512m','--cpus','2','--pids-limit','64',
             '--mount',f'type=bind,source={script},target=/work/runner.py,readonly',
             IMAGE,'python','-I','/work/runner.py','--container']
    p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    # communicate streams pipes without retaining temporary JSON files.
    output,errors=p.communicate(json.dumps(tasks),timeout=1800)
    if p.returncode:raise RuntimeError('Container failed: '+errors[-3000:])
    results=[json.loads(line) for line in output.splitlines() if line]
    assert sorted(r['index'] for r in results)==[t['index'] for t in tasks]
    return results


def self_test():
    refs=[
      ('Create a quick-sort algorithm in Python.','def f(a):\n return sorted(a)'),
      ('Sort an array in descending order.','def f(a):\n return sorted(a,reverse=True)'),
      ('Check if a string is a palindrome.','def f(s):\n return s==s[::-1]'),
      ('Check if an array of integers is a palindrome.','def f(s):\n return s==s[::-1]'),
      ('Compute the factorial of a number.','import math\ndef f(n):\n return math.factorial(n)'),
      ('Return the nth Fibonacci number.','def f(n):\n a,b=0,1\n for i in range(n):a,b=b,a+b\n return a'),
      ('Check if a number is prime.','def f(n):\n return n>=2 and all(n%d for d in range(2,int(n**0.5)+1))'),
      ('Check whether two strings are anagrams.','def f(a,b):\n return sorted(a)==sorted(b)'),
      ('Find the greatest common divisor of two numbers.','import math\ndef f(a,b):\n return math.gcd(a,b)'),
      ('Find the least common multiple of two numbers.','import math\ndef f(a,b):\n return math.lcm(a,b)'),
      ('Reverse a string.','def f(s):\n return s[::-1]'),
      ('Remove duplicate elements in a list.','def f(a):\n return list(dict.fromkeys(a))'),
      ('Remove duplicates from a string.','def f(a):\n return "".join(dict.fromkeys(a))'),
      ('Return the sum of all elements in a list.','def f(a):\n return sum(a)'),
      ('Find the maximum number in an array.','def f(a):\n return max(a)'),
      ('Count the number of unique characters in a string.','def f(s):\n return len(set(s))'),
      ('Remove vowels from a string.','def f(s):\n return "".join(c for c in s if c not in "aeiou")'),
      ('Count vowels in a string.','def f(s):\n return sum(c in "aeiou" for c in s)'),
      ('Remove all whitespace from a string.','def f(s):\n return "".join(c for c in s if not c.isspace())'),
      ('Convert a string to uppercase.','def f(s):\n return s.upper()'),
      ('Calculate the sum of digits of an integer.','def f(n):\n return sum(map(int,str(n)))'),
      ('Check if a year is a leap year.','def f(n):\n return n%4==0 and (n%100!=0 or n%400==0)'),
      ('Reverse an array in place.','def f(a):\n a.reverse()'),
      ('Print all elements of an array in reverse order.','def f(a):\n for x in a[::-1]:print(x)'),
      ('Print a string in reverse order.','def f(s):\n print(s[::-1])'),
      ('Find the maximum difference between two numbers in an array.','def f(a):\n return max(a)-min(a)'),
      ('Create a list of all prime numbers between 2 and 100.','def f(n):\n return [i for i in range(2,n+1) if all(i%d for d in range(2,int(i**0.5)+1))]'),
      ('Filter prime numbers from an array.','def f(a):\n return [i for i in a if i>=2 and all(i%d for d in range(2,int(i**0.5)+1))]'),
      ('Replace punctuation in a string with a space.','import string\ndef f(s):\n return "".join(" " if c in string.punctuation else c for c in s)'),
      ('Remove punctuation from a string.','import string\ndef f(s):\n return "".join(c for c in s if c not in string.punctuation)'),
      ('Reverse the order of the rows and columns in a matrix.','def f(m):\n return [r[::-1] for r in m[::-1]]'),
      ('Transpose a matrix.','def f(m):\n return list(zip(*m))'),
      ('Transpose a matrix.','def f(m):\n for row in zip(*m):print(list(row))'),
    ]
    mutants=[
      ('Create a quick-sort algorithm in Python.','def f(a):\n if not a:return []\n p=a[0]\n return f([x for x in a if x<p])+[p]+f([x for x in a if x>p])'),
      ('Check if a number is prime.','def f(n):\n return all(n%d for d in range(2,n))'),
      ('Find the maximum number in an array.','def f(a):\n m=0\n for x in a:m=max(m,x)\n return m'),
      ('Reverse an array in place.','def f(a):\n return a[::-1]'),
      ('Reverse a list without modifying the original list.','def f(a):\n a.reverse()\n return a'),
      ('Find the maximum difference between two numbers in an array.','def f(a):\n return max([0]+[a[i+1]-a[i] for i in range(len(a)-1)])'),
      ('Create a list of all prime numbers between 2 and 100.','def f(n):\n return [2]+[i for i in range(2,n+1) if all(i%d for d in range(2,int(i**0.5)+1))]'),
      ('Filter prime numbers from an array.','def f(a):\n return [i for i in a if all(i%d for d in range(2,i))]'),
      ('Replace punctuation in a string with a space.','import string\ndef f(string):\n return "".join(" " if c in string.punctuation else c for c in string)'),
      ('Reverse the order of the rows and columns in a matrix.','def f(m):\n return [list(r) for r in zip(*m)]'),
    ]
    tasks=[]
    for i,(instruction,code) in enumerate(refs+mutants):
        spec=plan(dict(instruction=instruction,input='',output=code))
        assert spec is not None,instruction
        tasks.append(dict(spec,index=i,code=code))
    results=run_container(tasks)
    assert all(r['status']=='passed' for r in results[:len(refs)]),results
    assert all(r['status']=='failed' for r in results[len(refs):]),results
    print('SELF TEST: '+str(len(refs))+' correct references and '+str(len(mutants))+' logic mutants verified in restricted Docker.',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--container',action='store_true');parser.add_argument('--plan-only',action='store_true');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.container:return container_main()
    if args.self_test:return self_test()
    before=SOURCE.read_bytes();rows=json.loads(before);tasks=[];quality={}
    for i,row in enumerate(rows):
        rejection=quality_rejection(row)
        if rejection:
            quality[i]=rejection
            continue
        spec=plan(row)
        if spec:tasks.append(dict(spec,index=i,code=row['output']))
    print(json.dumps({'input':len(rows),'testable':len(tasks),'quality_rejections':dict(Counter(quality.values())),'contracts':dict(Counter(t['kind'] for t in tasks))}),flush=True)
    if args.plan_only:return
    results=run_container(tasks)
    passed={r['index'] for r in results if r['status']=='passed'}
    failed={r['index'] for r in results if r['status']=='failed'}
    removed=failed|set(quality)
    kept=[row for i,row in enumerate(rows) if i not in removed]
    assert len(kept)+len(removed)==len(rows)
    assert passed.isdisjoint(failed)
    assert SOURCE.read_bytes()==before
    TARGET.write_text(json.dumps(kept,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert json.loads(TARGET.read_bytes())==kept
    status=Counter(r['status'] for r in results)
    print(json.dumps({'case':5,'source':len(rows),'kept':len(kept),'kept_test_passed':len(passed),'failed_removed':status['failed'],
        'quality_removed':len(quality),'quality_reasons':dict(Counter(quality.values())),
        'total_removed':len(removed),'unverified_kept':len(rows)-len(tasks)-len(quality)+status['unverified'],'total_tests_passed':sum(r.get('tests',0) for r in results),
        'reason_counts':dict(Counter(r.get('reason','passed') for r in results)),
        'contracts_passed':dict(Counter(r['kind'] for r in results if r['status']=='passed')),
        'seed':SEED,'container_image':IMAGE,'source_sha256':hashlib.sha256(before).hexdigest(),
        'output_sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),'output':str(TARGET)},ensure_ascii=False,indent=2),flush=True)
    failures=[r for r in results if r['status']=='failed']
    for r in failures:print(json.dumps(dict(r,instruction=rows[r['index']]['instruction']),ensure_ascii=False),flush=True)
    for r in results:
        if rows[r['index']]['instruction']=='Create a quick-sort algorithm in Python.':print('QUICKSORT_EXAMPLE',json.dumps(r,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
