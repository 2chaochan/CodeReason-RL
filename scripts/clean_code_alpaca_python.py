"""Final deterministic Python language filter; never execute dataset code.

Run from repository root: python scripts/clean_code_alpaca_python.py
Original rows and order are preserved. Non-Python and uncertain rows are discarded.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import textwrap

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/raw/CodeAlpaca-20k/code_alpaca_20k.json'
OUT = ROOT / 'data/processed/CodeAlpaca-20k'
VERSION = 'python-language-final-v1'

FOREIGN = re.compile(
    r'\b(?:JavaScript|TypeScript|Java|SQL|HTML|CSS|Ruby|PHP|Swift|Kotlin|'
    r'Rust|Bash|Perl|MATLAB|Scala|Haskell|Lua|Dart|Objective-C|MySQL|PostgreSQL|'
    r'assembly|VB.NET|PowerShell)\b|\bC\+\+|\bC#|'
    r'\b(?:in|using|with) (?:the )?(?:C|R|Go|Golang)(?:\s|[.,;:]|$)|'
    r'\b(?:C|R|Go|Golang)\s+(?:program|code|script|function|language)\b', re.I)
PYTHON = re.compile(r'\bpython(?:\s*[23](?:\.\d+)?)?\b', re.I)
PY_SYNTAX = re.compile(
    r'^\s*(?:async\s+def\s+\w+|def\s+\w+\s*\(|class\s+\w+[^\n]*:|'
    r'from\s+[\w.]+\s+import\s|import\s+[\w.]+(?:\s+as\s+\w+)?\s*(?:#.*)?$|'
    r'(?:for|while|if|elif|with|except)\s+[^\n]+:\s*(?:#.*)?$|'
    r'try\s*:|print\s+[^\n(])', re.M)
FOREIGN_CODE = re.compile(
    r'^\s*(?:#include\s*[<\"]|using\s+(?:namespace\s+|System)|'
    r'package\s+[\w.]+;|(?:public|private|protected)\s+|'
    r'(?:const|let|var)\s+\w+\s*[=:]|function\s+\w+\s*\(|'
    r'console\.log\s*\(|System\.out\.|<\?php|'
    r'</?(?:html|div|body|head|script|style|p|table|form|h[1-6])\b|'
    r'(?:SELECT\b|CREATE\s+(?:TABLE|PROCEDURE)|INSERT\s+INTO|UPDATE\b[^\n]*\bSET|DELETE\s+FROM)|'
    r'(?:int|void|double|float|char|string|bool)\s+\w+\s*\(|'
    r'(?:echo|sudo|npm|apt-get)\s+)', re.M | re.I)
FENCES = re.compile(r'```([^\n`]*)\n(.*?)```', re.S)
FOREIGN_SHARED = re.compile(r'^\s*\w+\s*<-|^\s*(?:console\.(?:log|error)|document\.(?:write|getElementById)|System\.out\.print|(?:JSON|Math)\.\w+)\s*\(', re.M)


def classify(row):
    instruction, output = row['instruction'], row['output']
    fences = FENCES.findall(output)
    code = '\n\n'.join(body for _, body in fences) if fences else output
    tags = [tag.strip().lower() for tag, _ in fences if tag.strip()]
    foreign_tags = [t for t in tags if t not in ('python', 'python3', 'py', 'python2', 'text', 'plaintext', 'output')]
    py_prompt = bool(PYTHON.search(instruction))
    py_signal = bool(PY_SYNTAX.search(code))
    py_input = bool(PY_SYNTAX.search(row['input']))
    try:
        tree = ast.parse(code)
        # Bare constants, names and prose-like literals do not identify a language.
        meaningful = any(isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign,
            ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import,
            ast.ImportFrom, ast.For, ast.While, ast.If, ast.With, ast.Try,
            ast.Call, ast.ListComp, ast.DictComp, ast.SetComp)) for n in ast.walk(tree))
        parses = True
    except (SyntaxError, ValueError, RecursionError):
        meaningful, parses = False, False
    if foreign_tags:
        return 'excluded', 'non_python_or_mixed_code_fence', parses
    if FOREIGN_SHARED.search(code) and not py_signal and not py_prompt:
        return 'excluded', 'non_python_shared_syntax', parses
    # Parseable Python may legitimately contain SQL/HTML/JS strings.
    if FOREIGN_CODE.search(code) and not (parses and meaningful):
        return 'excluded', 'non_python_output_syntax', parses
    if FOREIGN.search(instruction) and not py_prompt and not py_signal:
        return 'excluded', 'non_python_instruction', parses
    if py_prompt:
        return 'kept', 'explicit_python_instruction', parses
    if any(t in ('python', 'python3', 'py', 'python2') for t in tags):
        return 'kept', 'python_code_fence', parses
    if py_signal:
        return 'kept', 'python_syntax_signal', parses
    if py_input:
        return 'kept', 'python_input_context', parses
    if parses and meaningful:
        return 'kept', 'python_ast_compatible', parses
    return 'review', 'language_uncertain', parses


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


ECOSYSTEM = re.compile(r'\b(?:numpy|pandas|django|flask|scrapy|scipy|matplotlib|nltk|openpyxl|xlsxwriter)\b|\bre\.(?:sub|match|search|findall)\b|\bnp\.array\b', re.I)
FOREIGN_MORE = re.compile(r'\b(?:jQuery|React|Angular|Vue|Cython|Node\.js)\b|\b(?:shell|bash)\s+(?:script|command)\b', re.I)
CODE_FOREIGN_MORE = re.compile(r'(?m)^\s*(?://|/\*|\$\(|func\s+\w+|class\s+\w+\s*\{|(?:if|for|while)\s*\([^\n]*\)\s*\{|switch\s*\(|import\s+java\.|(?:int|float|double|string|String|list)\s+\w+\s*=)|=>|&&|\|\||\b\w+\+\+|\$[a-zA-Z_]\w*\s*=')
PY_WORDING = re.compile(r'\b(?:in|using|with) Python\b|\bPython (?:function|code|program|dictionary|list|library|framework|interpreter)\b|\bpython\s+\w+\.py\b', re.I)
BUILTINS = {'print', 'len', 'range', 'enumerate', 'zip', 'sorted', 'reversed', 'list', 'dict', 'set', 'tuple', 'isinstance', 'issubclass', 'getattr', 'setattr', 'hasattr', 'ord', 'chr'}


def fragments(text):
    """Exact contiguous lines only; dedent for analysis, never alter saved rows."""
    yield text, 'whole'
    lines = text.splitlines()
    for start, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or len(stripped) > 1500:
            continue
        # Code starts, expressions, and blocks embedded in prose.
        if re.match(r'(?:>>>\s*)?(?:\w+[\w.\[\]"\x27,: ]*\s*=|def |class |from |import |print\(|\w+\[|\w+\(|return |for |if )', stripped):
            for end in range(start + 1, min(len(lines), start + 60) + 1):
                yield '\n'.join(lines[start:end]), f'lines:{start+1}-{end}'
    for match in re.finditer(r'`([^`\n]+)`', text):
        yield match.group(1), 'inline'


def ast_evidence(text):
    found, full_parse = [], False
    for code, location in fragments(text):
        code = textwrap.dedent(code).strip()
        if code.startswith('>>> '):
            code = code[4:]
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if location == 'whole':
            full_parse = True
        nodes = list(ast.walk(tree))
        features = set()
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.IfExp)):
                features.add(type(n).__name__)
            if isinstance(n, ast.Slice):
                features.add('slice')
            # "The elephant is walking" may parse as an identity comparison.
            # Identity alone therefore cannot establish Python evidence.
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BUILTINS:
                features.add('builtin:' + n.func.id)
            if isinstance(n, ast.Constant) and (n.value is None or isinstance(n.value, bool)):
                features.add('python_constant')
        meaningful = any(isinstance(n, (ast.Assign, ast.FunctionDef, ast.Call, ast.Subscript, ast.Compare, ast.Import, ast.ImportFrom)) for n in nodes)
        if features and meaningful:
            found.append({'location': location, 'features': sorted(features), 'snippet': code[:1200]})
        elif any(isinstance(n, ast.Assign) for n in nodes):
            # Assignment is only weak evidence unless supported elsewhere.
            found.append({'location': location, 'features': ['assignment_only'], 'snippet': code[:1200]})
    # Keep a compact, deterministic strongest example.
    strong = [e for e in found if e['features'] != ['assignment_only']]
    return full_parse, (strong or found)[:1], bool(strong)


def review(row):
    instruction, inp, output = (row[k] for k in ('instruction', 'input', 'output'))
    checks = {}
    for name, text in [('instruction', instruction), ('input', inp), ('output', output)]:
        parses, evidence, strong = ast_evidence(text)
        checks[name] = {'whole_ast_parses': parses, 'ast_evidence': evidence, 'strong_ast': strong}
    context = instruction + '\n' + inp
    ecosystem = bool(ECOSYSTEM.search(context))
    python_wording = bool(PY_WORDING.search(context))
    foreign_instruction = bool(FOREIGN.search(instruction) or FOREIGN_MORE.search(instruction))
    foreign_output = bool(FOREIGN_CODE.search(output) or FOREIGN_SHARED.search(output) or CODE_FOREIGN_MORE.search(output))
    checks['language'] = {'python_wording': python_wording, 'python_ecosystem_context': ecosystem,
                          'foreign_instruction': foreign_instruction, 'foreign_output': foreign_output}
    if foreign_output:
        return 'excluded', 'non_python_code_features', checks
    if foreign_instruction and not (python_wording or ecosystem):
        return 'excluded', 'non_python_task_context', checks
    if ecosystem or python_wording:
        return 'recovered', 'python_task_or_library_context', checks
    if checks['output']['strong_ast']:
        return 'recovered', 'python_ast_in_output_fragment', checks
    if checks['input']['strong_ast'] or checks['instruction']['strong_ast']:
        return 'recovered', 'python_ast_in_task_context', checks
    if PY_SYNTAX.search(instruction):
        return 'recovered', 'python_code_embedded_in_instruction', checks
    # A Python-specific explanation may have no code at all.
    if PY_WORDING.search(output) and not FOREIGN.search(output) and not re.search(r'programming languages|languages? (?:can|could)|imperative programming', instruction, re.I):
        return 'recovered', 'python_specific_explanation', checks
    # Valid embedded assignments plus a Python-specific string method.
    if checks['output']['ast_evidence'] and re.search(r'\.(?:rsplit|rpartition|casefold|isdecimal|isidentifier)\(', output):
        return 'recovered', 'python_string_method_in_fragment', checks
    return 'unresolved', 'insufficient_python_evidence', checks



def main():
    raw = SOURCE.read_bytes()
    rows = json.loads(raw)
    kept, counts = [], Counter()
    for row in rows:
        status, _, _ = classify(row)
        if status == 'review':
            status, _, _ = review(row)
            status = 'kept' if status == 'recovered' else 'discarded'
        if status == 'kept':
            kept.append(row)
        counts[status] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / 'code_alpaca_20k_python.json'
    write_json(final, kept)
    assert SOURCE.read_bytes() == raw
    assert json.loads(final.read_text(encoding='utf-8')) == kept
    print(json.dumps({'rule_version': VERSION, 'source_count': len(rows),
        'kept': len(kept), 'discarded': len(rows) - len(kept),
        'output': str(final.relative_to(ROOT)),
        'sha256': hashlib.sha256(final.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
