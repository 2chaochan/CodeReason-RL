"""Case 2: retain code-writing/editing tasks; emit exactly one case JSON."""
import ast
from collections import Counter
import json
import re
import textwrap
import io
import tokenize

from clean_code_alpaca_python import OUT, fragments, write_json

SOURCE = OUT / 'code_alpaca_20k_python.json'  # Case 1
TARGET = OUT / 'code_alpaca_20k_case2_codegen.json'

OTHER_LANG = r'(?:Ruby|Scala|JavaScript|TypeScript|Java|C\+\+|C\#|PHP|Perl|Swift|Kotlin|Golang|Rust|Haskell|Lua|Bash|PowerShell|MATLAB|R|C)'
FOREIGN_TARGET = re.compile(r'\b(?:in|using)\s+' + OTHER_LANG + r'(?!\w)|\b' + OTHER_LANG + r'\s+(?:code|program|script|function|method|class|command|expression)\b|\b(?:shell|bash)\s+(?:command|script)\b|\b(?:MongoDB|Mongoose|SQL)\s+(?:query|statement)\b|\bquery\s+(?:in|using)\s+(?:MongoDB|Mongoose)\b', re.I)
PYTHON_TARGET = re.compile(r'\b(?:to|into|in|using)\s+(?:(?:a|an|the)\s+)?`?Python\b|\bPython\s+(?:code|function|program|script|class)\b', re.I)
FOREIGN_SYNTAX = re.compile(
    r'(?m)^\s*(?:import\s+(?:java|javax|scala)\.|(?:public|private|protected)\s+|'
    r'(?:var|let|const|int|float|double|String|string|char|boolean|bool|void)\s+\w+\s*[=(]|'
    r'function\s+\w+|func\s+\w+|class\s+\w+\s*\{|require\s|attr_(?:accessor|reader|writer)\b|'
    r'puts\s|echo\s|my\s+\$|\$\w+\s*=|console\.(?:log|error)|document\.(?:write|getElementById)|'
    r'\w+\s*<-|using\s+namespace|SELECT\s|CREATE\s+TABLE|INSERT\s+INTO)|'
    r'\b(?:System\.out\.|Math\.(?:sqrt|pow|floor|random)|JSON\.(?:parse|stringify))|'
    r'\bdef\s+\w+\s*\([^\n]*\)\s*:\s*(?:Int|String|Double|Boolean)\s*=|'
    r'\b\w+\.(?:each|map)\s+do\s*\||\belsif\s|=>|&&|\|\|')


def unquoted_code(text):
    """Mask string/comment contents so embedded SQL/HTML is not foreign code."""
    lines = [list(line) for line in text.splitlines(keepends=True)]
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type not in (tokenize.STRING, tokenize.COMMENT):
                continue
            (srow, scol), (erow, ecol) = token.start, token.end
            for r in range(srow-1, erow):
                if r >= len(lines):
                    break
                lo, hi = (scol if r == srow-1 else 0), (ecol if r == erow-1 else len(lines[r]))
                for c in range(lo, min(hi, len(lines[r]))):
                    if lines[r][c] not in '\r\n':
                        lines[r][c] = ' '
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return ''.join(''.join(line) for line in lines)


def language_rejection(row):
    instruction, output = row['instruction'], row['output']
    python_shell_wrapper = bool(re.search(r'\b(?:subprocess|os\.system|os\.popen)\b', instruction + output)
                                and re.search(r'^\s*(?:import\s+(?:subprocess|os)|from\s+(?:subprocess|os)\s+import)', output, re.M))
    python_database_wrapper = bool(re.search(r'\b(?:pymongo|motor)\b', instruction + output))
    if FOREIGN_TARGET.search(instruction) and not PYTHON_TARGET.search(instruction) and not python_shell_wrapper and not python_database_wrapper:
        return 'non_python_target_language'
    tags = re.findall(r'```([^\n`]*)\n', output)
    if any(re.fullmatch(r'(?:ruby|rb|scala|java|javascript|js|typescript|ts|cpp|c|c\+\+|c#|php|perl|swift|kotlin|rust|r|bash|sh|sql|html|css)', t.strip(), re.I) for t in tags):
        return 'non_python_code_fence'
    code = unquoted_code(output)
    if (re.search(r'\b(?:query|queries|querying)\b', instruction, re.I)
            and re.search(r'\b(?:MongoDB|Mongoose)\b', instruction, re.I)
            and not PYTHON_TARGET.search(instruction)
            and not re.search(r'\b(?:pymongo|motor)\b', instruction + output, re.I)):
        return 'non_python_database_query'
    if (re.search(r'\bquery\b', instruction, re.I)
            and re.search(r'\bdb\.\w+\.(?:find|distinct|aggregate|update|remove)\s*\(', code)
            and not re.search(r'\b(?:python|pymongo|motor)\b', instruction + output, re.I)):
        return 'non_python_database_query'
    if FOREIGN_SYNTAX.search(code) or re.search(r'^\s*#\s*include\s*[<"]|^#!.*(?:bash|/sh|ruby|perl)', output, re.M):
        return 'non_python_output_syntax'
    if re.search(r'\.\s*(?:splice|unshift|charAt|substring|toUpperCase|toLowerCase|indexOf|lastIndexOf|trim)\s*\(|\b(?:alert|RegExp)\s*\(', code):
        return 'javascript_api_in_output'
    if re.search(r'^\s*(?:printf|println)\s*\(', code, re.M) and not re.search(r'^\s*(?:def |from |import )', code, re.M):
        return 'non_python_print_api'
    # Ruby methods resemble Python def but close with end instead of colons.
    if re.search(r'^\s*end\s*$', code, re.M) and re.search(r'^\s*(?:def|class|if|for)\b[^\n]*[^:\s]\s*$', code, re.M):
        return 'ruby_or_pseudocode_blocks'
    if re.search(r'(?m)^\s*(?:BEGIN|END|ENDIF|ENDFOR)\s*$|^\s*for\s+\w+\s*(?:=|from)\s+.+\s+to\s+', code):
        return 'pseudocode_output'
    return None


def additional_task_rejection(row):
    task = row['instruction'].split('\n\n', 1)[0]
    # A task asking to inspect existing code remains comprehension even when its
    # answer repeats code. An explicit request to repair it remains generation.
    repair = bool(re.search(r'\b(?:debug|fix|correct|repair|rewrite|refactor|modify|edit|improve|optimi[sz]e|implement)\b', task, re.I))
    if re.search(r'\bpseudo[ -]?code\b', task, re.I):
        return 'pseudocode_task'
    if re.search(r'^\s*rank\b.{0,40}\bprogramming languages\b', task, re.I):
        return 'knowledge_ranking_task'
    if re.search(r'\b(?:add|insert|write|generate)\b.{0,25}\b(?:comments?|docstrings?|documentation)\b', task, re.I):
        return 'comment_or_documentation_task'
    if not repair and re.search(r'\b(?:explain|describe|summarize|understand)\b.{0,65}\b(?:code|function|snippet|program|line|does|prints?)\b|\b(?:code|function|program)\b.{0,45}\b(?:explain|describe)\b', task, re.I):
        return 'code_comprehension'
    if not repair and re.search(r'\bidentify\b.{0,40}\b(?:bugs?|errors?|mistakes?)\b', task, re.I):
        return 'code_comprehension'
    if not repair and re.search(r'\bhow (?:does|do)\b.{0,35}\b(?:this|following|given)\b.{0,20}\b(?:code|function|program)\b', task, re.I):
        return 'code_comprehension'
    if not repair and re.search(r'^(?:run|execute)\b.{0,30}\b(?:code|program|snippet|line of code)\b|^(?:trace|dry.run)\b|\b(?:determine|calculate|identify|find|give|state)\b.{0,25}\b(?:time complexity|space complexity|code complexity|complexity of|data types?)\b|^print the output of\b', task, re.I):
        return 'execution_or_analysis_task'
    if not repair and re.search(r'^\s*(?:identify|select|choose)\b.{0,45}\b(?:options?|statements? that|correct (?:answer|option)|code snippet from)\b', task, re.I):
        return 'selection_task'
    return None

PREDICTION = re.compile(
    r'\b(?:what|which|predict|determine|identify|calculate|find|give|show|write|explain)\b.{0,65}'
    r'\b(?:output|result)\b.{0,45}\b(?:following|given|this|above|below|code|program|snippet|function|expression|operation)\b|'
    r'\b(?:what|which)\b.{0,50}\b(?:code|program|function|snippet)\b.{0,30}\b(?:print|return|produce|output|display)\b|'
    r'^\s*(?:trace|dry.run)\b|^\s*how many times\b|\bwhat (?:will|would) (?:be|happen)\b', re.I)
KNOWLEDGE = re.compile(
    r'^\s*(?:explain|describe|discuss|summarize|classify|categorize|interpret|analy[sz]e|estimate|name|list the (?:advantages|disadvantages|features))\b|'
    r'^\s*(?:what|which|why|when|where)\b|'
    r'^\s*(?:identify|find)\b.{0,55}\b(?:errors?|bugs?|mistakes?|purpose|types?|complexity|erroneous|function calls|inefficient coding practices)\b|'
    r'^\s*identify\b.{0,35}\b(?:from the following|options)\b|'
    r'^\s*(?:read|look at)\b.{0,30}\bcode\b|'
    r'^\s*(?:suggest|provide)\b.{0,25}\b(?:input values|test inputs|test cases)\b', re.I)
GENERATE = re.compile(
    r'\b(?:write|create|generate|implement|construct|develop|build|code|program|define|complete|finish|fill|edit|modify|change|rewrite|refactor|optimi[sz]e|debug|fix|correct|repair|update|replace|add|remove|convert|translate|design|make|assign)\b', re.I)
CODE_NOUN = re.compile(r'\b(?:code|function|method|program|script|class|loop|comprehension|implementation|statement|lambda|expression|data structure|array|dictionary|list|tuple|set|variable|sequence)\b', re.I)
REPAIR = re.compile(r'\b(?:fix|correct|repair|debug|rewrite|refactor|modify|edit|optimi[sz]e|implement|write|generate|create)\b', re.I)
SYNTAX = re.compile(r'(?m)^\s*(?:def\s+\w+\s*\(|async\s+def\s|class\s+\w+.*:|from\s+\S+\s+import\s|import\s+\w+|(?:for|while|if|with|try)\b[^\n]*:|\w+(?:\[[^\n]+\])?\s*=(?!=)|return\s+|print\s*\()')


def code_evidence(output):
    """Reject ASTs consisting solely of names/constants (including a/bb/ccc)."""
    literal_assignment = False
    for snippet, location in fragments(output):
        try:
            tree = ast.parse(textwrap.dedent(snippet).strip())
        except (SyntaxError, ValueError, RecursionError):
            continue
        nodes = list(ast.walk(tree))
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                              ast.Import, ast.ImportFrom, ast.For, ast.While,
                              ast.If, ast.Try, ast.With, ast.Call, ast.Subscript,
                              ast.ListComp, ast.DictComp, ast.SetComp, ast.Lambda,
                              ast.IfExp, ast.AugAssign)) for n in nodes):
            return 'executable_code'
        if any(isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)) for n in nodes):
            # Expressions are code; use task intent below to distinguish answers.
            return 'expression'
        for n in nodes:
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                try:
                    ast.literal_eval(n.value)
                    literal_assignment = True
                except (ValueError, TypeError, SyntaxError):
                    return 'executable_code'
    if literal_assignment:
        return 'assignment'
    # Syntax errors are left to a later quality case.
    if SYNTAX.search(output):
        return 'code_fragment'
    return None


def classify_task(row):
    rejected = language_rejection(row) or additional_task_rejection(row)
    if rejected:
        return False, rejected
    instruction = row['instruction'].strip()
    # Inspect the task sentence, not example code embedded after it.
    task = instruction.split('\n\n', 1)[0]
    generation = bool(GENERATE.search(task))
    evidence = code_evidence(row['output'])
    explicit_generation = bool(re.search(r'\b(?:write|create|generate|construct|develop|build|implement|design)\s+(?:(?:a|an|the|some|new|basic|simple|Python|correct)\s+){0,4}(?:code|function|program|script|method|class|loop|logic)\b', task, re.I))
    snippet_request = bool(re.search(r'\b(?:shortest code|code (?:to|for)|syntax (?:to|for))\b', task, re.I))
    if (PREDICTION.search(task) and not explicit_generation and not snippet_request) or re.search(r'\bread\b.{0,40}\bcode\b.{0,30}\b(?:generate|give|find) the output\b', task, re.I):
        return False, 'output_prediction'
    # "What ...? Write code ..." is a joint generation task.
    practical = bool(re.search(r'^\s*(?:what (?:is the (?:pythonic way|correct syntax|shortest code)|command|code)|which (?:command|code))\b', task, re.I) and evidence)
    analysis_action = bool(re.match(r'^\s*analy[sz]e\b', task, re.I) and not re.search(r'\bcode\b|\bexplain\b|\bcomplexity\b', task, re.I) and evidence)
    if KNOWLEDGE.search(task) and not (REPAIR.search(task) and CODE_NOUN.search(task)) and not practical and not analysis_action:
        return False, 'understanding_or_knowledge'
    if not evidence:
        return False, 'no_code_supervision'
    if evidence == 'assignment' and not (generation and CODE_NOUN.search(task)):
        return False, 'result_only_assignment'
    if evidence == 'expression' and not generation:
        return False, 'result_only_expression'
    return True, 'code_generation_or_editing'


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-place', action='store_true', help='Refine the existing Case 2 JSON; otherwise rebuild from Case 1.')
    args = parser.parse_args()
    before = SOURCE.read_bytes()
    input_path = TARGET if args.in_place else SOURCE
    rows = json.loads(input_path.read_bytes())
    kept, counts = [], Counter()
    for row in rows:
        keep, reason = classify_task(row)
        counts[reason] += 1
        if keep:
            kept.append(row)
    write_json(TARGET, kept)
    assert SOURCE.read_bytes() == before
    assert json.loads(TARGET.read_text(encoding='utf-8')) == kept
    assert len(kept) + sum(v for k, v in counts.items() if k != 'code_generation_or_editing') == len(rows)
    print(json.dumps({'case': 2, 'input': len(rows), 'kept': len(kept),
                      'removed': len(rows)-len(kept), 'reasons': dict(counts),
                      'output': str(TARGET)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
