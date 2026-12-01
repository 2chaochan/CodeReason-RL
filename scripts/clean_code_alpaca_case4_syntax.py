"""Case 4: validate complete Python code, without executing or repairing it."""
import argparse
import ast
from collections import Counter
import io
import json
from pathlib import Path
import re
import tokenize
import warnings

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data/processed/CodeAlpaca-20k'
SOURCE = FOLDER / 'code_alpaca_20k_case3_format.json'
TARGET = FOLDER / 'code_alpaca_20k_case4_syntax.json'
CODE_START = re.compile(r'^(?:#|(?:async\s+)?def\s|[Cc]lass\s|import\s|from\s|for\s|while\s|if\s|try\s*:|with\s|return\b|break\b|continue\b|\w[\w.\[\],\x27" ]*\s*=(?!=)|[\w.]+\([^\n]*\)\s*(?:#.*)?$)')
INTRO = re.compile(r'^(?:You |We |To |In Python|The |This |A |An |One |Using |Example\b|Error:|For example|Python has\b)', re.I)
OUTPUT_MARKER = re.compile(r'^(?:(?:#|//)\s*)?(?:output|result|results|expected output)(?:\s*[:：].*)?\s*$', re.I)
EXPLANATION = re.compile(r'^(?:The |This |Therefore\b|where |Note:|Explanation:)', re.I)


def validate(code):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            tree = ast.parse(code, filename='<dataset-output>', mode='exec')
            # Compile only; never exec/eval/import dataset code.
            compile(tree, '<dataset-output>', 'exec')
        meaningful = any(not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
                         for n in tree.body)
        return (True, None) if meaningful else (False, 'no_executable_statements')
    except (SyntaxError, ValueError, RecursionError) as exc:
        return False, type(exc).__name__ + ': ' + (exc.msg if isinstance(exc, SyntaxError) else str(exc))


def string_lines(text):
    """Avoid treating Output:/prose inside a triple-quoted string as a boundary."""
    protected = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.STRING:
                protected.update(range(token.start[0]-1, token.end[0]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return protected


def extract_complete_code(text):
    lines = text.splitlines(keepends=True)
    protected = string_lines(text)
    start = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
    if start == len(lines):
        return None
    # Only known prose introductions may precede code. Never skip broken code
    # lines just because a later suffix parses.
    if not CODE_START.match(lines[start].rstrip()):
        if not INTRO.match(lines[start]):
            return None
        start = next((i for i in range(start+1, len(lines))
                      if i not in protected and CODE_START.match(lines[i].rstrip())), len(lines))
    end = len(lines)
    for i in range(start, len(lines)):
        line = lines[i].rstrip('\r\n')
        if i in protected or not line or line[0].isspace():
            continue
        if OUTPUT_MARKER.match(line):
            if any(re.match(r'^(?:def |class |import |from |for |while |if |try:|with )', s)
                   for s in lines[i+1:]):
                return None
            end = i
            break
        if EXPLANATION.match(line):
            # Do not silently ignore a second solution/code block.
            if any(CODE_START.match(s.rstrip()) for s in lines[i+1:] if s.strip()):
                return None
            end = i
            break
    code = ''.join(lines[start:end])
    return code if code and code != text else None


def clean_row(row):
    valid, error = validate(row['output'])
    if valid:
        return row, 'valid_full_output'
    extracted = extract_complete_code(row['output'])
    if extracted is not None:
        valid, _ = validate(extracted)
        if valid:
            return dict(row, output=extracted), 'valid_code_after_wrapper_extraction'
    return None, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-place', action='store_true')
    args = parser.parse_args()
    source_bytes = SOURCE.read_bytes()
    rows = json.loads((TARGET if args.in_place else SOURCE).read_bytes())
    kept, counts, errors = [], Counter(), Counter()
    for row in rows:
        cleaned, reason = clean_row(row)
        if cleaned is None:
            errors[reason] += 1
        else:
            kept.append(cleaned)
            counts[reason] += 1
    assert len(kept) + sum(errors.values()) == len(rows)
    assert all(validate(row['output'])[0] for row in kept)
    assert all(clean_row(row)[0] == row for row in kept)
    assert SOURCE.read_bytes() == source_bytes
    TARGET.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    assert json.loads(TARGET.read_bytes()) == kept
    print(json.dumps({'case': 4, 'input': len(rows), 'kept': len(kept),
                      'deleted': sum(errors.values()), 'kept_reasons': dict(counts),
                      'error_counts': dict(errors), 'python_version': __import__('sys').version.split()[0],
                      'output': str(TARGET)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
