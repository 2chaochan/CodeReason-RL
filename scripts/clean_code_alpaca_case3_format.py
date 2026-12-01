"""Case 3: format normalization, preserving code indentation and row order.

Run normally to build from Case 2, or --in-place to refine the same Case 3 JSON.
No dataset code is executed and no intermediate datasets/reports are written.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data/processed/CodeAlpaca-20k'
SOURCE = FOLDER / 'code_alpaca_20k_case2_codegen.json'
TARGET = FOLDER / 'code_alpaca_20k_case3_format.json'
FIELDS = ('instruction', 'input', 'output')
NO_INPUT = re.compile(r'(?:<\s*no\s*input\s*>|no\s+input[.!]?)', re.I)
# Only paired empty/Python fences; other tags or unmatched fences are left intact.
BLOCK = re.compile(
    r'^ {0,3}(?P<marker>`{3,}|~{3,})[ \t]*(?:python(?:[23])?|py)?[ \t]*\n'
    r'(?P<body>.*?)^ {0,3}(?P=marker)[ \t]*(?:\n|$)', re.M | re.S | re.I)
INLINE = re.compile(r'```([^`\n]+)```')


def normalize_newlines(text):
    return text.replace('\r\n', '\n').replace('\r', '\n')


def clean_field(text):
    text = normalize_newlines(text)
    # Reinsert only the exact body; never strip/dedent code or replace tabs.
    # Preserve surrounding context if a code block is embedded in prose.
    text, blocks = BLOCK.subn(lambda match: match['body'], text)
    text, inline = INLINE.subn(lambda match: match[1], text)
    return text, blocks + inline


def clean_row(row):
    if not isinstance(row, dict) or set(row) != set(FIELDS):
        raise ValueError('Expected exactly instruction/input/output fields')
    if any(not isinstance(row[key], str) for key in FIELDS):
        raise ValueError('All fields must be strings')
    cleaned, counts = {}, Counter()
    for key in FIELDS:
        original = row[key]
        value, fences = clean_field(original)
        if '\r' in original:
            counts['newline_fields_normalized'] += 1
        counts['fences_removed'] += fences
        if key == 'input' and NO_INPUT.fullmatch(value.strip()):
            value = ''
            counts['input_placeholders_cleared'] += 1
        cleaned[key] = value
        if value != original:
            counts[key + '_fields_changed'] += 1
    if not cleaned['output'].strip():
        counts['empty_outputs_deleted'] += 1
        return None, counts
    if cleaned != row:
        counts['rows_changed'] += 1
    return cleaned, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-place', action='store_true')
    args = parser.parse_args()
    before = SOURCE.read_bytes()
    rows = json.loads((TARGET if args.in_place else SOURCE).read_bytes())
    kept, counts = [], Counter()
    for row in rows:
        cleaned, stats = clean_row(row)
        counts.update(stats)
        if cleaned is not None:
            kept.append(cleaned)
    assert len(kept) + counts['empty_outputs_deleted'] == len(rows)
    assert SOURCE.read_bytes() == before
    # Ensure cleaning is idempotent before writing the only Case 3 artifact.
    assert all(clean_row(row)[0] == row for row in kept)
    TARGET.write_text(json.dumps(kept, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    assert json.loads(TARGET.read_bytes()) == kept
    print(json.dumps({'case': 3, 'input_rows': len(rows), 'output_rows': len(kept),
                      'changes': dict(counts), 'output': str(TARGET),
                      'sha256': hashlib.sha256(TARGET.read_bytes()).hexdigest()},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
