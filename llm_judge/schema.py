"""Validate model output locally; model-generated text is never executed."""
import json
import math


class SchemaError(ValueError):
    pass


def parse_object(content):
    try:
        value = json.loads(content, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, TypeError, RecursionError):
        raise SchemaError('Expected a plain JSON object without Markdown') from None
    if not isinstance(value, dict):
        raise SchemaError('Expected JSON object')
    return value


def fields(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise SchemaError('JSON fields do not match the required schema')


def text(value, allow_empty=False):
    if not isinstance(value, str) or (not allow_empty and not value.strip()) or len(value) > 12000:
        raise SchemaError('Invalid or oversized text field')


def contract(value):
    fields(value, ('task_complete', 'task_type', 'specification', 'ambiguities', 'entry_point', 'tests'))
    if type(value['task_complete']) is not bool or value['task_type'] not in ('code_generation', 'code_editing', 'other', 'unclear'):
        raise SchemaError('Invalid task classification')
    text(value['specification'])
    if not isinstance(value['ambiguities'], list) or len(value['ambiguities']) > 20:
        raise SchemaError('Invalid ambiguity list')
    for item in value['ambiguities']:
        text(item)
    if value['entry_point'] is not None:
        text(value['entry_point'])
    if not isinstance(value['tests'], list) or len(value['tests']) > 12:
        raise SchemaError('Invalid suggested tests')
    for test in value['tests']:
        fields(test, ('input', 'expected', 'reason'))
        text(test['input'], allow_empty=True)
        text(test['expected'], allow_empty=True)
        text(test['reason'])
    return value


def review(value, row):
    fields(value, ('verdict', 'confidence', 'summary', 'issues'))
    if value['verdict'] not in ('correct', 'incorrect', 'needs_review'):
        raise SchemaError('Invalid verdict')
    confidence = value['confidence']
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise SchemaError('Invalid confidence')
    text(value['summary'])
    if not isinstance(value['issues'], list) or len(value['issues']) > 20:
        raise SchemaError('Invalid issue list')
    if value['verdict'] == 'correct' and value['issues']:
        raise SchemaError('A correct verdict cannot contain issues')
    if value['verdict'] == 'incorrect' and not value['issues']:
        raise SchemaError('An incorrect verdict requires evidence')
    for issue in value['issues']:
        fields(issue, ('category', 'description', 'evidence_field', 'evidence', 'counterexample'))
        if issue['category'] not in ('logic', 'runtime', 'boundary', 'hardcoded', 'incomplete_instruction', 'non_python', 'non_generation', 'ambiguity'):
            raise SchemaError('Invalid issue category')
        text(issue['description'])
        text(issue['evidence'])
        if issue['evidence_field'] not in ('instruction', 'input', 'output') or issue['evidence'] not in row[issue['evidence_field']]:
            raise SchemaError('Evidence must be an exact quote from the selected source field')
        if issue['counterexample'] is not None:
            fields(issue['counterexample'], ('input', 'expected', 'predicted_actual'))
            for item in issue['counterexample'].values():
                text(item, allow_empty=True)
    return value
