"""Two-stage assessment; no claim of execution or automatic data deletion."""
from collections import Counter
import hashlib
import json
from . import PROMPT_VERSION
from .client import APIError
from .prompts import contract_messages, review_messages
from .schema import SchemaError, parse_object, contract, review


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_row(row):
    if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in ('instruction', 'input', 'output')):
        raise ValueError('Each record must contain string instruction/input/output fields')
    return {k: row[k] for k in ('instruction', 'input', 'output')}


class Judge:
    def __init__(self, config, client):
        self.config, self.client = config, client

    def assess(self, row):
        row = validate_row(row)
        result = {'status': 'review', 'completed': True, 'execution_verified': False,
                  'evidence_source': 'llm_static_review_only', 'contract': None,
                  'reviews': [], 'usage': {}, 'flags': []}
        if len(json.dumps(row, ensure_ascii=False)) > self.config.max_record_chars:
            result['flags'] = ['record_exceeds_context_limit_no_truncation']
            return result
        if not row['instruction'].strip() or not row['output'].strip():
            result['flags'] = ['empty_instruction_or_answer']
            return result
        usage = Counter()

        def ask(messages, validator):
            content, tokens = self.client.complete(messages)
            usage.update(tokens)
            return validator(parse_object(content))

        try:
            result['contract'] = ask(contract_messages(row), contract)
            for _ in range(self.config.review_passes):
                # Independent requests; previous verdicts are not shown.
                result['reviews'].append(ask(review_messages(row, result['contract']), lambda obj: review(obj, row)))
        except (APIError, SchemaError) as error:
            result['completed'] = False
            result['flags'] = ['api_or_schema_error', type(error).__name__]
            result['error'] = str(error)
            result['usage'] = dict(usage)
            return result
        result['usage'] = dict(usage)
        spec = result['contract']
        verdicts = {r['verdict'] for r in result['reviews']}
        if not spec['task_complete'] or spec['ambiguities'] or spec['task_type'] in ('other', 'unclear'):
            result['flags'].append('task_requires_review')
        elif verdicts == {'correct'}:
            result['status'] = 'likely_correct'
        elif verdicts == {'incorrect'}:
            result['status'] = 'suspected_error'
        else:
            result['flags'].append('judge_disagreement_or_uncertainty')
        # All statuses remain model judgments. Even suspected_error is not a
        # verified counterexample and never triggers a dataset mutation here.
        return result


def run_fingerprint(source_hash, config):
    return digest({'source_sha256': source_hash, 'config': config.fingerprint(), 'prompt_version': PROMPT_VERSION})
