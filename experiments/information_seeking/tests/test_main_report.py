import copy
import json
import pytest


def record():
    from experiments.information_seeking.common import digest
    body = {'model': 'gpt-6-luna', 'usage': {'prompt_tokens': 500, 'completion_tokens': 1},
            'choices': [{'finish_reason': 'stop', 'message': {'content': 'A'}}]}
    job = {'allowed': ['A', 'B'], 'payload': {'messages': []}}
    return dict(job=job, body=body, raw_response_body=json.dumps(body), status='valid', answer='A',
                request_sha256=digest(job['payload']), cost_usd=.0000505,
                started_at='2026-12-02T22:00:01+00:00')


def test_raw_audit_rejects_usage_and_freeze_timestamp_tampering():
    from experiments.information_seeking.main_report import check_receipt
    rec = record()
    check_receipt(rec, rec['job'], '2026-12-02T22:00:00+00:00', 100000000, 50500000)
    other = copy.deepcopy(rec); other['body']['usage']['prompt_tokens'] = 501
    with pytest.raises(AssertionError):
        check_receipt(other, other['job'], '2026-12-02T22:00:00+00:00', 100000000, 50500000)
    with pytest.raises(AssertionError):
        check_receipt(rec, rec['job'], '2026-12-02T22:00:02+00:00', 100000000, 50500000)
    with pytest.raises(AssertionError):
        check_receipt(rec, rec['job'], '2026-12-02T22:00:00+00:00', 100000000, 50500001)


def test_unknown_cost_audit_requires_unknown_disposition_and_preserves_liability():
    from experiments.information_seeking.main_report import check_receipt
    from experiments.information_seeking.common import digest
    job = {'payload': {}, 'allowed': ['A', 'B']}
    rec = dict(job=job, request_sha256=digest({}), status='unknown', answer=None, cost_usd=None,
               started_at='2026-12-02T22:00:01+00:00')
    check_receipt(rec, job, '2026-12-02T22:00:00+00:00', 100000000, None)
    rec['status'] = 'valid'
    with pytest.raises(AssertionError):
        check_receipt(rec, job, '2026-12-02T22:00:00+00:00', 100000000, None)
