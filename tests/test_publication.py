from pathlib import Path
from unittest.mock import patch
from publication.core import verify_public,BASE
from publication.private_replay import numeric_equal


def test_public_aggregate_verification_without_network():
    with patch('socket.create_connection',side_effect=AssertionError('Public verification used network')):
        result=verify_public()
    assert result['status']=='pass'
    assert result['outcomes']==510
    assert result['raw_artifacts_included'] is False
    assert result['new_api_calls']==0


def test_no_raw_artifacts_or_credentials_in_public_tree():
    banned={'receipts','source_code','recovery_001','runtime_continuation_001'}
    for path in BASE.rglob('*'):
        if any(x in ('.git','__pycache__','.pytest_cache') for x in path.parts):continue
        assert not any(x in banned for x in path.relative_to(BASE).parts)
        assert path.suffix not in ('.sqlite','.sqlite3')
        assert path.name not in ('raw_responses.jsonl','ACCEPTED_SAMPLES.lock.json','USER_AUTHORIZATION_FULL.json','.env')


def test_numeric_portability_never_masks_material_changes():
    assert numeric_equal({'x':.5},{'x':.5+1e-10})
    assert not numeric_equal({'x':.5},{'x':.51})
    assert not numeric_equal({'n':440},{'n':441})
    assert not numeric_equal({'gate':True},{'gate':False})
