import pytest
from ..audit import assert_chronology

def test_composed_receipts_cannot_predate_primary_or_secondary_seals():
    p='2026-12-02T01:00:00+00:00';s='2026-12-02T02:00:00+00:00'
    record=lambda role,stamp:dict(job=dict(stage='D',role=role),started_at=stamp)
    assert_chronology([record('train','2026-12-02T01:01:00+00:00'),record('heldout','2026-12-02T02:01:00+00:00')],p,s)
    with pytest.raises(AssertionError):assert_chronology([record('train','2026-12-02T00:59:00+00:00')],p,s)
    with pytest.raises(AssertionError):assert_chronology([record('heldout','2026-12-02T01:59:00+00:00')],p,s)
