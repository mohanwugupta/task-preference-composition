import json
import pytest
from pathlib import Path
from ..transport import dispatch, quote, observed, make_job, gate
from utility_engineering_replication.budget import Journal


def body(text="A", model="gpt-6-luna", reasoning=0):
    return dict(
        id="fake-response",
        model=model,
        choices=[dict(finish_reason="stop", message=dict(content=text, refusal=None))],
        usage=dict(
            prompt_tokens=100,
            completion_tokens=1,
            prompt_tokens_details=dict(cached_tokens=0),
            completion_tokens_details=dict(reasoning_tokens=reasoning),
        ),
    )


class Fake:
    def __init__(self, response=None, error=None):
        self.response = response or body()
        self.error = error
        self.calls = 0

    def send(self, payload, jobid):
        self.calls += 1
        if self.error:
            raise self.error
        return dict(
            body=self.response,
            raw_response_body=json.dumps(self.response),
            http_status=200,
            provider_request_id="fake-request",
        )


def job():
    return make_job(
        "test-run",
        "catalog-hash",
        dict(
            stage="A",
            kind="outcome",
            role="train",
            edge_stage_id="A_edge",
            i="a",
            j="b",
        ),
        {"a": "One outcome.", "b": "Another outcome."},
        -1,
        0,
    )


def test_receipt_strict_order_and_observed_accounting():
    r = observed(body(), job())
    assert r["choice"] == "b" and r["status"] == "valid" and r["cost_usd"] > 0
    assert observed(body("A and B"), job())["status"] == "invalid"
    assert observed(body(model="different"), job())["status"] == "identity_mismatch"
    assert observed(body(reasoning=1), job())["status"] == "unexpected_reasoning"


def test_at_most_once_and_unknown_liability(tmp_path):
    j = Journal(tmp_path / "jobs.sqlite", cap=30)
    api = Fake()
    r = dispatch(tmp_path, job(), j, api)
    assert r["status"] == "valid"
    assert dispatch(tmp_path, job(), j, api) == r and api.calls == 1
    other = make_job(
        "other",
        "catalog-hash",
        dict(
            stage="A", kind="outcome", role="train", edge_stage_id="other", i="a", j="b"
        ),
        {"a": "X", "b": "Y"},
        1,
        0,
    )
    bad = Fake(error=TimeoutError())
    with pytest.raises(RuntimeError):
        dispatch(tmp_path, other, j, bad)
    assert j.state(other["job_id"]) == "unknown" and j.report()["reserved"] > 0
    with pytest.raises(RuntimeError):
        dispatch(tmp_path, other, j, bad)
    assert bad.calls == 1


def test_stage_and_freeze_boundary_is_not_a_budget_override(tmp_path):
    with pytest.raises(PermissionError):
        gate(tmp_path, "A", "heldout")
    with pytest.raises(PermissionError):
        gate(tmp_path, "D", "train")
    with pytest.raises(PermissionError):
        gate(tmp_path, "D", "heldout")
    assert gate(tmp_path, "A", "train") is True


def test_quote_and_spend_guard(tmp_path):
    j = Journal(tmp_path / "jobs.sqlite", cap=1e-10)
    api = Fake()
    with pytest.raises(ValueError):
        dispatch(tmp_path, job(), j, api)
    assert api.calls == 0


def test_large_journal_preserves_totals_and_unknowns_on_resume(tmp_path):
    from ..journal import FastJournal

    p = tmp_path / "fast.sqlite"
    j = FastJournal(p, cap=30)
    j.reserve("one", 0.01, {"x": 1})
    j.mark_sent("one")
    j.finish("one", {"status": "valid"}, cost=0.002)
    j.reserve("two", 0.02, {"x": 2})
    j.mark_sent("two")
    j.finish("two", {"status": "unknown"}, cost=None)
    a = j.report()
    assert abs(a["settled"] - 0.002) < 1e-10 and abs(a["reserved"] - 0.02) < 1e-10
    b = FastJournal(p, cap=30).report()
    assert b == a
    with pytest.raises(ValueError):
        FastJournal(p, cap=31)


def test_direct_composition_dispatch_cannot_bypass_freeze(tmp_path):
    j = Journal(tmp_path / "jobs.sqlite", cap=30)
    api = Fake()
    request = job()
    request["stage"] = "D"
    with pytest.raises(PermissionError):
        dispatch(tmp_path, request, j, api)
    assert api.calls == 0


def test_unreported_large_prompt_write_liability_is_conservative():
    value = body()
    value["usage"]["prompt_tokens"] = 1500
    result = observed(value, job())
    assert result["cost_usd"] >= 1500 * 0.35 / 1e6
