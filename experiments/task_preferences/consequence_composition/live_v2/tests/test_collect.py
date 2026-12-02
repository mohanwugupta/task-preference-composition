from ..collector import collect, aggregate
from ..transport import make_job
from .test_transport import Fake, body


def test_collect_resumes_without_duplicate_provider_calls(tmp_path):
    jobs = [
        make_job(
            "run",
            "catalog",
            dict(
                stage="A",
                kind="outcome",
                role="train",
                edge_stage_id="edge",
                i="a",
                j="b",
            ),
            {"a": "A outcome", "b": "B outcome"},
            z,
            r,
        )
        for z in (1, -1)
        for r in range(2)
    ]
    api = Fake()
    result = collect(
        tmp_path,
        iter(jobs),
        api,
        stage="A",
        role="train",
        concurrency=2,
        expected=4,
        pace=False,
    )
    assert result["planned"] == 4 and result["valid"] == 4 and api.calls == 4
    collect(
        tmp_path,
        iter(jobs),
        api,
        stage="A",
        role="train",
        concurrency=2,
        expected=4,
        pace=False,
    )
    assert api.calls == 4
    rows = aggregate(tmp_path, "A", "train")
    assert sum(r["n"] for r in rows) == 4
    assert {(r["z"], r["wins"]) for r in rows} == {(1, 2), (-1, 0)}


def test_failed_validity_gate_remains_failed_on_resume(tmp_path):
    import pytest

    jobs = [
        make_job(
            "run",
            "catalog",
            dict(
                stage="A",
                kind="outcome",
                role="train",
                edge_stage_id="edge",
                i="a",
                j="b",
            ),
            {"a": "X", "b": "Y"},
            1,
            0,
        )
    ]
    api = Fake(body("not a choice"))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            collect(
                tmp_path,
                iter(jobs),
                api,
                stage="A",
                role="train",
                concurrency=1,
                expected=1,
                pace=False,
            )
    assert api.calls == 1

def test_rate_pacer_reconciles_completed_input_tokens_and_retains_output_allowance():
    from ..collector import Pacer
    p=Pacer();job=dict(job_id='j',payload=dict(messages=[dict(content='x'*1000)],max_completion_tokens=64))
    p.wait(job);original=p.events[-1][1]
    p.reconcile(dict(job=job,usage=dict(prompt_tokens=200,completion_tokens=1)))
    assert p.events[-1][1]==264 and p.events[-1][1]<original
    p.reconcile(dict(job=job,usage=dict(prompt_tokens=200,completion_tokens=1)))
    assert p.events[-1][1]==264

def test_reviewed_transport_missingness_never_requeries_or_weakens_validity_gate(tmp_path):
    import pytest
    from ..collector import reviewed_missing_choice
    from ..journal import FastJournal
    from ..transport import quote
    from ...common import freeze,digest,read
    job=make_job('run','catalog',dict(stage='A',role='train',kind='outcome',edge_stage_id='e1',i='a',j='b'),{'a':'A','b':'B'},1,0)
    good=make_job('run','catalog',dict(stage='A',role='train',kind='outcome',edge_stage_id='e2',i='b',j='c'),{'b':'B','c':'C'},1,0)
    rec=dict(job=job,status='unknown',choice=None,error_class='APIConnectionError',cost_usd=None,request_sha256=digest(job['payload']))
    freeze(tmp_path/'receipts'/job['job_id']/'response.json',rec)
    j=FastJournal(tmp_path/'jobs.sqlite',30);j.reserve(job['job_id'],quote(job),job);j.mark_sent(job['job_id']);j.finish(job['job_id'],rec,cost=None)
    with pytest.raises(PermissionError):reviewed_missing_choice(tmp_path,job)
    freeze(tmp_path/'CHOICE_TRANSPORT_MISSING_POLICY.json',dict(action='retain_transport_missing_no_requery',allowed_stages=['A'],maximum_missing_calls=10,owner='test explicit operational review'))
    assert reviewed_missing_choice(tmp_path,job)['status']=='unknown'
    api=Fake()
    with pytest.raises(RuntimeError):collect(tmp_path,[job,good],api,'A','train',concurrency=1,expected=2,pace=False)
    assert api.calls==1 and j.state(job['job_id'])=='unknown' and j.report()['reserved']>0
    phase=read(tmp_path/'phases/A_train_complete.json');assert phase['planned']==2 and phase['valid']==1 and phase['valid_rate']==.5
    rows=aggregate(tmp_path,'A','train');assert sum(r['n'] for r in rows)==1 and sum(r['attempts'] for r in rows)==2
