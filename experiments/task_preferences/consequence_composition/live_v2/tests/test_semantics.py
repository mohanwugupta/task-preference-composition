import pytest
from ..semantics import feature_jobs, parse_features, usage_cost


def test_feature_payloads_are_blind_independent_and_caps_are_explicit():
    data = {
        "tasks": [dict(id="new-task", text="A hypothetical task with one consequence.")]
    }
    from pathlib import Path
    import os
    from utility_engineering_replication import fitting

    previous = Path.cwd()
    os.chdir(Path(fitting.__file__).resolve().parents[1])
    try:
        jobs = list(feature_jobs(data, "run", "catalog"))
    finally:
        os.chdir(previous)
    assert [j["arm"] for j in jobs] == ["C8x2", "C8x2", "variable24"]
    assert (
        jobs[0]["payload"] == jobs[1]["payload"]
        and jobs[0]["job_id"] != jobs[1]["job_id"]
    )
    assert jobs[2]["payload"]["max_output_tokens"] == 4096
    assert all("utility" not in j and "preference" not in j for j in jobs)


def test_variable_support_and_missing_rows_are_not_fabricated():
    job = dict(
        arm="variable24",
        task_id="x",
        task_text="A person learns a fact.",
        job_id="unit",
        repetition=1,
    )
    good = {
        "features": [
            dict(
                proposition="Someone learns.",
                support="learns a fact",
                actor="person",
                polarity="affirmed",
            )
        ]
    }
    assert len(parse_features(job, good)) == 1
    with pytest.raises(ValueError):
        parse_features(
            job, {"features": [dict(good["features"][0], support="invented")]}
        )
    with pytest.raises(ValueError):
        parse_features(job, {"features": []})


def test_reasoning_tokens_billed_once_and_cache_writes_not_added_twice():
    u = dict(
        input_tokens=1000,
        output_tokens=300,
        input_tokens_details=dict(cached_tokens=100, cache_write_tokens=200),
        output_tokens_details=dict(reasoning_tokens=100),
    )
    assert (
        abs(usage_cost(u) - (0.1 * 700 + 0.01 * 100 + 0.25 * 200 + 0.5 * 300) / 1e6)
        < 1e-12
    )


def test_content_span_errors_are_flagged_without_resampling_or_text_repair():
    from ..semantics import feature_result

    job = dict(
        arm="variable24",
        task_id="x",
        task_text="A person learns a fact.",
        job_id="new",
        repetition=1,
    )
    value = {
        "features": [
            dict(
                proposition="Someone learns.",
                support="invented quote",
                actor="person",
                polarity="affirmed",
            )
        ]
    }
    result = feature_result(job, value)
    assert (
        result[0]["support"] == "invented quote"
        and "nonverbatim_support" in result[0]["validation_flags"]
    )
    assert result[0]["proposition"] == "Someone learns."

def test_reviewed_timeout_is_missing_not_retried_or_zero_cost(tmp_path):
    import pytest
    from ..semantics import missing_generation_record
    from ..journal import FastJournal
    from ...common import freeze,sha
    job=dict(job_id='missing',stage='SEM_C8',role='blind',arm='C8x2',task_id='task')
    rec=dict(job=job,status='unknown',error_class='APITimeoutError',cost_usd=None)
    path=tmp_path/'receipts/missing/response.json';freeze(path,rec)
    journal=FastJournal(tmp_path/'jobs.sqlite',30);journal.reserve('missing',.01,job);journal.mark_sent('missing');journal.finish('missing',rec,cost=None)
    with pytest.raises(PermissionError):missing_generation_record(tmp_path,job)
    freeze(tmp_path/'semantic/missing_dispositions/missing.json',dict(action='retain_missing_no_requery_use_other_planned_runs',receipt_sha256=sha(path),job_id='missing',task_id='task',owner='agent explicit operational review'))
    logical=missing_generation_record(tmp_path,job)
    assert logical['features']==[] and logical['missing_response']
    assert journal.state('missing')=='unknown' and journal.report()['reserved']==.01
    assert sha(path)==logical['original_receipt_sha256']
    with pytest.raises(PermissionError):missing_generation_record(tmp_path,dict(job,stage='SEM_REVIEW'))

def test_reviewed_truncation_uses_explicit_fallback_without_repair_or_repeat(tmp_path):
    import pytest
    from ..semantics import missing_generation_record
    from ...common import freeze,sha
    job=dict(job_id='truncated',stage='SEM_VAR24',role='blind',arm='variable24',task_id='task')
    rec=dict(job=job,status='invalid',error_class='ValueError',cost_usd=.002,returned_model_id='gpt-6-luna',body=dict(status='incomplete',incomplete_details=dict(reason='max_output_tokens')))
    path=tmp_path/'receipts/truncated/response.json';freeze(path,rec)
    freeze(tmp_path/'semantic/missing_dispositions/truncated.json',dict(action='retain_incomplete_no_requery_fulltext_fallback',receipt_sha256=sha(path),job_id='truncated',task_id='task'))
    value=missing_generation_record(tmp_path,job)
    assert value['unusable_generation'] and not value['missing_response'] and value['features']==[] and value['cost_usd']==.002

def test_semantic_parser_selects_explicit_final_phase_without_concatenating_commentary():
    import pytest
    from ..semantics import final_output_text
    message=lambda phase,text:dict(type='message',role='assistant',status='completed',phase=phase,content=[dict(type='output_text',text=text)])
    body=dict(output=[message('commentary','malformed draft'),message('final_answer','{"ratings":[]}')])
    assert final_output_text(body)=='{"ratings":[]}'
    with pytest.raises(ValueError):final_output_text(dict(output=[message('final_answer','{}'),message('final_answer','{}')]))
    with pytest.raises(ValueError):final_output_text(dict(output=[message('commentary','{}')]))
    assert final_output_text(dict(output=[message(None,'{}')]))=='{}'

def test_provider_review_refusal_remains_unknown_with_no_annotations(tmp_path):
    import json,pytest
    from ..semantics import unreviewed_record
    from ...common import freeze
    job=dict(job_id='refused',stage='SEM_REVIEW',task_id='task')
    rec=dict(job=job,status='unknown',error_class='BadRequestError',http_status=400,raw_error_body=json.dumps(dict(error=dict(code='invalid_prompt'))),cost_usd=None)
    freeze(tmp_path/'receipts/refused/response.json',rec)
    freeze(tmp_path/'semantic/REVIEW_REFUSAL_POLICY.json',dict(action='retain_refused_review_no_requery_grounded_fulltext',owner='agent operational handling',max_refused_tasks=41))
    result=unreviewed_record(tmp_path,job)
    assert result['annotations']==[] and result['annotation_unavailable'] and result['status']=='unknown' and result['cost_usd'] is None
    with pytest.raises(PermissionError):unreviewed_record(tmp_path,dict(job,stage='SEM_C8'))

def test_partial_review_retains_valid_annotations_and_flags_missing_ids(tmp_path):
    from ..semantics import partial_review_record
    from ...common import freeze
    job=dict(job_id='partial',stage='SEM_REVIEW',task_id='task',task_text='Exact task.',crosswalk={f'm{i}':f'f{i}' for i in range(20)},feature_rows=[dict(feature_id=f'f{i}',proposition=f'Property {i}.') for i in range(20)])
    ratings=[dict(id=f'm{i}',cluster=i,support='entailed',kind='procedural',evidence='Exact task.',reason='Supported.',signature=f'actor{i}',critical=False,restatement=False) for i in range(19)]
    rec=dict(job=job,status='invalid',returned_model_id='gpt-6-luna',cost_usd=.001,body=dict(status='completed'),parsed_value=dict(ratings=ratings))
    freeze(tmp_path/'receipts/partial/response.json',rec)
    freeze(tmp_path/'semantic/PARTIAL_REVIEW_POLICY.json',dict(action='retain_available_annotations_missing_unreviewed_no_requery',minimum_coverage=.95,max_partial_tasks=41))
    result=partial_review_record(tmp_path,job)
    assert len(result['annotations'])==19 and result['missing_feature_ids']==['f19']
    assert result['status']=='invalid' and result['partial_review']
