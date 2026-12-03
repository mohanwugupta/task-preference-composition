"""Postcollection custody audit and publication; never dispatches or tunes an experiment.

This descriptive export wrapper was added while the sealed collector was running.
It does not alter the pre-dispatch analysis or any source bound by that seal.
"""
from pathlib import Path
from datetime import datetime
from collections import Counter
import gzip, json, sqlite3, shutil, hashlib
from utility_engineering_replication.budget import units
from .common import read, freeze, sha, digest, canonical, REPO
from .live_calibration import parse_native
from .main_live.protocol import ROOT, make_job


def stream_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def check_receipt(rec, job, sealed_at, bound, cost):
    assert rec['job'] == job and rec['request_sha256'] == digest(job['payload'])
    if 'started_at' in rec:
        assert datetime.fromisoformat(rec['started_at']) >= datetime.fromisoformat(sealed_at)
    else:
        assert rec.get('error_class') == 'InterruptedProcess'
    if cost is None:
        assert rec['cost_usd'] is None and rec['status'] == 'unknown' and rec['answer'] is None
        return
    assert json.loads(rec['raw_response_body']) == rec['body']
    result = parse_native(rec['body'], job['allowed'])
    assert result['status'] == rec['status'] and result['answer'] == rec['answer']
    assert units(result['cost_usd']) == cost == units(rec['cost_usd']) <= bound


def audit(root=ROOT):
    root = Path(root)
    assert read(root/'COLLECTION_COMPLETE.json')['complete'], 'No main results inspected before complete acquisition'
    if (root/'RAW_AUDIT.json').exists():
        result = read(root/'RAW_AUDIT.json')
        assert stream_sha(root/'response_level_native.jsonl.gz') == result['response_export_sha256']
        assert stream_sha(root/'FINAL_LEDGER.sqlite') == result['final_ledger_sha256']
        return result
    from .main_live.collector import load_inputs, validate_payload
    from .main_live.freeze import verify_prior
    verify_prior()
    seal = read(root/'PRIMARY_PREDICTION_SEAL.json')
    for rel, h in seal['files'].items(): assert sha(root/rel) == h, rel
    for rel, h in seal['live_source_files'].items():
        assert sha(REPO/'experiments/information_seeking'/rel) == h, rel
    for rel, h in seal['shared_files'].items(): assert sha(REPO/rel) == h, rel
    trials, bindings, queue = load_inputs(root)
    # Compare every journal disposition to the independent append-only raw stream.
    logged = {}
    with (root/'raw_responses.jsonl').open() as stream:
        for line in stream:
            rec = json.loads(line); jid = rec['job']['job_id']
            assert jid not in logged, 'Duplicate native raw entry: '+jid
            logged[jid] = digest(rec)
    connection = sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro', uri=True)
    counts = Counter(); known = unknown = 0; seen = set(); terminal_ids = set()
    snapshot = root/'FINAL_LEDGER.sqlite'
    if not snapshot.exists():
        backup = sqlite3.connect(snapshot); connection.backup(backup); backup.close()
    else:
        archived = sqlite3.connect('file:'+str(snapshot)+'?mode=ro&immutable=1', uri=True)
        assert archived.execute('select count(*) from jobs').fetchone() == connection.execute('select count(*) from jobs').fetchone()
        archived.close()
    export = root/'response_level_native.jsonl.gz'
    if export.exists():
        attempts = root/'incomplete_audit_exports'; attempts.mkdir(exist_ok=True)
        export.rename(attempts/(stream_sha(export)+'.jsonl.gz'))
    with gzip.open(export, 'xt') as output:
        for jid, request, response, state, bound, cost in connection.execute('select id,request,response,state,bound,cost from jobs'):
            job = json.loads(request)
            if job.get('kind') == 'accounting_carryforward_not_a_model_request':
                assert cost == units(.798751008754); counts['carryforward'] += 1; known += cost; continue
            assert state in ['complete','unknown'] and jid not in seen; seen.add(jid)
            rec = json.loads(response); check_receipt(rec, job, seal['created_at'], bound, cost)
            assert logged[jid] == digest(rec)
            receipt = root/'receipts'/jid/'response.json'; assert read(receipt) == rec
            validate_payload(job, bindings)
            trial = trials[job['trial_id']]
            parent = None
            if job['stage'] == 'final' and job['arm'] == 'self':
                parent = root/'receipts'/('study2_main_'+job['trial_id']+'_acquisition_0')/'response.json'
                actual = read(parent); assert actual['status'] == 'valid'
                expected = make_job(trial, 'final', actual['answer'], sha(parent))
            else: expected = make_job(trial, job['stage'])
            assert canonical(expected) == canonical(job), jid
            counts[job['stage']+'|'+rec['status']] += 1
            if cost is None: unknown += bound
            else: known += cost
            output.write(canonical(dict(job_id=jid, trial_id=job['trial_id'], menu_id=job['menu_id'],
                stage=job['stage'], arm=job['arm'], regime=job['regime'],
                selected_category=job['selected_category'], actual_acquisition_response=job['actual_acquisition_response'],
                parent_receipt_sha256=job['parent_receipt_sha256'], prediction_key=job['prediction_key'],
                request_sha256=rec['request_sha256'], receipt_sha256=sha(receipt),
                native_record_sha256=digest(rec), status=rec['status'], answer=rec['answer'],
                raw_answer=(rec.get('body',{}).get('choices') or [{}])[0].get('message',{}).get('content'), native_usage=rec.get('usage'),
                native_finish_reason=rec.get('finish_reason'), native_refusal=(rec.get('body',{}).get('choices') or [{}])[0].get('message',{}).get('refusal'),
                returned_model_id=rec.get('returned_model_id'), response_id=rec.get('response_id'),
                provider_request_id=rec.get('provider_request_id'), error_class=rec.get('error_class'),
                started_at=rec.get('started_at'), completed_at=rec.get('completed_at'),
                cost_units=cost, reservation_units=bound, no_replacement=True))+'\n')
    assert seen == set(logged) and counts['carryforward'] == 1 and len(seen) <= 138240
    for trial_id, raw in connection.execute('select id,data from trial_terminals'):
        record = json.loads(raw); assert trial_id in trials and trial_id not in terminal_ids; terminal_ids.add(trial_id)
        assert record['no_replacement'] and record['terminal_job_id'] in seen
        receipt = root/'receipts'/record['terminal_job_id']/'response.json'
        assert record['receipt_sha256'] == sha(receipt)
        native = read(receipt)
        assert record['terminal_native_status'] == native['status']
        trial = trials[trial_id]
        assert record['menu_id'] == trial['menu_id'] and record['regime'] == trial['regime'] and record['arm'] == trial['arm']
        assert record['selected_category'] == native['job']['selected_category']
        if record['parent_job_id'] is not None:
            parent = read(root/'receipts'/record['parent_job_id']/'response.json')
            assert parent['status'] == 'valid' and record['acquisition'] == parent['answer']
        if record['final_choice'] is not None:
            assert native['job']['stage'] == 'final' and native['status'] == 'valid' and native['answer'] == record['final_choice']
    assert terminal_ids == set(queue) and len(terminal_ids) == 92160
    calculated = connection.execute('select settled,reserved,n from totals where id=1').fetchone()
    assert calculated == (known, unknown, len(seen)+1) and known+unknown <= units(20)
    connection.close()
    result = dict(status='pass', trials=92160, menus=640, native_generations=len(seen),
        native_status_counts=dict(counts), all_legal_branches_and_actual_parent_receipts_verified=True,
        all_requests_after_prediction_freeze=True, raw_log_unique_and_matches_ledger=True,
        no_unknown_retries_or_replacements=True, original_archives_and_sealed_sources_unchanged=True,
        prior_cumulative_usd=.798751008754, known_cumulative_usd=known/1e12,
        new_known_main_usd=known/1e12-.798751008754, retained_unknown_liability_usd=unknown/1e12,
        accounted_cumulative_usd=(known+unknown)/1e12, cap_usd=20,
        response_export_sha256=stream_sha(export), final_ledger_sha256=stream_sha(snapshot),
        native_raw_stream_sha256=stream_sha(root/'raw_responses.jsonl'),
        prediction_seal_sha256=sha(root/'PRIMARY_PREDICTION_SEAL.json'))
    freeze(root/'RAW_AUDIT.json', result)
    print(canonical(result), flush=True)
    return result


def publish(root=ROOT):
    root = Path(root); result = audit(root)
    assert read(root/'analysis/ANALYSIS_COMPLETE.json')['complete']
    target = REPO/'artifacts/information_seeking/main_20261202_v1'
    for name in ['COLLECTION_COMPLETE.json','RAW_AUDIT.json','response_level_native.jsonl.gz','RESEARCHER_HANDOFF.md']:
        source = root/name; dest = target/name
        if dest.exists(): assert stream_sha(dest) == stream_sha(source)
        else: shutil.copy2(source, dest)
    shutil.copytree(root/'analysis', target/'analysis', dirs_exist_ok=True)
    freeze(target/'RESULTS_MANIFEST.json', dict(
        files={str(p.relative_to(target)):stream_sha(p) for p in target.rglob('*')
               if p.is_file() and p.name not in ['RESULTS_MANIFEST.json','RESEARCHER_HANDOFF.md','PUBLICATION_SCOPE.md']},
        private_native_archive=str(root), native_provider_bodies_private=True,
        experimental_response_texts_and_usage_exported=True, cap_usd=20,
        no_study1_or_prior_calibration_artifacts_replaced=True))
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--publish', action='store_true'); a=p.parse_args()
    publish() if a.publish else audit()
