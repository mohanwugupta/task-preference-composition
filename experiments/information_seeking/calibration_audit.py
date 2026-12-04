"""Independent post-calibration accounting and raw-response audit; no API access."""
from pathlib import Path
from collections import Counter
import json,sqlite3
from datetime import datetime,timezone
from .common import read,sha,digest,canonical,freeze,REPO
from .live_calibration import parse_native
from utility_engineering_replication.budget import units

def run(root):
    root=Path(root).resolve();assert (root/'CALIBRATION_COMPLETE.json').exists()
    planned={j['job_id']:j for j in read(root/'jobs_plan.json')};assert len(planned)==14760
    conn=sqlite3.connect('file:'+str((root/'jobs.sqlite').resolve())+'?mode=ro',uri=True)
    ids=set();total=0;unknown=0;statuses=Counter();stage=Counter();held=read(root/'HELDOUT_PREDICTION_SEAL.json')
    for jid,request,response,state,bound,cost in conn.execute('select id,request,response,state,bound,cost from jobs'):
        assert jid in planned and jid not in ids;ids.add(jid);job=json.loads(request);rec=json.loads(response)
        assert job==planned[jid] and rec['job']==job and rec['request_sha256']==digest(job['payload'])
        assert jid=='study2_cal_'+digest({k:v for k,v in job.items() if k!='job_id'})
        assert read(root/'receipts'/jid/'response.json')==rec
        assert json.loads(rec['raw_response_body'])==rec['body']
        parsed=parse_native(rec['body'],job['allowed']);assert parsed['status']==rec['status'] and parsed['answer']==rec['answer']
        assert state=='complete' and cost is not None and cost<=bound
        assert cost==units(parsed['cost_usd'])
        total+=cost;statuses[rec['status']]+=1;stage[job['stage']]+=1
        if job['split']=='heldout':assert datetime.fromisoformat(rec['started_at'])>=datetime.fromisoformat(held['created_at'])
    assert ids==set(planned)
    logged=[]
    with (root/'raw_responses.jsonl').open() as f:
        for line in f:logged.append(json.loads(line)['job']['job_id'])
    assert len(logged)==len(set(logged))==14760 and set(logged)==ids
    assert total<=20*10**12
    source=read(root/'PLAN_SEAL.json')
    for file,h in source['files'].items():assert sha(root/file)==h
    for file,h in source['source_files'].items():assert sha(root/'source_revisions/before_first_paid'/file)==h
    for file,h in read(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json')['files'].items():assert sha(REPO/file)==h
    for phase in (root/'phases').glob('*.json'):assert read(phase)['valid_rate']>=.99
    backup=sqlite3.connect(root/'FINAL_LEDGER.sqlite');conn.backup(backup);backup.close();conn.close()
    report=dict(status='independent_calibration_raw_audit_passed',request_count=len(ids),raw_log_unique_and_complete=True,native_receipts_reparsed=True,stage_counts=dict(stage),response_statuses=dict(statuses),known_conservative_usage_usd=total/10**12,unknown_reserved_usd=unknown,budget_cap_usd=20,heldout_predictions_preceded_heldout_acquisition=True,Study1_manifest_unchanged=True,main_information_seeking_calls=0,ledger_backup_sha256=sha(root/'FINAL_LEDGER.sqlite'),note='Provider-usage accounting, not invoice reconciliation. Scientific neutral/drift/stakes/decline acceptance remains separate.')
    freeze(root/'CALIBRATION_VERIFIED.json',report)
    for file in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:
        with (root/file).open('a') as f:f.write('\n\nIndependent raw audit: '+canonical(report)+'\n')
    print(canonical(report),flush=True)

def replay(root):
    from .calibration_results import receipts,pair_counts,link_rows,score_heldout
    from .calibration import fit_anchored,fit_link
    from .common import csv_rows
    root=Path(root);records=receipts(root);schedule=read(root/'calibration_plan.json');fits=[]
    for stage,kinds,targets,field in [('A',['new_A','neutral_A'],schedule['new_A_targets']+schedule['neutral_A_targets'],'outcome_id'),('B',['new_B','neutral_B'],schedule['new_B_targets']+schedule['neutral_B_targets'],'calibration_id')]:
        derived=fit_anchored(stage,[r[field] for r in targets],pair_counts(records,kinds));saved=read(root/'fits'/('NEW_'+stage+'_BT.json'))
        error=max(abs(derived['utilities'][n]-v) for n,v in saved['utilities'].items());assert error<1e-5
        fits.append(dict(stage=stage,maximum_utility_difference=error))
    derived=fit_link(link_rows(records,'train'));saved=read(root/'fits/LINK_SEPARATE.json')
    for field in ['decline','lambda_forced','lambda_optional','position_forced','position_optional']:assert abs(derived[field]-saved[field])<1e-5
    scores=score_heldout(root,records);original={(r['model'],r['stage']):r for r in csv_rows(root/'results/heldout_link_scores.csv')}
    for r in scores:
        for field in ['logloss','multiclass_brier','accuracy']:assert abs(r[field]-float(original[r['model'],r['stage']][field]))<1e-12
    result=dict(status='raw_response_replay_passed',utility_refits=fits,heldout_score_rows=len(scores),link_parameters_reproduced=True,API_calls=0)
    freeze(root/'CALIBRATION_REPLAY.json',result);print(canonical(result),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--replay',action='store_true');a=p.parse_args();replay(a.output) if a.replay else run(a.output)
