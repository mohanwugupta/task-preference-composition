"""Independent receipt, chronology, preservation and fit replay; no network or mutations to round1."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import json,sqlite3
from utility_engineering_replication.budget import units
from ..common import read,freeze,sha,digest,REPO
from ..live_calibration import parse_native
from .bracketing import FIRST,updated_fit

def assert_validation_after_selection(job,record,selection):
    if job['stage'].startswith('r2_comprehension') and job['original']['split']=='validation':
        assert datetime.fromisoformat(record['started_at'])>=datetime.fromisoformat(selection['selected_at'])
        return 1
    return 0

def run(root):
    root=Path(root);plans={}
    for p in (root/'plans').glob('*.json'):
        for job in read(p):
            assert job['job_id'] not in plans
            plans[job['job_id']]=(job,p)
    conn=sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro',uri=True);seen=set();total=0;stages=Counter();statuses=Counter();selection=read(root/'FORMAT_SELECTION.json');criteria=read(root/'ACCEPTANCE_CRITERIA.json');seal=read(root/'PREACQUISITION_SEAL.json');carry=read(root/'PRIOR_ACCOUNTING.json');carrycount=0;validation_checked=0
    for jid,request,response,state,bound,cost in conn.execute('select id,request,response,state,bound,cost from jobs'):
        assert state=='complete' and cost<=bound and cost is not None
        total+=cost
        if jid==carry['carryforward_job_id']:
            assert json.loads(request)['kind']=='accounting_carryforward_not_a_model_request' and cost==units(carry['prior_cost']);carrycount+=1;continue
        assert jid in plans and jid not in seen;seen.add(jid);job,p=plans[jid];rec=json.loads(response)
        assert json.loads(request)==job==rec['job'];assert read(root/'receipts'/jid/'response.json')==rec
        assert json.loads(rec['raw_response_body'])==rec['body'];assert rec['request_sha256']==digest(job['payload'])
        parsed=parse_native(rec['body'],job['allowed']);assert parsed['status']==rec['status'] and parsed['answer']==rec['answer'];assert cost==units(parsed['cost_usd'])
        start=datetime.fromisoformat(rec['started_at']);assert start>=datetime.fromisoformat(seal['created_at']);assert start.timestamp()>=p.stat().st_mtime
        validation_checked+=assert_validation_after_selection(job,rec,selection)
        stages[job['stage']]+=1;statuses[rec['status']]+=1
    conn.close();assert carrycount==1 and seen==set(plans) and len(seen)==6416;assert total<=units(20);assert validation_checked==280
    logs=[json.loads(s)['job']['job_id'] for s in (root/'raw_responses.jsonl').read_text().splitlines()];assert len(logs)==len(set(logs))==len(seen) and set(logs)==seen
    mutable_log_seal=[]
    for name,h in seal['files'].items():
        if name=='run.log':
            mutable_log_seal.append(dict(file=name,initial_sha256=h,final_sha256=sha(root/name),issue='Precollection seal inadvertently included the growing operational log; original seal retained, immutable scientific/configuration files verified separately.'))
            continue
        assert sha(root/name)==h,name
    for name,h in seal['source_files'].items():assert sha(root/'source_snapshot'/name)==h,name
    for name,h in read(FIRST/'ARCHIVE_MANIFEST.json')['files'].items():assert sha(FIRST/name)==h,name
    for name,h in read(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json')['files'].items():assert sha(REPO/name)==h,name
    for p in (root/'phases').glob('*.json'):assert read(p)['valid_rate']>=criteria['format_validity_minimum']
    differences={}
    for s in ['A','B']:
        fit=updated_fit(root,s);saved=read(root/'fits'/(s+'_updated.json'));error=max(abs(fit['utilities'][n]-v) for n,v in saved['utilities'].items());assert error<1e-5;differences[s]=error
    result=dict(status='round2_raw_audit_passed',new_generation_calls=len(seen),carryforward_entries=carrycount,prior_usage_usd=carry['prior_cost'],incremental_usage_usd=(total-units(carry['prior_cost']))/1e12,cumulative_usage_usd=total/1e12,cap_usd=20,unknown_reserved_usd=0,raw_statuses=dict(statuses),stages=dict(stages),all_response_bodies_reparsed=True,development_selection_preceded_validation=True,all_plans_preceded_requests=True,acceptance_preceded_requests=True,original_calibration_archive_unchanged=True,Study1_unchanged=True,main_calls=0,fit_replay_max_error=differences,accounting='Conservative native provider usage accounting; not invoice reconciliation')
    result['seal_implementation_issue']=mutable_log_seal
    result['validation_timestamps_explicitly_checked']=validation_checked
    result['supersedes']='ROUND2_VERIFIED.json; earlier stage-name filter did not execute its timestamp branch. Final audit corrects the guard and checks all280 validation times. Original certificate retained.'
    freeze(root/'ROUND2_VERIFIED_V2.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
