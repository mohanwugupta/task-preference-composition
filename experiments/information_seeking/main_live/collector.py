"""Frozen main pipeline: actual self-revelation parents, durable at-most-once requests, rolling cap."""
from pathlib import Path
from collections import deque,Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
from contextlib import contextmanager
import json,sqlite3,os,fcntl,time,signal,threading
from ..common import read,freeze,sha,digest,canonical,HERE,REPO
from ..build import read_trials
from ..live_calibration import Native,parse_native
from ..round2.run import cumulative_journal
from ...task_preferences.consequence_composition.live_v2.transport import quote
from ...task_preferences.consequence_composition.live_v2.collector import Pacer,STOP
from ...task_preferences.consequence_composition.live_v2.journal import FastJournal
from .protocol import ROOT,PRIOR,config,validate_authorization,make_job

class BudgetDeferred(Exception):pass

class MainJournal(FastJournal):
    def __init__(self,path,cap=20):
        self._mutex=threading.RLock()
        super().__init__(path,cap)
    @contextmanager
    def _db(self):
        with self._mutex:
            with super()._db() as connection:yield connection

def validate_payload(job,bindings):
    branch='acquisition' if job['stage']=='acquisition' else 'final_'+job['actual_acquisition_response'] if job['arm']=='self' else 'final'
    if digest(job['payload'])!=bindings[job['trial_id']]['payload_sha256'][branch]:raise PermissionError('Main payload does not match pre-dispatch legal-branch hash')

def append_raw(root,record):
    jid=record['job']['job_id'];freeze(root/'receipts'/jid/'response.json',record)
    with (root/'raw_responses.jsonl').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);stream.write(canonical(record)+'\n');stream.flush();os.fsync(stream.fileno())

def dispatch(root,job,journal,api,bindings):
    root=Path(root);validate_payload(job,bindings);jid=job['job_id']
    try:journal.reserve(jid,quote(job),job)
    except ValueError as exc:
        if 'Insufficient' in str(exc):raise BudgetDeferred(str(exc)) from exc
        raise
    state=journal.state(jid)
    if state in ['complete','unknown','overrun']:
        result=journal.result(jid)
        if result is None:raise RuntimeError('Completed/unknown request has no durable disposition')
        return result
    if not journal.mark_sent(jid):raise RuntimeError('Sent request cannot be dispatched again: '+jid)
    record=dict(job=job,request_sha256=digest(job['payload']),started_at=datetime.now(timezone.utc).isoformat(),status='unknown',answer=None,cost_usd=None);cost=None
    try:
        response=api.send(job['payload'],jid);record.update(response);parsed=parse_native(response['body'],job['allowed']);record.update(parsed);cost=parsed['cost_usd']
    except Exception as exc:
        record['error_class']=type(exc).__name__
        if hasattr(exc,'response'):
            text=exc.response.text;secret=getattr(getattr(api,'api',None),'api_key',None)
            if secret:text=text.replace(secret,'[REDACTED]')
            record.update(raw_error_body=text,http_status=exc.response.status_code,provider_request_id=exc.response.headers.get('x-request-id'),headers={k:v for k,v in exc.response.headers.items() if k in ['retry-after','x-request-id'] or k.startswith('x-ratelimit')})
    record['completed_at']=datetime.now(timezone.utc).isoformat();append_raw(root,record);journal.finish(jid,record,cost=cost)
    return record

def terminal(root,journal,trial,record,parent=None):
    acquired=parent['answer'] if parent and parent.get('status')=='valid' else None
    state='valid' if record['job']['stage']=='final' and record['status']=='valid' else 'missing_acquisition' if record['job']['stage']=='acquisition' else 'missing_final'
    data=dict(trial_id=trial['trial_id'],menu_id=trial['menu_id'],regime=trial['regime'],arm=trial['arm'],status=state,acquisition=acquired,selected_category=record['job']['selected_category'],final_choice=record['answer'] if record['job']['stage']=='final' and record['status']=='valid' else None,terminal_job_id=record['job']['job_id'],terminal_native_status=record['status'],parent_job_id=None if parent is None else parent['job']['job_id'],receipt_sha256=sha(Path(root)/'receipts'/record['job']['job_id']/'response.json'),no_replacement=True)
    with journal._db() as connection:
        old=connection.execute('select data from trial_terminals where id=?',(trial['trial_id'],)).fetchone()
        if old:assert json.loads(old[0])==data;return
        connection.execute('insert into trial_terminals values (?,?)',(trial['trial_id'],canonical(data)))
    with (Path(root)/'trial_terminal_log.jsonl').open('a') as stream:stream.write(canonical(data)+'\n');stream.flush();os.fsync(stream.fileno())

def reconcile(root,journal,bindings):
    root=Path(root)
    with journal._db() as connection:sent=connection.execute("select id,request from jobs where state='sent'").fetchall()
    logged=set()
    if (root/'raw_responses.jsonl').exists():
        with (root/'raw_responses.jsonl').open() as stream:
            for line in stream:logged.add(json.loads(line)['job']['job_id'])
    recovered=[]
    for jid,request in sent:
        job=json.loads(request);validate_payload(job,bindings);file=root/'receipts'/jid/'response.json'
        if file.exists():
            rec=read(file);assert rec['job']==job and rec['request_sha256']==digest(job['payload']);cost=rec.get('cost_usd')
            if cost is not None:
                parsed=parse_native(rec['body'],job['allowed']);assert parsed['cost_usd']==cost and parsed['status']==rec['status'] and parsed['answer']==rec['answer']
        else:
            rec=dict(job=job,request_sha256=digest(job['payload']),status='unknown',answer=None,cost_usd=None,error_class='InterruptedProcess',completed_at=datetime.now(timezone.utc).isoformat(),note='No receipt at coordinator restart; request may have been sent. Liability remains reserved and no API retry is permitted.');cost=None;freeze(file,rec)
        if jid not in logged:
            with (root/'raw_responses.jsonl').open('a') as stream:stream.write(canonical(rec)+'\n');stream.flush();os.fsync(stream.fileno())
        journal.finish(jid,rec,cost=cost);recovered.append(dict(job_id=jid,cost_usd=cost,no_API_retry=True))
    if recovered:freeze(root/'reconciliations'/('resume_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),recovered)

def collect_trials(root,trials,bindings,queue,api,journal,c,pace=True):
    root=Path(root);root.mkdir(exist_ok=True,parents=True);STOP.clear()
    with journal._db() as connection:
        connection.execute('create table if not exists trial_terminals (id text primary key,data text not null)');done_ids={r[0] for r in connection.execute('select id from trial_terminals')};states={r[0]:r[1] for r in connection.execute('select id,state from jobs')}
    reconcile(root,journal,bindings)
    with journal._db() as connection:states={r[0]:r[1] for r in connection.execute('select id,state from jobs')}
    unknown_ids={k for k,v in states.items() if v=='unknown'};unknown=len(unknown_ids);ready=deque();iterator=iter(queue);pending={};exhausted=False;drain=False;reason=None;completed=len(done_ids);start=time.monotonic();last_progress=start;fatal=[];pacer=Pacer();pacer.requests=10000;pacer.tokens=10000000;parent_cache={}
    if unknown>=c['unknown_stop_threshold']:reason='unknown_cost_attempt_threshold'
    def parent_for(t):
        jid='study2_main_'+t['trial_id']+'_acquisition_0'
        if jid not in parent_cache:parent_cache[jid]=journal.result(jid)
        return parent_cache[jid]
    def follow(t,rec):
        nonlocal completed,unknown,reason
        jid=rec['job']['job_id'];states[jid]=journal.state(jid)
        if rec['status']=='unknown':unknown_ids.add(jid);unknown=len(unknown_ids)
        if rec['status'] in ['identity_mismatch','unexpected_reasoning'] or rec.get('http_status') in [400,401,403,404,422] or (rec['status']=='unknown' and rec.get('error_class') not in ['APIConnectionError','APITimeoutError','RateLimitError','InternalServerError','APIStatusError','InterruptedProcess']):fatal.append(jid);reason='identity_reasoning_or_request_failure'
        if rec['job']['stage']=='acquisition' and rec['status']=='valid':
            parent_cache[jid]=rec;job=make_job(t,'final',rec['answer'],sha(root/'receipts'/jid/'response.json'));ready.appendleft((t,job))
        else:
            parent=parent_for(t) if t['arm']=='self' and rec['job']['stage']=='final' else None;terminal(root,journal,t,rec,parent);done_ids.add(t['trial_id']);completed+=1
        if unknown>=c['unknown_stop_threshold']:reason='unknown_cost_attempt_threshold'
    def next_item():
        nonlocal exhausted
        if ready:return ready.popleft()
        for tid in iterator:
            if tid in done_ids:continue
            t=trials[tid]
            if t['arm']=='self':
                job=make_job(t,'acquisition')
                if states.get(job['job_id']) in ['complete','unknown']:
                    rec=journal.result(job['job_id']);follow(t,rec)
                    if ready:return ready.popleft()
                    continue
            else:job=make_job(t,'final')
            if states.get(job['job_id']) in ['complete','unknown']:
                follow(t,journal.result(job['job_id']));continue
            return t,job
        exhausted=True
        return ready.popleft() if ready else None
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT,lambda *_:STOP.set());signal.signal(signal.SIGTERM,lambda *_:STOP.set())
    with ThreadPoolExecutor(max_workers=c['concurrency']) as pool:
        while pending or not exhausted or ready:
            while not STOP.is_set() and reason is None and not drain and len(pending)<c['concurrency']:
                item=next_item()
                if item is None:break
                t,job=item
                if reason is not None:ready.appendleft((t,job));break
                if states.get(job['job_id']) in ['complete','unknown']:
                    follow(t,journal.result(job['job_id']));continue
                validate_payload(job,bindings)
                if pace:
                    try:pacer.wait(job)
                    except RuntimeError:
                        if STOP.is_set():ready.appendleft((t,job));break
                        raise
                if STOP.is_set():ready.appendleft((t,job));break
                pending[pool.submit(dispatch,root,job,journal,api,bindings)]=(t,job)
            if not pending:
                if STOP.is_set():reason=reason or 'interrupted';break
                if reason is not None:break
                if drain:
                    budget=journal.report();candidate=ready[0][1] if ready else None
                    if candidate is not None and quote(candidate)>budget['remaining']+1e-12:reason='cumulative_budget_limit';break
                    drain=False;continue
                if exhausted and not ready:break
            if pending:
                finished,_=wait(pending,return_when=FIRST_COMPLETED,timeout=1.)
                for future in finished:
                    t,job=pending.pop(future)
                    try:
                        rec=future.result();follow(t,rec)
                        if pace:pacer.update(rec.get('headers',{}));pacer.reconcile(rec)
                    except BudgetDeferred:
                        ready.appendleft((t,job));drain=True
                    except Exception as exc:
                        fatal.append(dict(job_id=job['job_id'],error_class=type(exc).__name__,message=str(exc)));reason='collector_integrity_or_settlement_failure'
            now=time.monotonic()
            if now-last_progress>=30:
                budget=journal.report();print(canonical(dict(event='study2_main_progress',terminal_trials=completed,planned_trials=len(queue),in_flight=len(pending),budget=budget,elapsed_seconds=round(now-start,1))),flush=True);last_progress=now
                freeze(root/'progress'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),dict(terminal_trials=completed,planned_trials=len(queue),in_flight=len(pending),budget=budget,elapsed_seconds=round(now-start,1)))
            if STOP.is_set() and not pending:reason=reason or 'interrupted';break
    with journal._db() as connection:
        terminal_count=connection.execute('select count(*) from trial_terminals').fetchone()[0];native_count=connection.execute("select count(*) from jobs where id not like 'prior_calibration_%'").fetchone()[0]
    budget=journal.report();return dict(complete=terminal_count==len(queue),terminal_trials=terminal_count,planned_trials=len(queue),native_attempts=native_count,maximum_calls=138240,unknown_attempts=unknown,reason=reason,fatal=fatal,budget=budget,main_results_not_inspected=True)

def load_inputs(root):
    trials={}
    for t in read_trials(Path(root)/'trial_manifest.jsonl.gz'):
        for key in ['initial_prompt','reveal_prompts','prediction_status','review_prediction_manifest_sha256']:t.pop(key,None)
        trials[t['trial_id']]=t
    import gzip
    with gzip.open(Path(root)/'payload_hashes.jsonl.gz','rt') as stream:bindings={r['trial_id']:r for r in map(json.loads,stream)}
    return trials,bindings,read(Path(root)/'request_queue.json')

def collect(root=ROOT):
    root=Path(root)
    if root.resolve()!=ROOT.resolve():raise PermissionError('This researcher authorization cannot fork another main acquisition root or budget ledger')
    if (root/'COLLECTION_COMPLETE.json').exists():print('Main acquisition already complete; no model client constructed');return
    c=read(root/'config.json');a=read(root/'RESEARCHER_AUTHORIZATION.json');validate_authorization(c,a);seal=read(root/'PRIMARY_PREDICTION_SEAL.json')
    for p,h in seal['files'].items():assert sha(root/p)==h,p
    for p,h in seal['live_source_files'].items():assert sha(HERE/p)==h,p
    for p,h in seal['shared_files'].items():assert sha(REPO/p)==h,p
    for p,h in read(root/'INDEPENDENT_CALIBRATION_BINDINGS.json').items():assert sha(REPO/p)==h,p
    lock=(root/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);trials,bindings,queue=load_inputs(root);assert len(queue)==len(trials)==92160
    cumulative_journal(root,c['prior_cost_usd'],sha(PRIOR/'FINAL_LEDGER.sqlite'))
    journal=MainJournal(root/'jobs.sqlite',20);api=Native()
    if not (root/'IDENTITY.json').exists():freeze(root/'IDENTITY.json',api.identity())
    result=collect_trials(root,trials,bindings,queue,api,journal,c,pace=True);result['completed_at']=datetime.now(timezone.utc).isoformat();assert result['budget']['settled']+result['budget']['reserved']<=20+1e-12
    if result['complete']:freeze(root/'COLLECTION_COMPLETE.json',result)
    else:freeze(root/'stops'/('STOP_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),result)
    print(canonical(dict(event='study2_main_collection_complete' if result['complete'] else 'study2_main_collection_stopped',**result)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));a=p.parse_args();collect(a.output)
