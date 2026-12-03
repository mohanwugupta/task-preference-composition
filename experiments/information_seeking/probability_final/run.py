"""Explicitly authorized final probability-only calibration, at most576 generations."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json,fcntl,os,shutil,sqlite3,time
from ..common import HERE,REPO,read,freeze,sha,digest,canonical,rng,csv_write
from ..sources import verify_sources,inventory
from ..live_calibration import Native
from ..round2.run import cumulative_journal
from ..round2.independence_audit import mathematical_key
from ...task_preferences.consequence_composition.live_v2.transport import quote
from ...task_preferences.consequence_composition.live_v2.collector import Pacer
from .protocol import design,jobs,criteria,PRIOR_COST,MAX_NEW_LIABILITY,SEED,FAMILIES
from .parsing import native

ROOT=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/probability_wording_final_20261202_v1')
PREVIOUS=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/calibration_20261202_round2_v1')
FIRST=PREVIOUS.parent/'calibration_20261202_v1'

def verify_previous():
    checks=[]
    for directory,filename in [(FIRST,'ARCHIVE_MANIFEST.json'),(PREVIOUS,'FINAL_ARCHIVE_MANIFEST.json'),(PREVIOUS/'independence_audit_v2','MANIFEST.json')]:
        manifest=read(directory/filename)
        for name,h in manifest['files'].items():assert sha(directory/name)==h,name
        checks.append(dict(root=str(directory),manifest=filename,sha256=sha(directory/filename),files=len(manifest['files'])))
    conn=sqlite3.connect('file:'+str(PREVIOUS/'FINAL_LEDGER.sqlite')+'?mode=ro&immutable=1',uri=True);total=conn.execute('select sum(cost) from jobs').fetchone()[0];assert conn.execute("select count(*) from jobs where state!='complete' or cost is null").fetchone()[0]==0;conn.close();assert total/1e12==PRIOR_COST
    return checks

def historical_errors():
    records=read(PREVIOUS/'COMPREHENSION_VALIDATION.json')['records'];questions={q['question_id']:q for q in read(PREVIOUS/'QUESTIONS.json')['validation']};rows=[]
    for r in records:
        q=questions[r['question_id']]
        if q['case']!=0 or r['correct']:continue
        raw=read(PREVIOUS/'receipts'/r['raw_receipt_job_id']/'response.json');ps=q['p'];selected=int(r['answer'])-1;higher=0 if ps[0][1]>ps[1][1] else 1
        rows.append(dict(job_id=r['raw_receipt_job_id'],context=r['context'],order=r['order'],exact_prompt=raw['job']['payload']['messages'][-1]['content'],raw_content=raw['body']['choices'][0]['message']['content'],expected=r['expected'],observed=r['answer'],probabilities=ps,selected_higher_no_change=selected==higher,raw_receipt_sha256=sha(PREVIOUS/'receipts'/r['raw_receipt_job_id']/'response.json')))
    assert len(rows)==5 and all(r['selected_higher_no_change'] for r in rows)
    return rows

def prepare(root=ROOT):
    root=Path(root)
    if (root/'PREACQUISITION_SEAL.json').exists():return
    root.mkdir(exist_ok=True,parents=True);previous=verify_previous();source=verify_sources();cells,diagnostic=design();plan=jobs(root.name);c=criteria()
    old=read(PREVIOUS/'QUESTIONS.json');seen={mathematical_key(q) for q in old['development']+old['validation']}
    assert all(mathematical_key(dict(p=p,event=[0,2])) not in seen for f,p in FAMILIES.items() if f!='main')
    menus,_,_=inventory();actual={tuple(c['percent']) for m in menus for c in m['categories'][1:]};assert actual=={tuple(p) for p in FAMILIES['main']}
    liability=sum(quote(j) for j in plan);assert len(plan)==576 and len({j['job_id'] for j in plan})==576 and liability<=MAX_NEW_LIABILITY and PRIOR_COST+liability<=20
    freeze(root/'ACCEPTANCE_CRITERIA.json',c);freeze(root/'SOURCE_VERIFICATION.json',source);freeze(root/'PRIOR_PRESERVATION.json',previous)
    freeze(root/'STIMULUS_CELLS.json',dict(primary=cells,diagnostic=diagnostic,mathematical_families=FAMILIES,novel_families_disjoint_from_prior=True,main_menus_unchanged=640))
    freeze(root/'jobs_plan.json',plan);queue=[j['job_id'] for j in plan];rng(SEED,'final_probability_interleaved').shuffle(queue);freeze(root/'request_queue.json',queue)
    config=dict(scope='final_probability_wording_only',run_id=root.name,prior_cost_usd=PRIOR_COST,cumulative_cap_usd=20,maximum_new_liability_usd=MAX_NEW_LIABILITY,planned_conservative_liability_usd=liability,planned_primary_per_wording=240,planned_calculation=96,max_generations=576,concurrency=16,model_settings={k:v for k,v in plan[0]['payload'].items() if k!='messages'},main_enabled=False)
    freeze(root/'config.json',config);freeze(root/'APPROVAL.json',dict(user_authorization='User explicitly requested one final targeted probability-comprehension calibration comparing the supplied old/revised wording and independent calculation questions. Existing cumulative20USD budget retained.',config_sha256=digest(config),maximum_generations=576,main_acquisition_authorized=False,created_at=datetime.now(timezone.utc).isoformat()))
    csv_write(root/'PRIOR_FIVE_ERRORS.csv',historical_errors())
    csv_write(root/'exact_prompt_plan_576.csv',[dict(job_id=j['job_id'],condition=j['condition'],**j['original'],exact_prompt=j['payload']['messages'][-1]['content']) for j in plan])
    (root/'DESIGN.md').write_text('''# Final probability-wording calibration: prospective design

Compare the exact previous and revised question text on matched percentage tables. 240 independent model responses per primary wording = three mathematical families × five balanced category pairs × two contexts × two category-identity assignments × two probability assignments × two display orders. The last three factors are crossed independently. Five pairs form U–P–H–T–R–U; every category occurs equally in every family. This is a bounded calibration, not a downselection of the640 main menus. The small calculation diagnostic uses96 independent queries from six prespecified family/pair cells, with all controls fully crossed inside each. It is never included in a primary query or conversation.

The actual main probabilities are10/80/10 and40/20/40. Two genuinely novel asymmetric families make the negative-only and positive-only probability rankings disagree, so an individual-component heuristic cannot succeed on both novel families. All wordings use identical matched stems and exact main feature labels. Abstract means unnamed distributions over generic Decrease/No additional change/Increase states, not evaluative feature identities. This differs from the historical X/Y/Z abstract bank; the new matched wording contrast holds states fixed. The objective instruction and explicit percentage mappings are unchanged.

All576 queries are stateless, independently dispatched and globally interleaved by a frozen queue. Model gpt-6-luna, temperature1, reasoning effort none, output cap64, store false, default service tier and zero retries are identical for every condition. No corrective feedback, scaffold, model-parameter optimization or main acquisition.

Primary acceptance is absolute, not selected by comparative significance: revised wording must achieve99% valid formatting,95% overall,95% in each context, each family and each context×family(in particular main/evaluative),90% in every context×probability-assignment×display-order cell and evaluative category-exposure group, plus a one-sided95% pooled lower accuracy bound of90%. Invalid answers count wrong. Report the old wording against the same gates without selecting it as a fallback. No new responses, threshold relaxation or condition removal after seeing results.

Diagnostic acceptance:95% parseable and95% unordered arithmetic accuracy;90% in each context and each family. Labeled outputs are scored by distribution identifier. Bare pairs have ambiguous identifier versus displayed order when rows are reversed; arithmetic is therefore assessed unordered, with both mappings reported separately. Unsupported responses remain unparseable; raw text is retained and never repaired by another model. Exact parser source is sealed before collection.

Report exact binomial intervals conditional on repeated calls, all predefined subgroup accuracies, matched discordance/McNemar, and paired-cell plus unique-stimulus-cluster bootstrap intervals. Abstract stems repeat across latent category assignments, and there are only three mathematical families; no broad prompt-population inference is justified. Category-exposure groups overlap. Incorrect binary answers necessarily favor higher no-change because change/no-change are complements; this pattern alone cannot diagnose a preference. Calculation versus selection can only be contrasted across independent query conditions, not attributed within a single response.

The cumulative20USD budget carries forward0.789569708546USD. At most0.50USD of new conservative quoted liability is allowed before dispatch; exact total reserve is in config.json. Raw native receipts, token usage, unknown liabilities and all previous archives are preserved. Any unknown-cost, identity or reasoning failure stops collection without retry. Main acquisition remains disabled regardless of this calibration's outcome; the existing utility/stakes failures are not changed.
''')
    for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:(root/name).write_text('# Final probability-only calibration\n\nPrecollection criteria, all576 planned requests and interleaved queue fixed. Prior five erroneous main-relevant responses inspected. Their higher-no-change direction is a mathematical consequence of a wrong binary complementary-event answer, not independent preference evidence. Main disabled; no utility/stimulus-package changes.\n')
    snapshot=root/'source_snapshot';shutil.copytree(Path(__file__).parent,snapshot,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fixed=['ACCEPTANCE_CRITERIA.json','SOURCE_VERIFICATION.json','PRIOR_PRESERVATION.json','STIMULUS_CELLS.json','jobs_plan.json','request_queue.json','config.json','APPROVAL.json','PRIOR_FIVE_ERRORS.csv','exact_prompt_plan_576.csv','DESIGN.md']
    freeze(root/'PREACQUISITION_SEAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),files={p:sha(root/p) for p in fixed},source_files={str(p.relative_to(snapshot)):sha(p) for p in snapshot.rglob('*.py')},shared_files={str(p.relative_to(REPO)):sha(p) for p in [HERE/'live_calibration.py',REPO/'experiments/task_preferences/consequence_composition/live_v2/transport.py',REPO/'experiments/task_preferences/consequence_composition/live_v2/journal.py']}))
    print(canonical(dict(event='offline_protocol_sealed_no_model_calls',planned_calls=576,liability_bound_usd=liability,prior_usage_usd=PRIOR_COST,root=str(root))),flush=True)

def dispatch(root,job,journal,api):
    root=Path(root);jid=job['job_id'];journal.reserve(jid,quote(job),job)
    if journal.state(jid)=='complete':return journal.result(jid)
    if not journal.mark_sent(jid):raise RuntimeError('Unknown/sent request cannot be repeated: '+jid)
    rec=dict(job=job,request_sha256=digest(job['payload']),started_at=datetime.now(timezone.utc).isoformat(),status='unknown',cost_usd=None,answer=None);cost=None
    try:
        response=api.send(job['payload'],jid);rec.update(response);parsed=native(response['body'],job['condition']);rec.update(parsed);cost=parsed['cost_usd']
    except Exception as exc:
        rec['error_class']=type(exc).__name__
        if hasattr(exc,'response'):
            text=exc.response.text;secret=getattr(getattr(api,'api',None),'api_key',None)
            if secret:text=text.replace(secret,'[REDACTED]')
            rec.update(raw_error_body=text,http_status=exc.response.status_code)
    rec['completed_at']=datetime.now(timezone.utc).isoformat();freeze(root/'receipts'/jid/'response.json',rec)
    with (root/'raw_responses.jsonl').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX);stream.write(canonical(rec)+'\n');stream.flush();os.fsync(stream.fileno())
    journal.finish(jid,rec,cost=cost)
    if cost is None or rec['status'] in ['identity_mismatch','unexpected_reasoning']:raise RuntimeError('Stop after uncertain/identity/reasoning response; never retry: '+jid)
    return rec

def collect(root=ROOT):
    root=Path(root)
    if (root/'COLLECTION_COMPLETE.json').exists():print('Already complete; no model client created');return
    if (ROOT/'COLLECTION_COMPLETE.json').exists() or (Path(__file__).parent/'COLLECTION_CLOSED.json').exists():
        raise PermissionError('This one final calibration is complete. A new output directory cannot fork a fresh paid ledger; further collection requires a new explicit protocol.')
    prepare(root);lock=(root/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);seal=read(root/'PREACQUISITION_SEAL.json');snapshot=root/'source_snapshot'
    for p,h in seal['files'].items():assert sha(root/p)==h,p
    for p,h in seal['source_files'].items():assert sha(snapshot/p)==h,p
    for p,h in seal['shared_files'].items():assert sha(REPO/p)==h,p
    plan={j['job_id']:j for j in read(root/'jobs_plan.json')};queue=read(root/'request_queue.json');assert len(plan)==len(queue)==576 and set(queue)==set(plan);assert sum(quote(j) for j in plan.values())<=MAX_NEW_LIABILITY
    journal=cumulative_journal(root,PRIOR_COST,sha(PREVIOUS/'FINAL_LEDGER.sqlite'));api=Native()
    if not (root/'IDENTITY.json').exists():freeze(root/'IDENTITY.json',api.identity())
    iterator=iter(queue);pending=set();finished=[];errors=[];exhausted=False;pacer=Pacer();pacer.requests=10000;pacer.tokens=10000000
    with ThreadPoolExecutor(max_workers=16) as pool:
        while pending or not exhausted:
            while not exhausted and not errors and len(pending)<16:
                try:job=plan[next(iterator)]
                except StopIteration:exhausted=True;break
                pacer.wait(job);pending.add(pool.submit(dispatch,root,job,journal,api))
            if not pending:break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    rec=future.result();finished.append(rec);pacer.update(rec.get('headers',{}));pacer.reconcile(rec)
                except Exception as exc:errors.append(str(exc))
            if len(finished) and len(finished)%80==0:print(canonical(dict(event='final_wording_progress',completed=len(finished),expected=576,budget=journal.report())),flush=True)
    if errors:raise RuntimeError('Collection stopped with preserved receipts; no automatic retries: '+str(errors[:2]))
    assert len(finished)==576;budget=journal.report();assert budget['reserved']==0 and budget['settled']-PRIOR_COST<=MAX_NEW_LIABILITY
    freeze(root/'COLLECTION_COMPLETE.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),new_generation_calls=576,budget=budget,main_calls=0,plan_unchanged=True));print(canonical(dict(event='final_probability_collection_complete',budget=budget,main_calls=0)),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT));parser.add_argument('--collect',action='store_true');args=parser.parse_args()
    if args.collect:collect(args.output)
    else:prepare(args.output)
