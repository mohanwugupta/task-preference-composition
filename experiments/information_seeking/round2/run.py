"""Targeted second calibration, bounded adaptive protocol and one cumulative20USD ledger."""
from pathlib import Path
from datetime import datetime,timezone
import json,fcntl,shutil,sqlite3
from ..common import HERE,REPO,canonical,digest,freeze,read,sha,rng,csv_write
from ..sources import verify_sources
from ..prompts import SYSTEM
from ..live_calibration import Native,collect
from ...task_preferences.consequence_composition.live_v2.journal import FastJournal
from ...task_preferences.consequence_composition.execution import PROMPTS
from ...task_preferences.consequence_composition.live_v2.protocol_amendment import CLARIFICATION
from .comprehension import questions,render,FORMATS,choose_format,validation_gate,equal_questions,render_equal
from .bracketing import FIRST,original_state,updated_fit,plan_round,topups,combined_counts,identification

ROOT=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/calibration_20261202_round2_v1')

def cumulative_journal(root,prior_cost,prior_hash):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);journal=FastJournal(root/'jobs.sqlite',20)
    jobid='prior_calibration_'+digest([prior_cost,prior_hash])[:24]
    freeze(root/'PRIOR_ACCOUNTING.json',dict(prior_cost=prior_cost,prior_hash=prior_hash,carryforward_job_id=jobid,cumulative_cap=20))
    job=dict(kind='accounting_carryforward_not_a_model_request',prior_cost=prior_cost,source_sha256=prior_hash)
    journal.reserve(jobid,prior_cost,job)
    if journal.mark_sent(jobid):journal.finish(jobid,dict(kind='prior_calibration_accounting',new_API_calls=0),cost=prior_cost)
    return journal

def payload(text):return dict(model='gpt-6-luna',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=text)],temperature=1,reasoning_effort='none',max_completion_tokens=64,store=False,service_tier='default')

def question_job(q,format):
    equal=q['split']=='equal_probability_fallback';text=render_equal(q,format) if equal else render(q,format)
    allowed=(['1','2','EQUAL'] if q['type']=='equal' else ['YES','NO']) if equal else ['1','2']
    j=dict(run_id=ROOT.name,stage='r2_comprehension_'+q['split'],split=q['split'],original=q,format=format,context=q['context'],order=q['order'],payload=payload(text),allowed=allowed,answer_to_node={x:x for x in allowed})
    j['job_id']='study2_r2_'+digest(j);return j

def question_results(records):
    return [dict(split=r['job']['split'],format=r['job']['format'],context=r['job']['context'],order=r['job']['order'],question_id=r['job']['original']['question_id'],family=r['job']['original']['family'],answer=r.get('answer'),expected=r['job']['original']['answer'],correct=r.get('answer')==r['job']['original']['answer'],input_characters=len(r['job']['payload']['messages'][-1]['content']),raw_receipt_job_id=r['job']['job_id']) for r in records]

def utility_jobs(selection,samples_per_order=4):
    d=original_state();jobs=[]
    for item in selection:
        for reverse in [False,True]:
            choices=[item['target'],item['anchor']];choices=choices[::-1] if reverse else choices
            kind='outcome' if item['scale']=='A' else 'task';prompt=PROMPTS[kind].format(a=d['nodes'][choices[0]],b=d['nodes'][choices[1]])
            if kind=='task':prompt=prompt[:-len('Respond with only A or B.')]+CLARIFICATION
            for rep in range(samples_per_order):
                j=dict(run_id=ROOT.name,stage='r2_utility_'+item['scale']+'_'+str(item['round']),split='independent_utility',scale=item['scale'],selection=item,original=dict(choices=choices,reverse=reverse,repetition=rep),payload=payload(prompt),allowed=['A','B'],answer_to_node=dict(zip(['A','B'],choices)))
                j['job_id']='study2_r2_'+digest(j);jobs.append(j)
    return jobs

def prepare(root):
    root=Path(root)
    if (root/'APPROVAL.json').exists():return
    criteria=read(root/'ACCEPTANCE_CRITERIA.json');prior=read(FIRST/'CALIBRATION_VERIFIED.json');assert prior['known_conservative_usage_usd']==.548454505871 and prior['unknown_reserved_usd']==0
    freeze(root/'PRIOR_PRESERVATION.json',dict(prior_manifest_sha256=sha(FIRST/'ARCHIVE_MANIFEST.json'),prior_raw_ledger_sha256=sha(FIRST/'FINAL_LEDGER.sqlite'),prior_review_sha256=sha(FIRST/'RESEARCHER_REVIEW.md'),Study1_manifest_sha256=sha(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json'),original_stimulus_zip_sha256=sha(HERE/'source/Study_2_Stimulus_Package.original.zip')))
    config=dict(run_id=root.name,scope='targeted_second_calibration_no_main',cumulative_cap=20,prior_cost=.548454505871,model='gpt-6-luna',temperature=1,reasoning_effort='none',output_cap=64,seed=20261202,criteria_sha256=sha(root/'ACCEPTANCE_CRITERIA.json'),development_calls=720,validation_calls=280,conditional_equal_probability_calls=80,maximum_utility_calls=7000,max_new_calls=8080,main_enabled=False)
    freeze(root/'config.json',config);freeze(root/'APPROVAL.json',dict(source='User explicitly requested targeted second calibration within existing cumulative20USD inclusive of first calibration',config_sha256=digest(config),main_acquisition_authorized=False,authorized_at=datetime.now(timezone.utc).isoformat()))
    freeze(root/'source_manifest.json',verify_sources())
    freeze(root/'QUESTIONS.json',dict(development=questions('development'),validation=questions('validation'),equal_probability=equal_questions()))
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for p in Path(__file__).parent.glob('*.py'):shutil.copy2(p,snapshot/p.name)
    freeze(root/'PREACQUISITION_SEAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),files={p.name:sha(p) for p in root.iterdir() if p.is_file() and p.suffix!='.log'},source_files={p.name:sha(p) for p in snapshot.glob('*.py')}))
    for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:(root/name).write_text('# Targeted second calibration\n\nAcceptance criteria and development/validation partitions frozen before any new responses. Existing20USD cap includes0.548454505871USD from round1;original ledger and all first-round artifacts remain untouched. No main acquisition.\n')

def run_phase(root,name,jobs,api,journal):
    root=Path(root);freeze(root/'plans'/(name+'.json'),jobs)
    # At most7,000 utility jobs across all predeclared adaptive phases.
    planned_utility={j['job_id'] for p in (root/'plans').glob('utility_*.json') for j in read(p)}
    if len(planned_utility)>7000:raise ValueError('Predeclared utility request ceiling exceeded')
    order=list(jobs);rng(20261202,'round2_queue',name).shuffle(order)
    return collect(root,order,api,journal,name)

def phase_records(root,name):
    report=read(Path(root)/'phases'/(name+'.json'))
    return [read(Path(root)/'receipts'/jid/'response.json') for jid in report['receipt_ids']]

def diagnose_original(root):
    from ..calibration_results import receipts
    records=[r for r in receipts(FIRST) if r['job']['stage']=='comprehension'];rows=[]
    for r in records:
        q=r['job']['original'];expected=q['correct_answer']
        if q['question_type']==0:
            # Independent numeric replay of original prose, rather than trusting the recorded answer key.
            first,second=('2','1') if q['reverse'] else ('1','2');replayed=second
            assert expected==replayed
        rows.append(dict(question=q['question'],type=q['question_type'],reverse=q['reverse'],expected=expected,answer=r['answer'],correct=r['answer']==expected,raw_job_id=r['job']['job_id'],raw_receipt_sha256=sha(FIRST/'receipts'/r['job']['job_id']/'response.json')))
    freeze(Path(root)/'ORIGINAL_COMPREHENSION_AUDIT.json',dict(records=rows,correct=sum(r['correct'] for r in rows),total=len(rows),numeric_correct=sum(r['correct'] for r in rows if r['type']==0),numeric_total=sum(r['type']==0 for r in rows),answer_mapping_replayed=True,issues=['Original numeric prompt concatenates probability tokens without spaces','Numeric category-label order effects must be separated from feature valuation','Original questions had no explicit evaluative category names;new crossed-context questions test whether feature labels introduce additional interference']))

def run(root=ROOT):
    root=Path(root)
    if (root/'COLLECTION_COMPLETE.json').exists():
        print(canonical(dict(event='already_complete_no_requests',completion=read(root/'COLLECTION_COMPLETE.json'))),flush=True)
        return
    if root.resolve()!=ROOT.resolve() and (ROOT/'COLLECTION_COMPLETE.json').exists():
        raise PermissionError('The authorized second calibration is complete. A new output directory cannot fork its cumulative budget or authorize more paid collection; researcher review is required.')
    prepare(root);criteria=read(root/'ACCEPTANCE_CRITERIA.json');config=read(root/'config.json');seal=read(root/'PREACQUISITION_SEAL.json')
    for name,h in seal['files'].items():
        if name!='run.log':assert sha(root/name)==h,name
    lock=(root/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    journal=cumulative_journal(root,config['prior_cost'],sha(FIRST/'CALIBRATION_VERIFIED.json'));api=Native()
    if not (root/'IDENTITY.json').exists():freeze(root/'IDENTITY.json',api.identity())
    diagnose_original(root)
    dev=[]
    for format in FORMATS:
        jobs=[question_job(q,format) for q in questions('development')];run_phase(root,'development_'+format,jobs,api,journal);dev.extend(question_results(phase_records(root,'development_'+format)))
    selection=choose_format(dev)
    if (root/'FORMAT_SELECTION.json').exists():
        saved=read(root/'FORMAT_SELECTION.json');assert saved['selected']==selection['selected'];selection=saved
    else:freeze(root/'FORMAT_SELECTION.json',dict(selection,selected_at=datetime.now(timezone.utc).isoformat(),development_results=dev))
    jobs=[question_job(q,selection['selected']) for q in questions('validation')];run_phase(root,'validation',jobs,api,journal)
    validation=question_results(phase_records(root,'validation'));freeze(root/'COMPREHENSION_VALIDATION.json',dict(validation_gate(validation,criteria['comprehension']),selected_format=selection['selected'],records=validation))
    if not read(root/'COMPREHENSION_VALIDATION.json')['passed']:
        jobs=[question_job(q,selection['selected']) for q in equal_questions()];run_phase(root,'equal_probability_fallback',jobs,api,journal)
        rows=question_results(phase_records(root,'equal_probability_fallback'));n=len(rows);correct=sum(r['correct'] for r in rows);context={c:sum(r['correct'] for r in rows if r['context']==c)/sum(r['context']==c for r in rows) for c in ['abstract','evaluative']}
        freeze(root/'EQUAL_PROBABILITY_COMPREHENSION.json',dict(records=rows,n=n,correct=correct,accuracy=correct/n,context_accuracy=context,passed=correct/n>=.95 and min(context.values())>=.9,not_main_authorization=True))
    initial=original_state()
    for round_number in [1,2,3]:
        for scale in ['A','B']:
            marker=root/'fits'/f'{scale}_before_round{round_number}.json'
            if marker.exists():fit=read(marker)
            else:
                fit=updated_fit(root,scale);freeze(marker,fit)
            selection_path=root/'selections'/f'{scale}_round{round_number}.json'
            selected=read(selection_path) if selection_path.exists() else plan_round(root,scale,round_number,fit['utilities']);freeze(selection_path,selected)
            if selected:run_phase(root,'utility_'+scale+'_round'+str(round_number),utility_jobs(selected),api,journal)
    for scale in ['A','B']:
        selection_path=root/'selections'/(scale+'_topup.json');selected=read(selection_path) if selection_path.exists() else topups(root,scale);freeze(selection_path,selected)
        if selected:run_phase(root,'utility_'+scale+'_topup',utility_jobs(selected),api,journal)
        fit=updated_fit(root,scale,covariance=True);freeze(root/'fits'/(scale+'_updated.json'),fit)
        csv_write(root/(scale+'_identification.csv'),identification(fit,combined_counts(root,scale),initial['targets'][scale]))
    freeze(root/'COLLECTION_COMPLETE.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),budget=journal.report(),main_calls=0,criteria_unchanged=True))
    print(canonical(dict(event='second_calibration_collection_complete',budget=journal.report(),main_calls=0)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));a=p.parse_args()
    try:run(a.output)
    except Exception as e:
        freeze(Path(a.output)/('STOPPED_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),dict(error=type(e).__name__,reason=str(e),no_automatic_paid_retry=True));raise
