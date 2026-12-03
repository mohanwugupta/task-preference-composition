"""Generate versioned offline review artifacts. No network client or API key access."""
from pathlib import Path
from collections import Counter
import gzip,itertools,json,platform,sys
from .common import HERE,REPO,SOURCE,read,freeze,sha,csv_write,canonical
from .sources import inventory,verify_sources
from .utility import Utility
from .design import trials,queue_ids,grouped_splits
from .prompts import initial,final,conversation,SYSTEM
from .check import check_trials
from .menus import diagnostics,archived_candidate_pairs,proposed_stakes_report
from .calibration import plan,calibration_prompt,comprehension_plan
from .diagnostic_blocks import candidates,reversal_counts
from .budget import Budget
from .analysis import PROTOCOL
from .review import html

def read_trials(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'OFFLINE_BUILD.json').exists():raise FileExistsError('Use a new versioned output directory')
    config=read(HERE/'config.json');menus,catalog,atoms=inventory();report=verify_sources()
    freeze(out/'source_manifest.json',report);freeze(out/'config.json',config)
    freeze(out/'STUDY1_PRESERVATION.json',dict(files=read(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json')['files'],prior_rating_manifest=sha(REPO/'PUBLIC_MANIFEST.json')))
    freeze(out/'environment.json',dict(python=sys.version,platform=platform.platform(),source_files={str(p.relative_to(REPO)):sha(p) for p in HERE.glob('*.py')},vendor_files={p.name:sha(p) for p in (HERE/'vendor').glob('*.py')}))
    freeze(out/'split_manifest.json',grouped_splits(menus));freeze(out/'analysis_protocol.json',PROTOCOL)
    freeze(out/'seeds.json',dict(master=config['seed'],algorithm='Python random.Random (MT19937), independent SHA256-derived named streams',streams=['draw/menu/rep/category/option','assignment/menu/order','swap/menu/order/category','realization_order/menu/order/category','queue'],hidden_draw_clusters=3840,matched='All six presentation orders, both regimes and both arms share menu-by-rep hidden states; no rejection sampling'))
    for filename in ['menu_manifest.csv','menu_manifest.jsonl','atomic_outcomes.csv']:
        import shutil
        shutil.copy2(SOURCE/filename,out/filename)
    csv_write(out/'archival_candidate_pairs.csv',archived_candidate_pairs());csv_write(out/'stakes_readiness.csv',proposed_stakes_report())
    freeze(out/'proposed_diagnostic_menus.json',candidates());csv_write(out/'archival_probability_reversals.csv',reversal_counts(menus))
    diagnostic=[]
    for m in menus:diagnostic.extend(diagnostics(m))
    csv_write(out/'menu_diagnostics.csv',diagnostic)
    budget=Budget();examples=[];ids=[]
    with gzip.open(out/'trial_manifest.jsonl.gz','wt',encoding='utf-8') as stream, (out/'design_factors.csv').open('x') as f:
        import csv
        fields=['menu_id','pair','consequence_bundle','activity_bundle','stakes','likelihood','category_order','regime','arm','rep','assigned','swap','draw_id'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        lookup={m['menu_id']:m for m in menus}
        for t in trials(menus,config['seed']):
            m=lookup[t['menu_id']];body=initial(m,catalog,atoms,t);branches={c['category']:final(m,catalog,atoms,t,c['category']) for c in m['categories']}
            r=dict(t,initial_prompt=body,reveal_prompts=branches,prediction_status='NOT_FROZEN_endpoint_neutral_decline_calibration_pending',prediction_key=t['menu_id'])
            stream.write(canonical(r)+'\n');ids.append(t['trial_id'])
            if t['arm']=='self':
                budget.add('main_acquisition',conversation(m,catalog,atoms,t),sample=t['rep']==0)
                longest=max([conversation(m,catalog,atoms,t,str(i)) for i in [1,2,3]],key=lambda msg:sum(len(x['content'].encode()) for x in msg))
                budget.add('main_self_final',longest,sample=t['rep']==0)
            else:budget.add('main_random_final',conversation(m,catalog,atoms,t),sample=t['rep']==0)
            stakes='-'.join(c['nominal_stakes'] for c in m['categories'][1:]);likelihood='-'.join(c['likelihood'] for c in m['categories'][1:])
            writer.writerow(dict(menu_id=t['menu_id'],pair=''.join(m['category_pair']),consequence_bundle=m['consequence_bundle'],activity_bundle=m['activity_bundle'],stakes=stakes,likelihood=likelihood,category_order='-'.join(t['order']),regime=t['regime'],arm=t['arm'],rep=t['rep'],assigned=t['assigned'],swap=t['swap'],draw_id=t['draw_id']))
            if t['rep']==0 and t['order']==[c['category'] for c in m['categories']]:
                examples.append(dict(menu_id=t['menu_id'],trial_id=t['trial_id'],pair=''.join(m['category_pair']),activity_bundle=m['activity_bundle'],consequence_bundle=m['consequence_bundle'],stakes=stakes,likelihood=likelihood,regime=t['regime'],arm=t['arm'],order=t['order'],assigned=t['assigned'],initial=body,finals=branches,metadata=dict(hidden=t['hidden'],swap=t['swap'],draw_id=t['draw_id'],measured_high_stakes=False,empirical_decline_available=False,recorded_trial=True)))
    freeze(out/'request_queue.json',queue_ids(ids,config['seed']))
    checks=check_trials(read_trials(out/'trial_manifest.jsonl.gz'));freeze(out/'DESIGN_CHECKS.json',checks)
    calibration=plan();freeze(out/'calibration_plan.json',calibration)
    with gzip.open(out/'calibration_requests.jsonl.gz','wt') as f:
        for job in calibration['jobs']:
            prompt=calibration_prompt(job,calibration['nodes']);f.write(canonical(dict(job,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt)]))+'\n')
            budget.add('calibration_'+job['stage'],[dict(role='system',content=SYSTEM),dict(role='user',content=prompt)])
    comprehension=comprehension_plan();freeze(out/'comprehension_plan.json',comprehension)
    for job in comprehension:budget.add('independent_comprehension_pilot',[dict(role='system',content=SYSTEM),dict(role='user',content=job['question'])])
    freeze(out/'budget_estimate.json',budget.report())
    (out/'stimulus_review.html').write_text(html(examples))
    freeze(out/'PRIMARY_FREEZE_BLOCKED.json',dict(status='blocked_as_required',reasons=['20 unmeasured outcomes','120 unmeasured singleton task realizations','5 explicit neutral outcomes and30 neutral task checks unmeasured','Independent decline/choice link and probability comprehension pilot unmeasured','Empirical stakes separation and uncertainty not established','Independent semantic/researcher review and new Study2 budget absent'],no_paid_calls=True,no_replacement_stimuli=True))
    freeze(out/'OFFLINE_BUILD.json',dict(status='offline_artifacts_generated_not_paid_ready',counts=checks,calibration_calls=len(calibration['jobs']),files={str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.is_file()},stimulus_inventory_unchanged=sha(out/'menu_manifest.jsonl')==sha(SOURCE/'menu_manifest.jsonl')))
    print(canonical(dict(event='offline_build_complete',output=str(out),trials=92160,calls=138240,estimated_cost=budget.report()['estimated_max_output_standard_cost_usd'])),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
