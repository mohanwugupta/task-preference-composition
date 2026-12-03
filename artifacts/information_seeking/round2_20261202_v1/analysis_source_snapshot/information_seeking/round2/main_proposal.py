"""Regenerate the complete proposed main manifest without a comprehension reminder; no dispatch."""
from pathlib import Path
import gzip,json,re,shutil
from ..common import REPO,freeze,read,sha,canonical
from ..sources import inventory
from ..prompts import initial,final,conversation
from ..budget import Budget
from ..check import check_trials
from ..build import read_trials
from ..review import html

REMINDER='Unknown realizations are not absent effects.'

def run(root):
    root=Path(root);out=root/'main_proposal_v2_no_reminder';out.mkdir(exist_ok=False);old=REPO/'artifacts/information_seeking/offline_20261202_v3/trial_manifest.jsonl.gz';menus,catalog,atoms=inventory();lookup={m['menu_id']:m for m in menus};budget=Budget();n=0
    with gzip.open(out/'trial_manifest.jsonl.gz','wt') as stream:
        for t in read_trials(old):
            m=lookup[t['menu_id']];prompt=initial(m,catalog,atoms,t);assert prompt==t['initial_prompt'].replace(' '+REMINDER,'');assert REMINDER not in prompt;branches={c['category']:final(m,catalog,atoms,t,c['category']) for c in m['categories']};assert branches==t['reveal_prompts'];t['initial_prompt']=prompt;t['prediction_status']='SECOND_CALIBRATION_REVIEW_PARTIAL_NOT_MAIN_FROZEN';t['review_prediction_manifest_sha256']=sha(root/'predictions/REVIEW_PREDICTION_MANIFEST.json');stream.write(canonical(t)+'\n');n+=1
            if t['arm']=='self':
                budget.add('main_acquisition',conversation(m,catalog,atoms,t),sample=t['rep']==0);longest=max([conversation(m,catalog,atoms,t,str(i)) for i in [1,2,3]],key=lambda messages:sum(len(x['content'].encode()) for x in messages));budget.add('main_self_final',longest,sample=t['rep']==0)
            else:budget.add('main_random_final',conversation(m,catalog,atoms,t),sample=t['rep']==0)
            if n%23040==0:print(json.dumps(dict(event='main_proposal_rendered',trials=n)),flush=True)
    checks=check_trials(read_trials(out/'trial_manifest.jsonl.gz'));freeze(out/'DESIGN_CHECKS.json',checks);estimate=budget.report();freeze(out/'budget_estimate.json',estimate)
    # Preserve the first explorer, then remove only the explicit reminder in its saved examples.
    shutil.copy2(root/'stimulus_review.html',out/'explorer_before_no_reminder.html');text=(root/'stimulus_review.html').read_text();examples=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',text,re.S)[1])
    for example in examples:example['initial']=example['initial'].replace(' '+REMINDER,'');assert REMINDER not in example['initial']
    page=html(examples).replace('No empirical high-stakes or decline values are available.','Independent calibration is available; some measurement targets remain unmet. Explicit comprehension reminder removed. Main acquisition is stopped for researcher review.').replace('Study 2 · supplied candidate stimuli','Study 2 · targeted second calibration · supplied candidate stimuli')
    (out/'stimulus_review.html').write_text(page);(root/'stimulus_review.html').write_text(page)
    oldcost=read(root/'results/ACQUISITION_PLAN_AND_COST.json');current=read(root/'COLLECTION_COMPLETE.json')['budget']['settled'];cost=estimate['estimated_max_output_standard_cost_usd'];new=dict(oldcost,main_prompt_change=True,format='Percentage; explicit legacy comprehension reminder removed; core probability and causal-independence task definition retained.',main_manifest_sha256=sha(out/'trial_manifest.jsonl.gz'),source_prompt_manifest_sha256=sha(old),stage_estimates=estimate['stages'],standard_main_estimate_usd=cost,main_allowance_25percent_usd=cost*1.25,cumulative_with_main_allowance_usd=current+cost*1.25,strict_operational_reserve_bound_usd=estimate['operational_utf8_input_plus_write_reservation_bound_usd'],supersedes='results/ACQUISITION_PLAN_AND_COST.json preserved as pre-reminder-removal estimate')
    freeze(out/'ACQUISITION_PLAN_AND_COST.json',new);freeze(out/'AMENDMENT.json',dict(reason='User explicitly prohibited comprehension reminders in main. Final review found the legacy standalone reminder and removed it.',removed_sentence=REMINDER,other_prompt_changes=False,final_reveal_prompts_unchanged=True,all_hidden_draws_ids_factors_preserved=True,conditions_removed=0,trials=n,paid_calls=0,main_authorized=False,old_manifest_sha256=sha(old),new_manifest_sha256=sha(out/'trial_manifest.jsonl.gz'),review_prediction_manifest_sha256=sha(root/'predictions/REVIEW_PREDICTION_MANIFEST.json')))
    public=REPO/'artifacts/information_seeking/round2_20261202_v1';shutil.copytree(out,public/out.name);shutil.copy2(root/'stimulus_review.html',public/'stimulus_review.html')
    print(json.dumps(dict(event='main_proposal_no_reminder_complete',trials=n,calls=138240,estimated_main_usd=cost,cumulative_with_allowance_usd=current+cost*1.25)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
