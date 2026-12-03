"""Derive calibration comparison tables, stakes checks, policy sensitivity, and acquisition costs."""
from pathlib import Path
import gzip,json,itertools
import numpy as np
from scipy.special import softmax
from ..common import read,freeze,csv_write,csv_rows,sha,REPO
from ..sources import inventory,study1
from ..utility import probabilities
from ..models import final_probabilities
from .predictions import Inputs,MODELS,exact_batch
from .bracketing import FIRST,original_state,combined_counts,pooled_pairs,informative

def run(root):
    if (Path(root)/'results/RESULTS_SUMMARY.json').exists():
        raise FileExistsError('Completed result tables are immutable; use a fresh versioned analysis root')
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True);d=original_state();point=Inputs(root);post=Inputs(root,posterior=True);est=[];saturation=[];neutrals=[];links={x:read(FIRST/'fits'/('LINK_'+x.upper()+'.json')) for x in ['common','separate']}
    for scale in ['A','B']:
        original=d[scale];updated=point.fit[scale];ids={r['target']:r for r in csv_rows(root/(scale+'_identification.csv'))}
        profiles={r['target']:r for r in csv_rows(root/'uncertainty'/(scale+'_profiles.csv'))}
        for target in d['targets'][scale]:
            samples=post.value(scale,target);regularized=[read(root/'uncertainty'/(scale+'_alpha'+str(a)+'_fit.json'))['utilities'][target] for a in [.001,.01,.1,1.]]
            item=dict(scale=scale,target=target,original_fit=original['utilities'][target],updated_fit=updated['utilities'][target],change=updated['utilities'][target]-original['utilities'][target],posterior_mean=float(samples.mean()),posterior_interval=np.quantile(samples,[.025,.975]).tolist(),regularization_values=regularized,regularization_span=float(np.ptp(regularized)),**{k:v for k,v in ids[target].items() if k!='target'},conditional_profile=profiles[target]['conditional_likelihood_interval']);est.append(item)
            if 'neutral' in target:
                base=0 if scale=='A' else point.value('B',point.bases[next(r['base'] for r in d['plan']['neutral_B_targets'] if r['calibration_id']==target)])[0]
                neutrals.append(dict(item,relative_to_reference=updated['utilities'][target]-base,reference='Generic no-change A reference' if scale=='A' else 'Measured matching base activity',neutral_assumed_zero=False))
        for phase,rows in [('original',d['original_counts'][scale]),('updated_all_observations',combined_counts(root,scale))]:
            p=pooled_pairs(rows);saturation.append(dict(scale=scale,phase=phase,oriented_cells=len(rows),saturated_oriented_cells=sum(r['wins'] in [0,r['n']] for r in rows),pooled_pairs=len(p),informative_pairs=sum(informative(v) for v in p.values()),valid_observations=sum(r['n'] for r in rows)))
    csv_write(out/'utility_estimates_175.csv',est);csv_write(out/'neutral_estimates_35.csv',neutrals);csv_write(out/'saturation_comparison.csv',saturation)
    stakes=[]
    for alpha in [.001,.01,.1,1.]:
        u=Inputs(root,alpha);sample=Inputs(root,alpha,True)
        for category,bundle in itertools.product(['U','P','H','T','R'],[1,2]):
            for mode in ['measured','zero']:
                ranges={};sample_ranges={}
                for level in ['low','high']:
                    ids=[f'{category}{bundle}_{level}_decrease',category+'_neutral',f'{category}{bundle}_{level}_increase'];v=np.array([u.increment('B01',o,'transfer',mode)[0] for o in ids]);draws=np.stack([sample.increment('B01',o,'transfer',mode) for o in ids],axis=1);ranges[level]=np.ptp(v);sample_ranges[level]=np.ptp(draws,axis=1)
                delta=sample_ranges['high']-sample_ranges['low'];prob=float(np.mean(delta>0));ratio=float(ranges['high']/ranges['low']);stakes.append(dict(category=category,bundle=bundle,alpha=alpha,neutral_mode=mode,low_range=float(ranges['low']),high_range=float(ranges['high']),ratio=ratio,probability_positive_range_difference=prob,ratio_pass=ratio>=1.25,uncertainty_pass=prob>=.8,passed=bool(ratio>=1.25 and prob>=.8),range_difference_interval=np.quantile(delta,[.025,.975]).tolist(),scope='Three realized states, transfer model, proper-prior joint new-utility draws conditional on source anchors. Not nominal magnitude.'))
    csv_write(out/'stakes_validation.csv',stakes)
    modular_path=root/'anchor_sensitivity/modular_utility_draws.json.gz'
    if modular_path.exists():
        with gzip.open(modular_path,'rt') as f:modular=json.load(f)
        rows=[];g=study1()['affine']
        for category,bundle in itertools.product(['U','P','H','T','R'],[1,2]):
            rr={}
            for level in ['low','high']:
                vals=[]
                for o in [f'{category}{bundle}_{level}_decrease',category+'_neutral',f'{category}{bundle}_{level}_increase']:
                    node=point.atoms[o]['archived_outcome_id'] or o;vals.append(g['intercept']+g['slope']*np.array(modular['A'][node]))
                rr[level]=np.ptp(vals,axis=0)
            delta=rr['high']-rr['low'];rows.append(dict(category=category,bundle=bundle,probability_positive_range_difference=float(np.mean(delta>0)),difference_interval=np.quantile(delta,[.025,.975]).tolist(),scope='Approximate modular archived-anchor sensitivity, not fully joint posterior'))
        csv_write(out/'stakes_anchor_sensitivity.csv',rows)
    # Retain both independently calibrated choice links in actual conditional outcome probabilities.
    menus,_,_=inventory()
    with gzip.open(out/'final_choice_predictions.jsonl.gz','wt') as f:
        for menu in menus:
            for model,neutral in itertools.product(MODELS,['measured','zero']):
                ex=exact_batch(point.tensor(menu,model,neutral),probabilities(menu))
                sx=exact_batch(post.tensor(menu,model,neutral),probabilities(menu))
                for linkname,link in links.items():
                    for regime in ['forced','optional']:
                        for j,c in enumerate(menu['categories']):
                            values=ex['conditional'][0,j];draws=sx['conditional'][:,j];cases=[]
                            for a,b in itertools.product(range(3),repeat=2):
                                p=final_probabilities(values[a],values[b],regime,link,link['decline']);lam=link['lambda_'+regime]
                                if regime=='forced':
                                    logits=lam*(draws[:,a]-draws[:,b])+link['position_forced'];q=1/(1+np.exp(-logits));sample=np.stack([q,1-q],axis=1)
                                else:sample=softmax(lam*np.stack([draws[:,a],draws[:,b],np.full(len(draws),link['decline'])],axis=1)+np.array([1,0,-1])*link['position_optional'],axis=1)
                                cases.append(dict(A_state=a,B_state=b,probabilities=p,posterior_probability_interval=np.quantile(sample,[.025,.975],axis=0).tolist()))
                            f.write(json.dumps(dict(menu_id=menu['menu_id'],model=model,neutral=neutral,choice_link=linkname,regime=regime,revealed_category=c['category'],cases=cases),separators=(',',':'))+'\n')
    budget=read(REPO/'artifacts/information_seeking/offline_20261202_v3/budget_estimate.json');stages={k:v for k,v in budget['stages'].items() if k.startswith('main_')};cost=sum(v['estimated_max_output_standard_cost_usd'] for v in stages.values());current=read(root/'COLLECTION_COMPLETE.json')['budget']['settled']
    freeze(out/'ACQUISITION_PLAN_AND_COST.json',dict(status='proposal_only_researcher_review_required',candidate_menus=640,trials=92160,planned_calls=138240,self_selected_trials=46080,random_revelation_trials=46080,regimes=['forced','optional'],category_orders=6,matched_repetitions=6,full_stakes_and_likelihood_manipulations_retained=True,stimulus_change=False,main_prompt_change=False,no_corrective_feedback=True,no_added_comprehension_reminders=True,source_prompt_manifest_sha256=sha(REPO/'artifacts/information_seeking/offline_20261202_v3/trial_manifest.jsonl.gz'),source_cost_sha256=sha(REPO/'artifacts/information_seeking/offline_20261202_v3/budget_estimate.json'),format='Percentage; original probability/independence task definition retained, no test instruction or corrective cue added',stage_estimates=stages,standard_main_estimate_usd=cost,main_allowance_25percent_usd=cost*1.25,current_cumulative_usd=current,cumulative_with_main_allowance_usd=current+cost*1.25,remaining_cap_usd=20-current,cap_usd=20,strict_operational_reserve_bound_usd=sum(v['utf8_input_and_write_liability_bound_usd'] for v in stages.values()),budget_limitation='Token-based estimate fits cap. UTF8 worst-case/cache-write liability bound does not; future collector must reserve per request, settle actual usage, stop safely before cap. Completion under cap is not guaranteed. No main calls authorized or dispatched.',prospective_freeze='After measurement acceptance and researcher review, freeze all utility parameters, priors, exact predictions, grouped splits, prompts, hashes and model families before any main choices. Current prediction manifest is review-only.',retries='At-most-once paid dispatch; preserve invalid, unknown and raw responses; never repeat uncertain-cost jobs.'))
    counts={s:dict(accepted=sum(r['accepted_information_target']=='True' for r in csv_rows(root/(s+'_identification.csv'))),targets=len(d['targets'][s])) for s in ['A','B']}
    reg=csv_rows(root/'predictions/regularization_policy_sensitivity.csv');indexed={}
    for r in reg:indexed.setdefault((r['menu_id'],r['neutral'],r['model'],r['regime']),[]).append(r)
    unstable=sum(len({int(np.argmax(json.loads(r['voi']))) for r in rows})>1 for key,rows in indexed.items() if key[1:] ==('measured','transfer','forced'))
    cp=csv_rows(root/'predictions/competing_predictions.csv');changed={regime:sum(int(r['measured_vs_zero_best_changed']) for r in cp if r['regime']==regime) for regime in ['forced','optional_separate']}
    uncertain={regime:sum(max(json.loads(r['probability_each_category_best']))<.8 for r in csv_rows(root/'predictions/policy_uncertainty.csv') if (r['neutral'],r['model'],r['regime'])==('measured','transfer',regime)) for regime in ['forced','optional_separate']}
    selected=read(root/'FORMAT_SELECTION.json');validation=read(root/'COMPREHENSION_VALIDATION.json');primary_stakes=[r for r in stakes if r['alpha']==.01 and r['neutral_mode']=='measured'];freeze(out/'RESULTS_SUMMARY.json',dict(utility_information_gates=counts,all_likelihoods_connected_both_directions=True,stakes_primary_pass=sum(r['passed'] for r in primary_stakes),stakes_primary_total=10,forced_transfer_point_priority_varies_across_regularizers=unstable,measured_vs_zero_point_best_changes=changed,primary_transfer_menus_without_80percent_category_certainty=uncertain,posterior_diagnostics=read(root/'uncertainty/DIAGNOSTICS.json'),validation={k:v for k,v in validation.items() if k!='records'},development=[{k:v for k,v in r.items() if k!='records'} for r in selected.get('formats',[])],main_calls=0,scientific_readiness='Incomplete: utility information target failures preserved; main blocked for review.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
