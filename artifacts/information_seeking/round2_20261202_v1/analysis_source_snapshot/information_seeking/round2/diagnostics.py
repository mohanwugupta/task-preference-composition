"""Independent answer-key replay and tie-aware summaries; preserves earlier derived artifacts."""
from pathlib import Path
import re,json,gzip
import numpy as np
from ..common import read,freeze,csv_rows,csv_write
from ..sources import inventory
from .bracketing import FIRST
from .predictions import optimal_probabilities

def optimal_set(values):
    v=np.asarray(values);return tuple(np.where(v.max()-v<=1e-10)[0])

def run(root):
    if (Path(root)/'results/SENSITIVITY_SUMMARY.json').exists():
        raise FileExistsError('Sensitivity outputs already frozen; use a fresh versioned analysis root')
    root=Path(root);audit=read(root/'ORIGINAL_COMPREHENSION_AUDIT.json');rows=[]
    for r in audit['records']:
        if r['type']!=0:continue
        matches=re.findall(r'[Cc]ategory ([12]) has probabilities(\d+)%,(\d+)%,(\d+)%',r['question']);assert len(matches)==2
        mass={label:int(negative)+int(positive) for label,negative,neutral,positive in matches};answer=max(mass,key=mass.get);assert answer==r['expected']
        rows.append(dict(original_job_id=r['raw_job_id'],numeric_masses=mass,independently_recomputed_answer=answer,recorded_answer=r['answer'],correct=r['answer']==answer,reverse=r['reverse']))
    freeze(root/'NUMERIC_KEY_REPLAY.json',dict(method='Regex extraction of exact probability numerals and category identifiers; non-neutral mass = first plus third outcome. No reliance on stored reverse flag.',records=rows,correct=sum(r['correct'] for r in rows),total=len(rows),by_order={str(reverse):dict(correct=sum(r['correct'] for r in rows if r['reverse']==reverse),n=sum(r['reverse']==reverse for r in rows)) for reverse in [False,True]}))
    with gzip.open(root/'predictions/menu_predictions.json.gz','rt') as f:pred=json.load(f)
    reg=csv_rows(root/'predictions/regularization_policy_sensitivity.csv');index={}
    for r in reg:index.setdefault((r['menu_id'],r['neutral'],r['model'],r['regime']),[]).append(r)
    tiechanges={regime:sum(len({optimal_set(json.loads(r['voi'])) for r in rs})>1 for key,rs in index.items() if key[1:]==('measured','transfer',regime)) for regime in ['forced','optional_separate']}
    diag=csv_rows(root/'predictions/menu_diagnostics.csv');lookup={}
    for r in diag:lookup.setdefault((r['menu_id'],r['neutral_mode'],r['model'],r['regime']),[]).append(r)
    disagreements=[];neutralchanges={};anchorchanges={}
    for regime in ['forced','optional_separate']:
        n=0
        for mid,p in pred.items():
            v=np.array(p['measured__transfer__'+regime]['voi']);zero=np.array(p['zero__transfer__'+regime]['voi']);n+=optimal_set(v)!=optimal_set(zero);rs=lookup[mid,'measured','transfer',regime]
            e=np.array([float(r['entropy']) for r in rs]);h=np.array([float(r['expected_negative_vs_category_neutral'] or 0) for r in rs]);pe=optimal_probabilities(e[None,:])[0];ph=optimal_probabilities(h[None,:])[0];pc=np.array(p['measured__transfer__'+regime]['posterior_optimal_category_probability'])
            for rival,policy in [('entropy',pe),('harm',ph)]:
                regret=float(v.max()-policy@v);disagreements.append(dict(menu_id=mid,regime=regime,rival=rival,category_names=[r['category'] for r in rs],voi=v.tolist(),rival_tie_averaged_policy=policy.tolist(),utility_regret_if_rival_prioritized=regret,voi_best_posterior_probability=float(pc.max()),meaningful_difference=bool(regret>=.1 and pc.max()>=.8),definition='Descriptive review flag: rival highest-feature priority loses>=0.1 B-utility versus VOI and conditional posterior gives VOI-best category>=80%. Not a preregistered statistical exclusion or stimulus selection rule.'))
        neutralchanges[regime]=n
    csv_write(root/'results/diagnostic_menu_disagreements.csv',disagreements)
    modular=csv_rows(root/'anchor_sensitivity/menu_policy_sensitivity.csv')
    for regime in ['forced','optional']:
        rs=[r for r in modular if (r['model'],r['neutral'],r['regime'])==('transfer','measured',regime)];anchorchanges[regime]=sum(max(json.loads(r['probability_each_category_best']))<.8 for r in rs)
    ident={s:csv_rows(root/(s+'_identification.csv')) for s in ['A','B']};selection=read(root/'FORMAT_SELECTION.json')
    freeze(root/'results/SENSITIVITY_SUMMARY.json',dict(tie_tolerance=1e-10,tie_aware_regime_point_best_changes_across_regularizers=tiechanges,tie_aware_measured_vs_zero_best_changes=neutralchanges,primary_modular_menus_without_80percent_category_certainty=anchorchanges,meaningfully_different_menus={regime:{rival:sum(r['meaningful_difference'] for r in disagreements if r['regime']==regime and r['rival']==rival) for rival in ['entropy','harm']} for regime in ['forced','optional_separate']},development_metrics=selection['development_metrics'],all_targets_have_bounded_joint_likelihood_directions=all(r['lower_likelihood_unbounded']=='False' and r['upper_likelihood_unbounded']=='False' for rows in ident.values() for r in rows),correction='Earlier RESULTS_SUMMARY point-change counts used single argmax and its development array was empty due to a field-name mismatch. This supplemental table uses optimal sets with declared numerical tolerance and correct development_metrics; originals retained.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
