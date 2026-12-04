"""Independent arithmetic for the final synthesis;no statistical fitting or acquisition."""
import csv,json,hashlib,subprocess,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];ROOT=HERE.parent;A=ROOT/'20261203_phaseA_v1';BC=ROOT/'20261204_phaseBC_v1';PLAN=ROOT/'20261203_plan_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def one(rows,**scope):
 out=[r for r in rows if all(r.get(k)==v for k,v in scope.items())]
 if len(out)!=1:raise ValueError('Explicit scope must identify exactly one result: '+repr(scope))
 return out[0]
def matched_gap_closure(old_add,old_transfer,new_add,new_transfer):
 gap=old_add-old_transfer
 if gap<=0:raise ValueError('Positive archived reference gap required')
 return 1-(new_add-new_transfer)/gap

def weighted_accuracy(rows,scheme,field):
 rs=[r for r in rows if r['scheme']==scheme];total=sum(r['n'] for r in rs)
 if total<=0:raise ValueError('Valid-response denominator required')
 return sum(r['n']*r[field] for r in rs)/total

def voi_two_iid(values,p):
 values=np.asarray(values,float);p=np.asarray(p,float)
 if values.shape!=p.shape or np.any(p<0) or not np.isclose(p.sum(),1):raise ValueError('Distribution mismatch')
 return float(sum(p[i]*p[j]*max(values[i],values[j]) for i,j in itertools.product(range(len(p)),repeat=2))-p@values)

def contrast_covariance_rank_bound(draws,targets,task_utilities):
 # Conservative structural bound:matched differences annihilate at least global utility shift.
 return min(draws-1,targets,task_utilities-1)

def build():
 inputs={}
 def source(root,name):
  p=root/name;inputs[str(p.relative_to(REPO))]=sha(p);return read(p)
 scores=source(A,'results/R1_SCORES.json');ols=source(A,'results/ORIGINAL_OLS_MAP_SENSITIVITY.json');st=source(A,'results/STRUCTURE_SUMMARY.json');blocked=source(A,'results/MARGINAL_GLS_METHOD_REVIEW.json');contrasts=source(BC,'results/FOUR_INFORMATION_COMPARISONS.json');refits=source(BC,'results/REFITTED_POLICY_SENSITIVITY.json');choice=source(BC,'results/CHOICE_AGGREGATE_SCORES.json');half=source(BC,'results/FIRST_ARGMAX_VS_HALF_CREDIT.json');coeff=source(BC,'results/COMBINED_POLICY_COEFFICIENTS.json');ident=source(BC,'results/TIE_MODEL_IDENTIFIABILITY.json');disposition=source(BC,'results/FINAL_CHOICE_DISPOSITIONS.json');overlap=source(BC,'results/LIKELIHOOD_INTERACTION_METHOD_REVIEW.json');rand=source(BC,'results/RANDOM_ASSIGNMENT_INFERENCE.json');verifyA=source(A,'evidence/INDEPENDENT_VERIFY.json');verifyBC=source(BC,'evidence/INDEPENDENT_VERIFY.json');extra=source(BC,'evidence/ADDITIONAL_VERIFY.json')
 S={name:one(scores,model=name,regime='R1')['logloss'] for name in ['archived_addition','archived_transfer','revised_addition','pooled','A_pool','transfer']}
 inf=[dict(r,refit_percentiles=one(refits,baseline=r['baseline'],alternative=r['alternative'])['refitted_policy_percentiles']) for r in contrasts]
 hc=[]
 for reg,arm,model in itertools.product(['forced','optional'],['self','random'],['zero_position_EU','independently_revised_EU','EU_train_position','tie_sensitive']):
  rr=[r for r in half if r['regime']==reg and r['arm']==arm and r['model']==model];hc.append(dict(regime=reg,arm=arm,model=model,first_argmax_accuracy=weighted_accuracy(rr,'pair','first_argmax_accuracy'),half_credit_accuracy=weighted_accuracy(rr,'pair','half_credit_accuracy')))
 cv=[]
 for reg,arm in itertools.product(['forced','optional'],['self','random']):
  rr=[r for r in disposition if r['regime']==reg and r['arm']==arm and r['group']=='equal_codes'];cv.append(dict(regime=reg,arm=arm,**{k:sum(r[k] for r in rr) for k in ['planned','valid','invalid','indifferent','missing']}))
 paircoef=[r for r in coeff if r['scheme']=='pair'];coeffrange={reg:{n:[min(r['raw_coefficients'][n] for r in paircoef if r['regime']==reg),max(r['raw_coefficients'][n] for r in paircoef if r['regime']==reg)] for n in ['magnitude','voi','entropy','harm']} for reg in ['forced','optional']}
 facts=dict(Study1=dict(losses=S,matched_OLS_gap_closure=matched_gap_closure(S['archived_addition'],S['archived_transfer'],S['revised_addition'],ols['logloss']),matched_GLS_gap_closure=matched_gap_closure(S['archived_addition'],S['archived_transfer'],S['revised_addition'],S['transfer']),addition_gain=S['archived_addition']-S['revised_addition'],standalone_incremental_gain=S['pooled']-S['A_pool'],valid_reserved_responses=one(scores,model='revised_addition')['n'],mixed_pair_original=one(st['archived_pairs'],valence='mixed')['mean'],mixed_pair_revised=one(st['revised_pairs'],valence='mixed')['mean'],extra_triple_original=st['archived_extra']['mean'],extra_triple_revised=st['revised_extra']['mean'],marginal_candidates=st['revised_context']['interval_supported_candidates'],marginal_FDR_discoveries=st['revised_context']['FDR_supported'],marginal_count=st['revised_context']['eligible_marginals'],blocked_panel=blocked),Study2=dict(information_contrasts=inf,primary_coefficient_ranges=coeffrange,pair_choice_scores=[r for r in choice if r['scheme']=='pair'],accuracy_convention_sensitivity=hc,coverage=cv,weakly_identified_tie_cases=sum(not r['separate_parameters_identified'] for r in ident),tie_cases=len(ident),overlap=dict(neutral_between=overlap['neutral_between_conditions'],consequence_conditions=overlap['consequence_menu_conditions'],frozen_interaction_status=overlap['status']),randomization=dict(blocks=rand['assignment_blocks'],regimes_jointly_permuted=rand['regimes_jointly_permuted'],observed=rand['observed'],null_mean=rand['sharp_null_mean'],p=rand['centered_two_sided_randomization_p'])),verification=dict(A=verifyA,BC=verifyBC,BC_additional=extra),new_fits=0,new_data=0,new_spending_USD=0)
 save(HERE/'results/INTEGRATED_FACTS.json',facts)
 # Human-readable fact ledger pins every operative selector/field,not only narrative handoffs.
 ledger=[dict(claim='Study1 addition/pooled/A+pool scores',artifact=str((A/'results/R1_SCORES.json').relative_to(REPO)),selection='regime=R1;model as named',fields='logloss,n,known-B endpoint policy',sha256=sha(A/'results/R1_SCORES.json')),dict(claim='Method-matched71% closure',artifact=str((A/'results/ORIGINAL_OLS_MAP_SENSITIVITY.json').relative_to(REPO)),selection='original OLS formula sensitivity',fields='logloss,matched_gap_fraction_closed;independent recomputation inintegration.py',sha256=sha(A/'results/ORIGINAL_OLS_MAP_SENSITIVITY.json')),dict(claim='Context/valence/triple contrasts',artifact=str((A/'results/STRUCTURE_SUMMARY.json').relative_to(REPO)),selection='archived/revised paired task-scale banks',fields='pair means,extra means,reversal candidates,FDR discoveries',sha256=sha(A/'results/STRUCTURE_SUMMARY.json')),dict(claim='Magnitude/VOI incremental request prediction',artifact=str((BC/'results/FOUR_INFORMATION_COMPARISONS.json').relative_to(REPO)),selection='same pair-heldout primary32-draw mixture;bothregimes',fields='loss_difference,linked_block_percentiles,Holm4_p',sha256=sha(BC/'results/FOUR_INFORMATION_COMPARISONS.json')),dict(claim='Policy-estimation sensitivity',artifact=str((BC/'results/REFITTED_POLICY_SENSITIVITY.json').relative_to(REPO)),selection='100linked-blockrefits;pairholdouts',fields='refitted_policy_percentiles',sha256=sha(BC/'results/REFITTED_POLICY_SENSITIVITY.json')),dict(claim='ConditionalVOI sign',artifact=str((BC/'results/COMBINED_POLICY_COEFFICIENTS.json').relative_to(REPO)),selection='scheme=pair;regimes separately',fields='raw_coefficients.voi,magnitude;forced consequence reparameterization',sha256=sha(BC/'results/COMBINED_POLICY_COEFFICIENTS.json')),dict(claim='Final-choice prediction',artifact=str((BC/'results/CHOICE_AGGREGATE_SCORES.json').relative_to(REPO)),selection='scheme=pair;regime and arm explicit',fields='logloss,n,planned,accuracy;main-trained variants labeled',sha256=sha(BC/'results/CHOICE_AGGREGATE_SCORES.json')),dict(claim='Tie scoring convention',artifact=str((BC/'results/FIRST_ARGMAX_VS_HALF_CREDIT.json').relative_to(REPO)),selection='pair folds;valid-n weighted within arm/regime/model',fields='first_argmax_accuracy,half_credit_accuracy,n',sha256=sha(BC/'results/FIRST_ARGMAX_VS_HALF_CREDIT.json')),dict(claim='Full trial coverage',artifact=str((BC/'results/FINAL_CHOICE_DISPOSITIONS.json').relative_to(REPO)),selection='group=equal_codes;all labels once',fields='planned,valid,invalid,indifferent,missing',sha256=sha(BC/'results/FINAL_CHOICE_DISPOSITIONS.json'))]
 with (HERE/'CLAIM_SOURCE_LEDGER.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(ledger[0]),lineterminator='\n');w.writeheader();w.writerows(ledger)
 for root in [A,BC]:
  for name in ['PACKAGE_SEAL.json','CHECKPOINT_STATUS.json']:
   p=root/name;inputs[str(p.relative_to(REPO))]=sha(p)
 p=PLAN/'source/PRD_Secondary_Analysis.md';inputs[str(p.relative_to(REPO))]=sha(p)
 save(HERE/'SOURCE_MANIFEST.json',dict(parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),sha256=inputs,execution='PhaseD deterministic synthesis only;no new model fitting or data collection',legacy_status='PhaseA/BC reports/status files are historical snapshots and remain unchanged'))
 print(json.dumps(dict(status='FACTS_BUILT',source_files=len(inputs),new_fits=0)))
if __name__=='__main__':build()
