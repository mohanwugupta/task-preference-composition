"""Independent Study2 stimulus, utility, exact enumeration and saved-policy audit. No fits."""
from pathlib import Path
from collections import Counter,defaultdict
import json,csv,gzip,itertools,math,copy
import numpy as np
import reference as R
import prompt_reference as P
from audit_study1 import read,rows,gz,save,csvsave,HERE,REPO

MAIN=REPO/'artifacts/information_seeking/main_20261202_v1'
R2=REPO/'artifacts/information_seeking/round2_20261202_v1'
SOURCE=REPO/'experiments/information_seeking/source/study2_stimuli'

def probs(m):return np.array([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']])
def feature(ex,m):
 p=probs(m);out=[]
 for j,v in enumerate(ex['conditional']):
  x=R.components(v,p[j],neutral=None if j==0 else v[1]);out.append([x[k] for k in ['range','entropy','difference_probability','variance','harm']]+[ex['voi'][j]])
 return np.array(out)

def run():
 result={};menus=[json.loads(s) for s in (SOURCE/'menu_manifest.jsonl').read_text().splitlines()];mi={m['menu_id']:i for i,m in enumerate(menus)};lookup={m['menu_id']:m for m in menus};catalog=read(SOURCE/'catalog.json');atoms={r['id']:r for r in rows(SOURCE/'atomic_outcomes.csv')};assert len(menus)==len(lookup)==640
 structural=[]
 for m in menus:
  assert m['categories'][0]['category']=='activity';R.check_probabilities(probs(m));structural.append((tuple(m['category_pair']),m['consequence_bundle'],m['activity_bundle'],tuple(c['nominal_stakes'] for c in m['categories'][1:]),tuple(c['likelihood'] for c in m['categories'][1:])))
 assert len(set(structural))==640 and set(c['likelihood'] for m in menus for c in m['categories'][1:])=={'rare','frequent'}
 fits=read(MAIN/'INDEPENDENT_UTILITY_ESTIMATES.json');links=read(MAIN/'INDEPENDENT_CHOICE_LINKS.json');s1params=gz(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz');affine=s1params['outcome_affine_transfer']['parameters']['final'];single=rows(REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv');base_ids={r['base']:r['task_id'] for r in single if not json.loads(r['active'])};plan=read(REPO/'artifacts/information_seeking/offline_20261202_v3/calibration_plan.json');targetB={(r['base'],r['outcome_id']):r['calibration_id'] for r in plan['new_B_targets']+plan['neutral_B_targets']}
 utility_sources=[]
 for oid,a in atoms.items():
  node=a['archived_outcome_id'] or oid;row=dict(outcome_id=oid,category=a['category'],bundle=a['bundle'],nominal_stakes=a['nominal_stakes'],direction=a['direction'],status=a['status'],text=a['text'],A_node=node,A_value=fits['A']['utilities'][node],mapped_increment=affine['intercept']+affine['slope']*fits['A']['utilities'][node],archived_feature=a.get('archived_feature'),source='Study1 fixed A anchor' if a['archived_outcome_id'] else 'Independent Study2 calibration target')
  for base,bid in base_ids.items():row['B_increment_'+base]=fits['B']['utilities'][targetB[base,oid]]-fits['B']['utilities'][bid] if (base,oid) in targetB else float(json.loads(a['B_increments'])[base])
  utility_sources.append(row)
 csvsave('study2/outcome_utility_source_map_45.csv',utility_sources)
 result['utility_inventory']=dict(candidates=45,reused_study1=20,new_nonneutral=20,neutral_A=5,new_singletons=120,neutral_B=30,A_nodes=len(fits['A']['utilities']),A_fixed=len(fits['A']['fixed_utilities']),B_nodes=len(fits['B']['utilities']),B_fixed=len(fits['B']['fixed_utilities']),affine=affine,links={k:links[k]['parameters'] for k in ['common','separate']})
 families=sorted({(tuple(m['category_pair']),m['consequence_bundle'],m['activity_bundle']) for m in menus});family=families[0];family_menus=sorted([m for m in menus if (tuple(m['category_pair']),m['consequence_bundle'],m['activity_bundle'])==family],key=lambda m:m['menu_id']);assert len(family_menus)==16
 with np.load(MAIN/'predictions/transfer__measured__forced.npz') as f:forced=f['point']
 with np.load(MAIN/'predictions/transfer__measured__optional_separate.npz') as f:optional=f['point']
 outside=next(m for m in sorted(menus,key=lambda m:m['menu_id']) if max(abs(forced[mi[m['menu_id']],:,5]-optional[mi[m['menu_id']],:,5]))>1e-9)
 chosen=dict(frozen_rule=read(HERE/'AUDIT_PROTOCOL.json')['example_selection']['study2'],matched_family=dict(category_pair=list(family[0]),consequence_bundle=family[1],activity_bundle=family[2]),matched_menu_ids=[m['menu_id'] for m in family_menus],outside_option_menu=outside['menu_id'],behavior_not_used_for_selection=True)
 save('study2/SELECTED_EXAMPLES.json',chosen)
 maxes={};point_cache={};menu_ledger=[]
 for model,neutral,scope in itertools.product(['transfer','singleton','weakened','mean'],['measured','zero'],['forced','optional_common','optional_separate']):
  bank=np.load(MAIN/'predictions'/f'{model}__{neutral}__{scope}.npz');D=None if scope=='forced' else links['common' if scope.endswith('common') else 'separate']['parameters']['decline'];err=0
  for m in menus:
   v=R.study2_tensor(m,atoms,fits['A']['utilities'],fits['B']['utilities'],base_ids,targetB,affine,model,neutral);ex=R.enumerate_voi(v,probs(m),D);x=feature(ex,m);k=mi[m['menu_id']];err=max(err,R.compare(x,bank['point'][k]),R.compare(ex['prior'],bank['prior_expected'][k]));point_cache[m['menu_id'],model,neutral,scope]=ex
   if m['menu_id'] in [family_menus[0]['menu_id'],outside['menu_id']] and model=='transfer' and neutral=='measured':
    save('study2/'+m['menu_id']+'_'+scope+'_enumeration.json',dict(menu=m,utilities_27=v.tolist(),probabilities=probs(m).tolist(),**ex,predictors=x.tolist()))
    for rr in ex['reveal_pairs']:menu_ledger.append(dict(menu_id=m['menu_id'],scope=scope,**rr))
  maxes[model+'|'+neutral+'|'+scope]=err;bank.close()
 csvsave('study2/exact_reveal_pair_ledger.csv',menu_ledger);result['point_utility_enumeration']=dict(menu_model_context_cases=640*24,banks=24,max_error=max(maxes.values()),per_bank=maxes)
 # Check independent source-anchor/posterior uncertainty for the selected outside-option menu.
 draws=gz(R2/'anchor_sensitivity/modular_utility_draws.json.gz');boot=read(R2/'link_uncertainty/BOOTSTRAP_LINK_PARAMETERS.json');selected=outside;dfeatures={};derr=0
 for scope in ['forced','optional_separate']:
  DD=[None]*400 if scope=='forced' else [r['decline'] for r in boot['separate']['modular_anchors']]*4;out=[]
  for d in range(400):
   va={k:v[d] for k,v in draws['A'].items()};vb={k:v[d] for k,v in draws['B'].items()};v=R.study2_tensor(selected,atoms,va,vb,base_ids,targetB,affine);ex=R.enumerate_voi(v,probs(selected),DD[d]);out.append(feature(ex,selected))
  dfeatures[scope]=np.array(out)
  with np.load(MAIN/'predictions'/('transfer__measured__'+scope+'.npz')) as f:derr=max(derr,R.compare(out,f['draws'][:,mi[selected['menu_id']]]))
 np.savez_compressed(HERE/'evidence/study2/selected400_independent_features.npz',**dfeatures);result['selected400_modular_draws']=dict(menu=selected['menu_id'],contexts=2,max_error=derr,affine_and_original_comparison_positions_fixed=True)
 # Algebraic equivalence uses full frozen candidate bank and exact category coding.
 cats=np.array([[np.eye(6)[['activity','U','P','H','T','R'].index(c['category'])] for c in m['categories']] for m in menus]).reshape(-1,6);H=forced[:,:,1].reshape(-1);Q=forced[:,:,2].reshape(-1);design=np.column_stack([cats,Q]);coef=np.linalg.lstsq(design,H,rcond=None)[0];res=float(max(abs(design@coef-H)));plain=np.column_stack([np.ones(len(Q)),Q]);plaincoef=np.linalg.lstsq(plain,H,rcond=None)[0];plain_res=float(max(abs(plain@plaincoef-H)))
 assert res<1e-9 and plain_res>1e-6
 result['equivalence']=dict(category_entropy_from_category_difference=dict(coef=coef.tolist(),max_residual=res,rank_design=int(np.linalg.matrix_rank(design)),rank_with_entropy=int(np.linalg.matrix_rank(np.column_stack([design,H])))),without_categories=dict(max_residual=plain_res,exact=False),notes='Same unpenalized logit family with category adjustment. Equal ridge penalties in different standardized coordinates need not produce identical penalized estimates.')
 save('study2/equivalence_rank_check.json',result['equivalence'])
 # Actual trial records provide behavior; selection was already frozen above.
 with gzip.open(MAIN/'analysis/trial_outcomes_92160.jsonl.gz','rt') as f:trials={r['trial_id']:r for r in map(json.loads,f)}
 assert len(trials)==92160;cross=Counter((t['menu_id'],tuple(t['order']),t['regime'],t['arm']) for t in trials.values());assert len(cross)==15360 and set(cross.values())=={6}
 shared=defaultdict(list);assign=defaultdict(Counter);swaps=defaultdict(Counter)
 for t in trials.values():
  shared[t['draw_id']].append(t)
  if t['arm']=='random':assign[t['menu_id'],tuple(t['order']),t['regime']][t['assigned']]+=1;swaps[t['menu_id'],tuple(t['order']),t['regime'],t['assigned']][t['swap']]+=1
 assert len(shared)==3840 and all(len(v)==24 and all(t['hidden']==v[0]['hidden'] for t in v) for v in shared.values())
 assert all(sorted(c.values())==[2,2,2] for c in assign.values()) and all(dict(c)=={False:1,True:1} for c in swaps.values())
 result['design']=dict(menus=640,planned_trials=92160,cells=15360,repetitions_per_cell=6,shared_draw_clusters=3840,all_factors_preserved=True,consequence_uniform_or_omitted_information_control_present=False)
 # Reconstruct and check every frozen initial/reveal string, independently of production renderer.
 prompt_checks=0
 with gzip.open(MAIN/'trial_manifest.jsonl.gz','rt') as f:
  for line in f:
   frozen=json.loads(line);t=trials[frozen['trial_id']];m=lookup[t['menu_id']];text=P.initial(m,catalog,atoms,t);assert text==frozen['initial_prompt']
   for c in m['categories']:assert P.final(m,catalog,atoms,t,c['category'])==frozen['reveal_prompts'][c['category']]
   changed=copy.deepcopy(t);changed['hidden']={key:[(x+1)%3 for x in v] for key,v in t['hidden'].items()};R.check_acquisition_invariance(text,P.initial(m,catalog,atoms,changed));prompt_checks+=1
 result['prompt_reconstruction']=dict(frozen_trials=prompt_checks,all_initials_and_all_reveal_strings_exact=True,native_sent_bodies_not_opened=True,source='Public frozen manifest, public request/receipt hashes and independent literal renderer')
 native={};formatcounts=Counter();invalid=Counter();valid_counts=Counter();opportunities=Counter();selected_counts=Counter()
 with gzip.open(MAIN/'response_level_native.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line);native[r['job_id']]=r;formatcounts[r['stage'],r['status'],r['regime'],r['arm']]+=1
   if r['status']=='invalid':invalid[r['raw_answer']]+=1
 for r in native.values():
  t=trials[r['trial_id']];m=lookup[t['menu_id']];acq=r['actual_acquisition_response']
  if r['stage']=='final' and t['arm']=='self':
   par=native['study2_main_'+r['trial_id']+'_acquisition_0'];assert par['status']=='valid' and par['answer']==acq and par['receipt_sha256']==r['parent_receipt_sha256']
  assert P.payload_sha(P.payload(m,catalog,atoms,t,r['stage'],acq))==r['request_sha256']
 assert len(native)==138239 and sum(invalid.values())==428 and invalid['Indifferent']==380
 for t in trials.values():
  if t['arm']=='self' and t['acquisition'] in ['1','2','3']:
   for c in lookup[t['menu_id']]['categories']:opportunities[t['regime'],c['category']]+=1
   selected_counts[t['regime'],t['selected_category']]+=1
 for r in native.values():
  if r['status']=='invalid':assert r['regime']=='forced' and r['prediction_key'][-1]==r['prediction_key'][-2]
 result['response_denominators']=dict(native_requests=len(native),valid_acquisitions=sum(t['acquisition'] in ['1','2','3'] for t in trials.values() if t['arm']=='self'),invalid_final=428,exact_Indifferent=380,format_cells=[dict(stage=k[0],status=k[1],regime=k[2],arm=k[3],n=n) for k,n in sorted(formatcounts.items())],forced_self_valid_native=22625/23039,forced_self_valid_planned=22625/23040)
 csvsave('study2/information_request_figure_source.csv',[dict(regime=r,category=c,selected=selected_counts[r,c],available_valid_acquisitions=opportunities[r,c],percent=100*selected_counts[r,c]/opportunities[r,c]) for r in ['forced','optional'] for c in ['activity','U','P','H','T','R']])
 # Actual four-arm prompt walkthrough: first matched structural cell in selected family.
 candidates=sorted([t for t in trials.values() if t['menu_id']==family_menus[0]['menu_id']],key=lambda t:(tuple(t['order']),t['rep'],t['regime'],t['arm']))
 groupkey=next((tuple(t['order']),t['rep']) for t in candidates if all(any(s['regime']==reg and s['arm']==arm and tuple(s['order'])==tuple(t['order']) and s['rep']==t['rep'] and (arm=='random' or s['acquisition'] in ['1','2','3']) for s in candidates) for reg,arm in itertools.product(['forced','optional'],['self','random'])))
 examples=[]
 for reg,arm in itertools.product(['forced','optional'],['self','random']):
  t=next(t for t in candidates if t['regime']==reg and t['arm']==arm and (tuple(t['order']),t['rep'])==groupkey);m=lookup[t['menu_id']];record=dict(trial=t,initial_payload=P.payload(m,catalog,atoms,t,'acquisition') if arm=='self' else None,final_payload=P.payload(m,catalog,atoms,t,'final',t['acquisition']),source='Publicly reconstructed exact payload; all sent-body SHA hashes matched; native provider body not opened')
  examples.append(record)
 save('study2/exact_four_arm_prompt_walkthrough.json',examples)
 # Independent saved-coefficient replay; no production tensor, softmax, or fit helpers.
 ids=[];orders=[];families=[];perms=[];menui=[]
 for k,m in enumerate(menus):
  names=[c['category'] for c in m['categories']]
  for perm in itertools.permutations(range(3)):
   ids.append(m['menu_id']);orders.append(tuple(names[j] for j in perm));families.append(''.join(m['category_pair'])+'_c'+str(m['consequence_bundle']));perms.append(perm);menui.append(k)
 row_index={(mid,order):i for i,(mid,order) in enumerate(zip(ids,orders))};counts={r:np.zeros((3840,3),int) for r in ['forced','optional']}
 for t in trials.values():
  if t['arm']=='self' and t['acquisition'] in ['1','2','3']:counts[t['regime']][row_index[t['menu_id'],tuple(t['order'])],int(t['acquisition'])-1]+=1
 columns=read(MAIN/'INFORMATION_MODELS.json')['columns'];planinfo=read(MAIN/'INFORMATION_MODELS.json');settings=read(MAIN/'MODEL_SCOPE_AND_INFERENCE_SPEC.json')['sensitivity_settings'];folds=read(MAIN/'heldout_splits.json');scores=rows(MAIN/'analysis/information_heldout_scores.csv');scorekey={(r['setting'],r['regime'],r['scheme'],r['held_group'],r['model']):r for r in scores};cases=[];example=None;foldinfo=[]
 constant=np.array([[np.r_[np.eye(6)[['activity','U','P','H','T','R'].index(name)],np.eye(3)[j,:2]] for j,name in enumerate(order)] for order in orders]);menui=np.array(menui);perms=np.array(perms)
 def tensor(a,drawids=None):
  a=a[None] if a.ndim==3 else a[drawids];v=np.stack([a[:,k,list(perm),:] for k,perm in zip(menui,perms)],axis=1)
  return np.concatenate([np.broadcast_to(constant,(len(v),*constant.shape)),v],axis=-1)
 CORE=['category','category_entropy','category_harm','category_voi','category_uncertainty_harm','combined','category_range','category_variance']
 for reg in ['forced','optional']:
  for setting,model,neutral,which,ndraw in settings:
   if setting=='common_link_point' and reg=='forced':continue
   scope='forced' if reg=='forced' else 'optional_common' if setting=='common_link_point' else 'optional_separate'
   with np.load(MAIN/'predictions'/f'{model}__{neutral}__{scope}.npz') as b:
    x=tensor(b[which],planinfo['draw_indices_fit'] if ndraw else None);xmc=tensor(b[which],planinfo['draw_indices_sensitivity']) if ndraw else None
   for f in folds:
    train=np.isin(ids,f['train_menu_ids']);test=np.isin(ids,f['test_menu_ids']);assert not set(np.array(ids)[train])&set(np.array(ids)[test])
    if setting=='primary_point' and reg=='forced':
     trcats={c['category'] for mid in f['train_menu_ids'] for c in lookup[mid]['categories']};tecat={c['category'] for mid in f['test_menu_ids'] for c in lookup[mid]['categories']};tro={o for mid in f['train_menu_ids'] for c in lookup[mid]['categories'] for o in c['realizations']};teo={o for mid in f['test_menu_ids'] for c in lookup[mid]['categories'] for o in c['realizations']};foldinfo.append(dict(scheme=f['scheme'],held_group=f['held_group'],train_menus=len(f['train_menu_ids']),test_menus=len(f['test_menu_ids']),shared_category_identities=sorted(trcats&tecat),shared_realization_IDs=len(tro&teo),family_overlap=len(set(np.array(families)[train])&set(np.array(families)[test]))))
    for name in (list(columns) if setting=='primary_point' else CORE):
     cols=columns[name];prefix=setting+'__'+reg+'__'+f['scheme']+'_'+str(f['held_group'])+'__'+name;folder=MAIN/'analysis/information_fits_and_predictions';fit=read(folder/(prefix+'_fit.json'))
     with np.load(folder/(prefix+'_predictions.npz')) as z:qstored=z['probability'];qmcstored=z['probability_MC_sensitivity'];assert np.array_equal(z['row_indices'],np.flatnonzero(test))
     if not cols:q=np.ones_like(qstored)/3;qmc=q;err=0.;objective_error=0.
     else:
      used=x[:,:,:,cols]
      if name in ['position','category','entropy','difference_probability','category_entropy']:used=used[:1]
      mean,scale=R.standardizer(used,np.flatnonzero(train));R.compare(mean,fit['mean']);R.compare(scale,fit['scale']);logits=((used[:,test]-mean)/scale)@np.array(fit['beta']);q=R.softmax(logits).mean(0);qmc=R.softmax(((xmc[:,test][:,:,:,cols]-mean)/scale)@np.array(fit['beta'])).mean(0) if ndraw else q
      err=max(R.compare(q,qstored),R.compare(qmc,qmcstored));trainq=R.softmax(((used[:,train]-mean)/scale)@np.array(fit['beta'])).mean(0);yy=counts[reg][train];objective=float((-(yy*np.log(np.maximum(trainq,1e-15))).sum()+.5*np.dot(fit['beta'],fit['beta']))/yy.sum());objective_error=R.compare(objective,fit['objective'])
     yy=counts[reg][test];loss=float(-(yy*np.log(np.maximum(q,1e-12))).sum()/yy.sum());row=scorekey[setting,reg,f['scheme'],str(f['held_group']),name];err=max(err,R.compare(loss,float(row['logloss'])));cases.append(dict(setting=setting,regime=reg,fold=f['scheme']+'_'+str(f['held_group']),model=name,feature_columns=cols,training_rows=int(train.sum()),heldout_rows=int(test.sum()),responses=int(yy.sum()),prediction_score_max_error=err,training_objective_error=objective_error,converged=fit['converged']))
     if example is None and setting=='primary_mixture' and name=='combined' and reg=='forced' and outside['menu_id'] in f['test_menu_ids']:
      global_row=row_index[outside['menu_id'],tuple(c['category'] for c in outside['categories'])];local_index=list(np.flatnonzero(test)).index(global_row);actual=counts[reg][global_row];example=dict(menu_id=outside['menu_id'],fold=f,category_order=list(orders[global_row]),features_columns=cols,draw_ids=planinfo['draw_indices_fit'],draw_ids_MC=planinfo['draw_indices_sensitivity'],means=fit['mean'],scales=fit['scale'],beta=fit['beta'],first_draw_features=used[0,global_row].tolist(),first_draw_standardized=((used[0,global_row]-mean)/scale).tolist(),first_draw_logits=logits[0,local_index].tolist(),first_draw_probabilities=R.softmax(logits[0,local_index]).tolist(),average_probabilities=q[local_index].tolist(),softmax_of_average_logits=R.softmax(logits[:,local_index].mean(0)).tolist(),observed_counts=actual.tolist(),heldout_row_logloss=float(-(actual*np.log(q[local_index])).sum()/actual.sum()))
 csvsave('study2/replayed_1680_fit_cases.csv',cases);csvsave('study2/fold_units_and_overlap.csv',foldinfo);save('study2/worked_uncertainty_policy_fit.json',example);result['policy_saved_fit_replay']=dict(cases=len(cases),max_prediction_score_error=max(r['prediction_score_max_error'] for r in cases),max_training_objective_error=max(r['training_objective_error'] for r in cases),all_converged=all(r['converged'] for r in cases),new_fits=0)
 # Direct reproduction of the original theoretical comparison means, intervals and Holm values.
 mscore=rows(MAIN/'analysis/menu_heldout_scores.csv');index={(r['setting'],r['regime'],r['model'],r['menu_id']):r for r in mscore};check=[];original=read(MAIN/'analysis/THEORETICAL_COMPARISONS.json')['comparisons']
 for comp in original:
  vals=[];groups=[]
  for reg,m in itertools.product(['forced','optional'],menus):
   a=index['primary_mixture',reg,comp['baseline'],m['menu_id']];b=index['primary_mixture',reg,comp['value_model'],m['menu_id']];vals.append(float(a['logloss'])-float(b['logloss']));groups.append(a['family'])
  means=np.array([np.mean([v for v,g in zip(vals,groups) if g==name]) for name in sorted(set(groups))]);rng=np.random.default_rng(20261202);sample=rng.integers(0,len(means),(1000,len(means)));interval=np.quantile(means[sample].mean(1),[.025,.975]);rng=np.random.default_rng(20261202);null=(rng.choice([-1.,1.],(10000,len(means)))*means).mean(1);pval=float((1+sum(abs(null)>=abs(means.mean())-1e-15))/10001);err=max(R.compare(means.mean(),comp['mean_menu_weighted']),R.compare(interval,comp['interval']),R.compare(pval,comp['p']));check.append(dict(baseline=comp['baseline'],value_model=comp['value_model'],mean=float(means.mean()),interval=interval.tolist(),raw_p=pval,groups=20,max_error=err))
 pvals=np.array([r['raw_p'] for r in check]);order=np.argsort(pvals);adjust=np.empty(len(order));adjust[order]=np.minimum(1,np.maximum.accumulate(pvals[order]*(len(order)-np.arange(len(order)))))
 for c,pval,orig in zip(check,adjust,original):c['Holm_p']=float(pval);R.compare(pval,orig['Holm_predictive_family_p'])
 save('study2/replayed_original_theoretical_comparisons.json',check);result['theoretical_comparisons']=dict(rows=4,max_error=max(x['max_error'] for x in check),no_new_inference_procedure=True)
 # Reconstruct actual final-choice scoring from the existing banks, including tie conventions.
 observed=defaultdict(lambda:np.zeros(3,int));finalrows=[]
 for t in trials.values():
  if t['final_choice'] not in ['A','B','DECLINE']:continue
  names=[c['category'] for c in lookup[t['menu_id']]['categories']];j=names.index(t['selected_category']);states=t['hidden'][t['selected_category']][::-1] if t['swap'] else t['hidden'][t['selected_category']];observed[t['regime'],t['arm'],t['menu_id'],j,*states][['A','B','DECLINE'].index(t['final_choice'])]+=1
 accumulator=defaultdict(lambda:np.zeros(4));decomposition=defaultdict(lambda:np.zeros(4));primary_branch=None
 def accumulate(variant,model,neutral,link,reg,mid,j,a,b,q):
  nonlocal primary_branch
  q=np.array(q);L=len(q)
  for arm in ['self','random']:
   yy=observed.get((reg,arm,mid,j,a,b))
   if yy is None:continue
   yy=yy[:L];n=yy.sum();increment=np.array([n,-yy@np.log(np.maximum(q,1e-12)),n*(q@q)-2*(yy@q)+n,yy[int(np.argmax(q))]])
   accumulator[variant,model,neutral,link,reg,arm]+=increment
   if variant=='modular_anchors_utility_link_uncertainty' and model=='transfer' and neutral=='measured' and link=='separate':
    decomposition[reg,arm,'equal_revealed_code' if a==b else 'different_revealed_code']+=increment
    if primary_branch is None and mid==family_menus[0]['menu_id']:primary_branch=dict(menu_id=mid,regime=reg,arm=arm,category_index=j,A_state=a,B_state=b,probabilities=q.tolist(),counts=yy.tolist(),scope='400-draw calibrated final-choice probabilities; same independently frozen bank as main score')
 with gzip.open(R2/'results/final_choice_predictions.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line);j=[c['category'] for c in lookup[r['menu_id']]['categories']].index(r['revealed_category'])
   for case in r['cases']:accumulate('point',r['model'],r['neutral'],r['choice_link'],r['regime'],r['menu_id'],j,case['A_state'],case['B_state'],case['probabilities'])
 with gzip.open(R2/'link_uncertainty/final_choice_uncertainty.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line)
   for case in r['cases']:accumulate(r['scope']+'_utility_link_uncertainty',r['model'],r['neutral'],r['link'],r['regime'],r['menu_id'],case['category_index'],case['A_state'],case['B_state'],case['probability_mean'])
 oldB=read(REPO/'results/full_consequence_v2/B_BT.json')
 for m in menus:
  for model,neutral in itertools.product(['transfer','singleton','weakened','mean'],['measured','zero']):
   ex=point_cache[m['menu_id'],model,neutral,'forced']
   for j,a,b in itertools.product(range(3),repeat=3):
    q=R.final_probabilities(ex['conditional'][j][a],ex['conditional'][j][b],'forced',dict(lambda_forced=1,position_forced=oldB['position']));accumulate('archived_unit_B_forced_benchmark',model,neutral,'unit','forced',m['menu_id'],j,a,b,q)
 stored=rows(MAIN/'analysis/frozen_final_choice_scores.csv');finalerror=0;replayrows=[]
 for r in stored:
  key=tuple(r[k] for k in ['variant','model','neutral','choice_link','regime','arm']);s=accumulator[key];assert s[0]==int(r['n']);mm=dict(logloss=float(s[1]/s[0]),multiclass_Brier=float(s[2]/s[0]),accuracy=float(s[3]/s[0]));err=max(R.compare(mm[k],float(r[k])) for k in mm);finalerror=max(finalerror,err);replayrows.append(dict(zip(['variant','model','neutral','choice_link','regime','arm'],key),n=int(s[0]),**mm,max_error=err))
 assert len(replayrows)==208
 csvsave('study2/replayed_208_final_choice_scores.csv',replayrows);csvsave('study2/final_score_tie_convention_reconciliation.csv',[dict(regime=k[0],arm=k[1],record_type=k[2],n=int(v[0]),total_logloss=float(v[1]),total_brier=float(v[2]),correct_argmax=int(v[3]),accuracy=float(v[3]/v[0]),logloss=float(v[1]/v[0]),scope='Metric reconciliation explicitly requested by PRD B5; no new fit, hypothesis test or population inference') for k,v in decomposition.items()]);save('study2/worked_final_choice_branch.json',primary_branch);result['final_choice_saved_scores']=dict(rows=208,max_error=finalerror,argmax_ties='NumPy first maximum; no half-credit',scores_conditional_on_valid=True)
 save('study2/RESULTS.json',result);return result

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
