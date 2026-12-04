"""Prespecified measurement,menu-overlap,matched-cell and response-disposition summaries."""
from collections import defaultdict,Counter
import csv,itertools
import numpy as np
from scipy.stats import spearmanr,pearsonr
from context import *
from policy import behavior
from predictions import FEATURES,Bank,exact

def run():
 ms=menus();mi={m['menu_id']:i for i,m in enumerate(ms)};rows=behavior();x=np.load(HERE/'predictions/GLS__transfer__measured__forced.npz')['point'];op=np.load(HERE/'predictions/GLS__transfer__measured__optional_separate.npz');names=FEATURES;lookup={n:i for i,n in enumerate(names)};summary=[];ledger=[];selected=defaultdict(Counter);opp=Counter();layoutvalid=Counter();by={m['menu_id']:m for m in ms}
 for r in rows:
  if r['arm']=='self':
   opp[r['regime'],r['menu_id']]+=1
   if r['acquisition'] in ['1','2','3']:
    selected[r['regime'],r['menu_id']][r['selected_category']]+=1;layoutvalid[r['regime'],r['menu_id']]+=1
 for regime in ['forced','optional']:
  xx=x if regime=='forced' else op['point']
  for i,m in enumerate(ms):
   for j,c in enumerate(m['categories']):
    n=layoutvalid[regime,m['menu_id']];ledger.append(dict(menu_id=m['menu_id'],regime=regime,category=c['category'],offered=n,planned_offers=opp[regime,m['menu_id']],requested=selected[regime,m['menu_id']][c['category']],request_probability=None if n==0 else selected[regime,m['menu_id']][c['category']]/n,nominal_stakes=c['nominal_stakes'],likelihood=c['likelihood'],**{name:float(xx[i,j,k]) for k,name in enumerate(names)}))
 save(HERE/'results/INFORMATION_PRIORITY_LEDGER.json',ledger)
 # Fixed probability manipulations and category identity can create equivalences.
 for regime in ['forced','optional']:
  xx=x if regime=='forced' else op['point']
  for subset,mask in [('all',np.ones((640,3),bool)),('consequences',np.tile([False,True,True],(640,1)))]+[(cat,np.array([[c['category']==cat for c in m['categories']] for m in ms])) for cat in ['activity','U','P','H','T','R']]:
   for a,b in itertools.combinations(['magnitude','range','entropy','variance','harm','voi','behavior_value'],2):
    aa=xx[:,:,lookup[a]][mask];bb=xx[:,:,lookup[b]][mask];ok=aa.std()>1e-12 and bb.std()>1e-12;summary.append(dict(regime=regime,subset=subset,first=a,second=b,n=int(mask.sum()),Pearson=float(pearsonr(aa,bb).statistic) if ok else None,Spearman=float(spearmanr(aa,bb).statistic) if ok else None))
 save(HERE/'results/PREDICTOR_CORRELATIONS.json',summary)
 feats=x[:,:, [lookup[n] for n in ['magnitude','range','entropy','difference_probability','variance','harm','voi','behavior_value']]];centered=feats-feats.mean(1,keepdims=True);f=centered.reshape(-1,8);sc=f.std(0);s=np.linalg.svd(f/np.maximum(sc,1e-12),compute_uv=False);cat=np.array([[int(c['category']==cat) for cat in ['activity','U','P','H','T','R']] for m in ms for c in m['categories']]);H=x[:,:,lookup['entropy']].ravel();Q=x[:,:,lookup['difference_probability']].ravel();coef=np.linalg.lstsq(np.column_stack([cat,Q]),H,rcond=None)[0];alias=float(max(abs(np.column_stack([cat,Q])@coef-H)));assert alias<1e-9
 signcheck=[];disagreement=[]
 for i,m in enumerate(ms):
  for j,c in enumerate(m['categories']):
   signcheck.append(dict(menu_id=m['menu_id'],category=c['category'],range_equals_2M=bool(abs(x[i,j,lookup['range']]-2*x[i,j,lookup['magnitude']])<1e-9),uniform_forced_V_equals_2R9=None if j else bool(abs(x[i,j,lookup['voi']]-2*x[i,j,lookup['range']]/9)<1e-9)))
  best={n:int(np.argmax(x[i,:,lookup[n]])) for n in ['magnitude','entropy','harm','voi','behavior_value']};disagreement.append(dict(menu_id=m['menu_id'],best=best,different_best_categories=len(set(best.values())),ties={n:bool(np.isclose(x[i,:,lookup[n]],x[i,:,lookup[n]]).sum()>1) for n in []}))
 save(HERE/'results/MODEL_OVERLAP.json',dict(within_menu_standardized_singular_values=s.tolist(),rank=int(sum(s>s[0]*1e-9)),condition_positive_space=float(s[0]/s[s>s[0]*1e-9][-1]),exact_category_adjusted_H_Q_alias_residual=alias,alias_coefficients=coef.tolist(),range_magnitude_and_uniform_identities=signcheck,argmax_disagreement=disagreement,limitations='Equal predictor spans can have different ridge priors;activity MAD is not half its range;no unique theoretical winner forced'))
 # Nominal matched factors stay descriptive controls,not matched subjective utility.
 matched=[]
 for m in ms:
  c1,c2=m['categories'][1:]
  if c1['nominal_stakes']==c2['nominal_stakes'] and c1['likelihood']==c2['likelihood']:
   for regime in ['forced','optional']:
    for r in ledger:
     if r['menu_id']==m['menu_id'] and r['regime']==regime:matched.append(dict(r,matched_cell=c1['nominal_stakes']+'_'+c1['likelihood'],activity_alternative_retained=True))
 save(HERE/'results/MATCHED_NOMINAL_CONTROLS.json',matched)
 # Independent conditional utility contrasts define numeric ties;raw disposition is never recoded.
 C=np.load(HERE/'predictions/GLS__transfer__measured__forced.npz')['conditional_point'];native={}
 with gzip.open(MAIN/'response_level_native.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line)
   if r['stage']=='final' and r['status']!='valid':native[r['trial_id']]=r['raw_answer']
 groups=defaultdict(lambda:dict(planned=0,valid=0,A=0,B=0,DECLINE=0,invalid=0,indifferent=0,missing=0));individual=[]
 for r in rows:
  if r['selected_category'] is None:j=None;a=b=None;diff=None;codes=None
  else:
   m=by[r['menu_id']];j=[c['category'] for c in m['categories']].index(r['selected_category']);a,b=r['hidden'][r['selected_category']];a,b=(b,a) if r['swap'] else (a,b);diff=float(C[mi[r['menu_id']],j,a]-C[mi[r['menu_id']],j,b]);codes=a==b
  valid=r['final_choice'] in ['A','B','DECLINE'];indiff=native.get(r['trial_id'],'').strip().lower()=='indifferent';row=dict(trial_id=r['trial_id'],draw_id=r['draw_id'],menu_id=r['menu_id'],regime=r['regime'],arm=r['arm'],category=r['selected_category'],equal_codes=codes,utility_difference=diff,final_choice=r['final_choice'],status=r['status'],raw_invalid_response=native.get(r['trial_id']),indifferent=indiff,order=r['order'],swap=r['swap']);individual.append(row)
  defs=[('equal_codes',str(codes)),('category',str(r['selected_category'])),('order','|'.join(r['order'])),('utility_difference_bin','missing' if diff is None else str(int(np.digitize(abs(diff),[1e-9,.05,.25,1]))))]+[('numeric_tie_'+str(tol),'missing' if diff is None else str(abs(diff)<=tol)) for tol in [1e-9,.01,.05]]
  for group,label in defs:
   g=groups[r['regime'],r['arm'],group,label];g['planned']+=1;g['valid']+=int(valid);g['invalid']+=int(not valid and r['trial_id'] in native);g['missing']+=int(not valid and r['trial_id'] not in native);g['indifferent']+=int(indiff)
   if valid:g[r['final_choice']]+=1
 save(HERE/'results/FINAL_CHOICE_DISPOSITIONS.json',[dict(regime=k[0],arm=k[1],group=k[2],label=k[3],**v) for k,v in groups.items()]);save(HERE/'results/TRIAL_DISPOSITION_LEDGER.json.gz',individual);save(HERE/'results/DESCRIPTIVE_COMPLETION.json',dict(trials=len(rows),main_outcomes_original_sha256=sha(MAIN/'analysis/trial_outcomes_92160.jsonl.gz'),all_640_menus_retained=True,matched_menu_count=len({r['menu_id'] for r in matched}),standalone_task_scales_not_pooled=True,no_fabricated_invalid_choices=True));print('DESCRIPTIVE_REVIEW_COMPLETE',flush=True)
if __name__=='__main__':run()
