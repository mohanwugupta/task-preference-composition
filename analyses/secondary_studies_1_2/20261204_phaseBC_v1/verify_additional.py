"""Supplementary score checks,all bootstrap status records and fixed independent objective probes."""
import re,sys
import numpy as np
from context import *
from policy import make_tensor,counts,behavior,mixture_objective
from information_inference import bootstrap_weights,blocks,SETTINGS
from run_information import inputs

def main():
 worst=0.;cases=0
 for r in read(HERE/'results/MC128_SENSITIVITY.json'):
  folder=HERE/f'information/MC128/{r["regime"]}/fold{r["fold"]:02}';z=np.load(folder/(r['model']+'.npz'));loss=float(-np.sum(z['counts']*np.log(np.maximum(z['q'],1e-15)))/z['counts'].sum());worst=max(worst,abs(loss-r['logloss_128']));assert abs(loss-r['logloss_128'])<1e-10;cases+=1
 for r in read(HERE/'results/STANDALONE_INFORMATION_SCORES.json'):
  z=np.load(HERE/f'information/standalone_mixture/{r["regime"]}/fold{r["fold"]:02}/PREDICTIONS.npz');loss=float(-np.sum(z['counts']*np.log(z['q']))/z['counts'].sum());assert abs(loss-r['logloss'])<1e-10;cases+=1
 for r in read(HERE/'results/COMMON_LINK_INFORMATION_SENSITIVITY.json'):
  z=np.load(HERE/f'information/common_link_mixture/{r["regime"]}/fold{r["fold"]:02}/{r["model"]}/PREDICTIONS.npz');loss=float(-np.sum(z['counts']*np.log(z['q']))/z['counts'].sum());assert abs(loss-r['logloss'])<1e-10;cases+=1
 # Every saved optimizer result is finite/converged;probe original and accelerated epochs separately.
 records=0;files=sorted((HERE/'information/block_refits').glob('rep*.json.gz'));assert len(files)==100
 for p in files:
  rr=read(p);assert len(rr['records'])==140
  for r in rr['records']:
   assert r['fit']['converged'] and np.isfinite(r['fit']['beta']).all() and np.isfinite(r['fit']['objective_sum']);records+=1
 assert records==14000
 rows,ids,bi,groups=blocks();_,layout=make_tensor(np.zeros((1,640,3,12)),menus());ri={(mid,tuple(order)):k for k,(mid,order) in enumerate(zip(layout['menu_ids'],layout['orders']))};mids=np.array(layout['menu_ids']);maxobj=0.;objectives=0
 for rep in [0,99]:
  record=read(HERE/f'information/block_refits/rep{rep:03}.json.gz');w=bootstrap_weights(rep+10000,groups);assert record['weights']==w.tolist();Y={reg:np.zeros((3840,3),int) for reg in ['forced','optional']}
  for r in rows:
   if r['arm']=='self' and r['acquisition'] in ['1','2','3']:Y[r['regime']][ri[r['menu_id'],tuple(r['order'])],int(r['acquisition'])-1]+=w[bi[r['draw_id']]]
  for reg in ['forced','optional']:
   X,_,_=inputs(SETTINGS[0],reg)
   for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
    if f['scheme']!='pair':continue
    r=next(r for r in record['records'] if r['regime']==reg and r['fold']==fi and r['model']=='combined');original=read(HERE/f'information/primary_mixture/{reg}/fold{fi:02}/combined/FIT.json');tr=np.isin(mids,f['train_menu_ids']);fit=r['fit'];x=X[:,tr][:,:,:,original['columns']];z=(x-fit['mean'])/fit['scale'];objective,_=mixture_objective(np.array(fit['beta']),z,Y[reg][tr],1.);err=abs(objective-fit['objective_sum']);assert err<1e-7;maxobj=max(maxobj,err);objectives+=1
 # Conservation of every planned/valid response,including missing acquisition.
 disposition=read(HERE/'results/FINAL_CHOICE_DISPOSITIONS.json');rr=[r for r in disposition if r['group']=='equal_codes'];assert sum(r['planned'] for r in rr)==92160 and sum(r['valid'] for r in rr)==91731;forced=[r for r in rr if r['regime']=='forced'];assert sum(r['invalid'] for r in forced)==428 and sum(r['indifferent'] for r in forced)==380
 for p in (HERE/'choices').glob('*/*/fold??/SCORES.json'):
  for r in read(p):assert r['planned']>=r['n']
 # Main frozen posterior probabilities,not an imputed value bank,remain hash-identical.
 seal=read(HERE/'PREDICTION_BANK_SEAL.json');assert all(sha(HERE/p)==v for p,v in seal['sha256'].items());missing=[]
 for p in HERE.glob('*.md'):
  for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if '://' not in target and not target.startswith('#') and not(p.parent/target.split('#')[0]).exists():missing.append((p.name,target))
 assert not missing,missing
 print(json.dumps(dict(status='PASS',supplementary_scores_checked=cases,maximum_score_error=worst,all_bootstrap_parameter_records=records,all_converged=True,independent_bootstrap_objective_probes=objectives,maximum_probed_objective_error=maxobj,bootstrap_probes='Combined model,all20pair/regime cases forrep0(original gradient)andrep99(accelerated gradient);not all14000objectives individually recomputed',planned_trials=92160,valid_finals=91731,forced_invalid=428,forced_indifferent=380,all_prediction_hashes_match=True,local_report_links_pass=True,new_API_calls=0),indent=2))
if __name__=='__main__':main()
