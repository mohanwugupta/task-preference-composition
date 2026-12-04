"""Paired linked-block uncertainty and source-draw propagation for four frozen comparisons."""
from collections import defaultdict
import itertools,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import softmax
from context import *
from policy import *
from run_information import inputs,SETTINGS
MODELS=['without_magnitude','combined','without_voi','category_voi','category_behavior','category_magnitude_voi','magnitude_likelihood']
CONTRASTS=[('without_magnitude','combined'),('without_voi','combined'),('category_voi','category_behavior'),('category_magnitude_voi','magnitude_likelihood')]
CACHE=None

def blocks():
 rows=behavior();ids=sorted({r['draw_id'] for r in rows});bi={k:i for i,k in enumerate(ids)};families={r['draw_id']:r['family'] for r in rows};groups={f:np.array([bi[k] for k in ids if families[k]==f]) for f in sorted(set(families.values()))};assert len(ids)==3840 and len(groups)==20
 return rows,ids,bi,groups

def bootstrap_weights(rep,groups):
 rng=np.random.default_rng(20261206+rep);weights=np.zeros(3840,int)
 for indices in groups.values():weights+=np.bincount(rng.choice(indices,len(indices)),minlength=3840)
 return weights

def original_predictions():
 ms=menus();_,layout=make_tensor(np.zeros((1,640,3,12)),ms);Q={r:{m:np.empty((3840,3)) for m in MODELS} for r in ['forced','optional']};split=read(MAIN/'heldout_splits.json')
 for fi,f in enumerate(split):
  if f['scheme']!='pair':continue
  for regime,model in itertools.product(Q,MODELS):
   z=np.load(HERE/f'information/primary_mixture/{regime}/fold{fi:02}/{model}/PREDICTIONS.npz');Q[regime][model][z['row_indices']]=z['q']
 return Q,layout

def run_conditional():
 rows,ids,bi,groups=blocks();Q,layout=original_predictions();ri={(mid,tuple(order)):i for i,(mid,order) in enumerate(zip(layout['menu_ids'],layout['orders']))};N=np.zeros(3840,int);L=np.zeros((len(MODELS),3840));valid=[]
 for r in rows:
  if r['arm']!='self' or r['acquisition'] not in ['1','2','3']:continue
  i=ri[r['menu_id'],tuple(r['order'])];b=bi[r['draw_id']];j=int(r['acquisition'])-1;N[b]+=1;valid.append((r,i,b,j))
  for k,m in enumerate(MODELS):L[k,b]-=np.log(max(Q[r['regime']][m][i,j],1e-15))
 point=L.sum(1)/N.sum();out=[];boot=[]
 for rep in range(1000):
  w=bootstrap_weights(rep,groups);boot.append((L@w)/(N@w))
 boot=np.array(boot);familyL=np.array([L[:,idx].sum(1) for idx in groups.values()]).T;familyN=np.array([N[idx].sum() for idx in groups.values()]);rng=np.random.default_rng(20261207);fb=np.array([np.sum(familyL[:,k],1)/np.sum(familyN[k]) for k in rng.integers(0,20,size=(1000,20))])
 for a,b in CONTRASTS:
  i,j=MODELS.index(a),MODELS.index(b);d=point[j]-point[i];delta=boot[:,j]-boot[:,i];p=float((1+np.sum(abs(delta-d)>=abs(d)))/1001);out.append(dict(baseline=a,alternative=b,loss_difference=float(d),linked_block_percentiles=np.percentile(delta,[2.5,97.5]).tolist(),family_resampling_percentiles=np.percentile(fb[:,j]-fb[:,i],[2.5,97.5]).tolist(),approximate_centered_p=p,interpretation='Finite-inventory conditional prediction uncertainty;20families overlap semantic categories;not20independent populations'))
 order=np.argsort([r['approximate_centered_p'] for r in out]);adj=0
 for rank,k in enumerate(order):adj=max(adj,min(1.,(4-rank)*out[k]['approximate_centered_p']));out[k]['Holm4_p']=adj
 save(HERE/'results/FOUR_INFORMATION_COMPARISONS.json',out);np.savez_compressed(HERE/'information/BLOCK_LOSS_ARRAYS.npz',models=np.array(MODELS),loss=L,n=N,bootstrap=boot,family_bootstrap=fb)
 # Exact source-draw conditional policies,not softmax of averaged utility.
 for regime in ['forced','optional']:
  target=HERE/f'information/{regime}_SOURCE_DRAW_BLOCK_LOSSES.npz'
  if target.exists():continue
  path=HERE/f'predictions/GLS__transfer__measured__{"forced" if regime=="forced" else "optional_separate"}.npz';z=np.load(path);raw=z['draws'];qbank=np.empty((len(MODELS),400,3840,3));splits=read(MAIN/'heldout_splits.json')
  for start in range(0,400,20):
   X,_=make_tensor(raw[start:start+20],ms=menus())
   for fi,f in enumerate(splits):
    if f['scheme']!='pair':continue
    for k,m in enumerate(MODELS):
     folder=HERE/f'information/primary_mixture/{regime}/fold{fi:02}/{m}';fit=read(folder/'FIT.json');idx=np.load(folder/'PREDICTIONS.npz')['row_indices'];x=X[:,idx][:,:,:,fit['columns']];xx=(x-fit['mean'])/fit['scale'];qbank[k,start:start+20][:,idx]=softmax(xx@np.array(fit['beta']),2)
  losses=np.zeros((len(MODELS),400,3840));nn=np.zeros(3840,int)
  for r,i,b,j in valid:
   if r['regime']!=regime:continue
   nn[b]+=1;losses[:,:,b]-=np.log(np.maximum(qbank[:,:,i,j],1e-15))
  np.savez_compressed(target,models=np.array(MODELS),loss=losses,n=nn);print(json.dumps(dict(source_uncertainty_regime_complete=regime)),flush=True)
 print('INFORMATION_CONDITIONAL_INFERENCE_COMPLETE',flush=True)

REFIT=None
def refit(rep):
 global REFIT
 if REFIT is None:
  rows,ids,bi,groups=blocks();_,layout=make_tensor(np.zeros((1,640,3,12)),menus());ri={(mid,tuple(order)):i for i,(mid,order) in enumerate(zip(layout['menu_ids'],layout['orders']))};X={reg:inputs(SETTINGS[0],reg)[0] for reg in ['forced','optional']};REFIT=rows,bi,groups,ri,X,layout
 rows,bi,groups,ri,X,layout=REFIT;path=HERE/f'information/block_refits/rep{rep:03}.json.gz'
 if path.exists():return read(path)
 w=bootstrap_weights(rep+10000,groups);yy={reg:np.zeros((3840,3),int) for reg in X}
 for r in rows:
  if r['arm']=='self' and r['acquisition'] in ['1','2','3']:yy[r['regime']][ri[r['menu_id'],tuple(r['order'])],int(r['acquisition'])-1]+=w[bi[r['draw_id']]]
 ids=np.array(layout['menu_ids']);out=[]
 for regime in X:
  for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
   if f['scheme']!='pair':continue
   tr=np.isin(ids,f['train_menu_ids']);te=np.isin(ids,f['test_menu_ids'])
   for model in MODELS:
    old=read(HERE/f'information/primary_mixture/{regime}/fold{fi:02}/{model}/FIT.json');x=X[regime][:,:,:,old['columns']];from fast_mixture import fit_fixed_transform
    fit=fit_fixed_transform(x[:,tr],yy[regime][tr],old);q=predict_mixture(fit,x[:,te]);out.append(dict(regime=regime,fold=fi,model=model,fit=fit,n=int(yy[regime][te].sum()),total_loss=float(-np.sum(yy[regime][te]*np.log(np.maximum(q,1e-15))))))
 save(path,dict(rep=rep,records=out,weights=w.tolist()));return dict(rep=rep)

def run_refits():
 assert (HERE/'PREDICTION_BANK_SEAL.json').exists();start=time.monotonic();done=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for n,f in enumerate(as_completed([ex.submit(refit,k) for k in range(100)]),1):
   done.append(f.result()['rep'])
   if n%5==0:print(json.dumps(dict(refits=n,total=100,seconds=time.monotonic()-start)),flush=True)
 save(HERE/'results/POLICY_REFIT_COMPLETION.json',dict(replicates=100,linked_blocks=3840,primary_models=MODELS,paired_regimes=True,source_draws=32,source_hyperparameters_not_retuned=True));print('POLICY_REFITS_COMPLETE',flush=True)
if __name__=='__main__':
 import sys
 run_refits() if '--refits' in sys.argv else run_conditional()
