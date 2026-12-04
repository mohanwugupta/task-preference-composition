"""Frozen Study2 secondary information-seeking comparisons on grouped heldouts."""
import time,itertools
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from context import *
from policy import *

SETTINGS=[('primary_mixture','GLS','transfer','measured',32),('primary_point','GLS','transfer','measured',1),('singleton_point','GLS','singleton','measured',1),('weakened_point','GLS','weakened','measured',1),('mean_point','GLS','mean','measured',1),('zero_neutral_point','GLS','transfer','zero',1),('common_link_point','GLS','transfer','measured',1),('OLS_bridge_point','OLS','transfer','measured',1)]
CACHE={};Y=None

def inputs(setting,regime):
 global Y
 key=setting[0],regime
 if key in CACHE:return CACHE[key]
 _,bridge,model,neutral,nd=setting;scope=('forced_common' if regime=='forced' else 'optional_common') if setting[0]=='common_link_point' else ('forced' if regime=='forced' else 'optional_separate');z=np.load(HERE/f'predictions/{bridge}__{model}__{neutral}__{scope}.npz');ix=np.linspace(0,399,nd).astype(int);raw=z['point'][None] if nd==1 else z['draws'][ix];X,layout=make_tensor(raw,menus())
 if Y is None:Y=counts(behavior(),layout)
 CACHE[key]=(X,layout,Y[regime]);return CACHE[key]

def one(job):
 setting,regime,fi=job;fold=read(MAIN/'heldout_splits.json')[fi];X,layout,y=inputs(setting,regime);ids=np.array(layout['menu_ids']);train=np.isin(ids,fold['train_menu_ids']);test=np.isin(ids,fold['test_menu_ids']);assert not set(ids[train])&set(ids[test]);models=model_columns();models=models if setting[0] in ['primary_mixture','primary_point'] else {k:models[k] for k in ['category','category_magnitude_voi','combined']};rows=[]
 for model,cols in models.items():
  folder=HERE/f'information/{setting[0]}/{regime}/fold{fi:02}/{model}';marker=folder/'FIT.json';folder.mkdir(parents=True,exist_ok=True)
  if marker.exists() and (folder/'PREDICTIONS.npz').exists():fit=read(marker);q=np.load(folder/'PREDICTIONS.npz')['q']
  else:
   x=X[:,:,:,cols]
   if model in ['category','category_entropy']:x=x[:1]
   fit=fit_guard(x[:,train],y[train]);q=predict_mixture(fit,x[:,test]);save(marker,dict(fit,train_menu_ids=fold['train_menu_ids'],test_menu_ids=fold['test_menu_ids'],columns=cols,scheme=fold['scheme'],held_group=fold['held_group']));np.savez_compressed(folder/'PREDICTIONS.npz',q=q,row_indices=np.flatnonzero(test),counts=y[test])
  n=int(y[test].sum());loss=float(-np.sum(y[test]*np.log(np.maximum(q,1e-15)))/n);rows.append(dict(setting=setting[0],regime=regime,fold=fi,scheme=fold['scheme'],held_group=fold['held_group'],model=model,n=n,logloss=loss,converged=fit['converged']))
 save(HERE/f'information/{setting[0]}/{regime}/fold{fi:02}/SCORES.json',rows);return rows

def run():
 assert (HERE/'MAIN_MODEL_FREEZE.json').exists();start=time.monotonic();allrows=[];jobs=list(itertools.product(SETTINGS,['forced','optional'],range(14)))
 # Separate process per fold prevents feature caches accumulating all settings in memory.
 for setting in SETTINGS:
  batch=[j for j in jobs if j[0]==setting]
  with ProcessPoolExecutor(max_workers=4) as ex:
   for f in as_completed([ex.submit(one,j) for j in batch]):allrows.extend(f.result())
  save(HERE/'results/INFORMATION_FOLD_SCORES.json',allrows);print(json.dumps(dict(event='information_setting_complete',setting=setting[0],score_rows=len(allrows),seconds=time.monotonic()-start)),flush=True)
 aggregate=[]
 for setting,regime,scheme,model in sorted({tuple(r[k] for k in ['setting','regime','scheme','model']) for r in allrows}):
  rr=[r for r in allrows if (r['setting'],r['regime'],r['scheme'],r['model'])==(setting,regime,scheme,model)];n=sum(r['n'] for r in rr);aggregate.append(dict(setting=setting,regime=regime,scheme=scheme,model=model,n=n,logloss=sum(r['n']*r['logloss'] for r in rr)/n))
 save(HERE/'results/INFORMATION_AGGREGATE_SCORES.json',aggregate);print('INFORMATION_FITS_COMPLETE',flush=True)
if __name__=='__main__':run()
