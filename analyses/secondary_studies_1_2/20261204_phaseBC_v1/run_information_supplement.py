"""Frozen standalone-scale model and128-draw numerical integration sensitivity."""
import itertools
import numpy as np
from context import *
from policy import *

def run():
 ms=menus();stand=np.load(HERE/'predictions/STANDALONE_MAGNITUDES.npz');splits=read(MAIN/'heldout_splits.json');out=[];mc=[]
 for regime in ['forced','optional']:
  path=HERE/f'predictions/GLS__transfer__measured__{"forced" if regime=="forced" else "optional_separate"}.npz';raw=np.load(path)['draws'];ix=np.linspace(0,399,32).astype(int);f=raw[ix].copy();f[:,:,:,0]=stand['draws'][ix,:,:,0];f[:,:,:,11]=stand['draws'][ix,:,:,1];X,layout=make_tensor(f,ms);y=counts(behavior(),layout)[regime];ids=np.array(layout['menu_ids'])
  for fi,fold in enumerate(splits):
   tr=np.isin(ids,fold['train_menu_ids']);te=np.isin(ids,fold['test_menu_ids']);cols=list(range(7))+[7,18];folder=HERE/f'information/standalone_mixture/{regime}/fold{fi:02}';folder.mkdir(parents=True,exist_ok=True)
   if (folder/'FIT.json').exists():fit=read(folder/'FIT.json')
   else:fit=fit_guard(X[:,tr][:,:,:,cols],y[tr]);save(folder/'FIT.json',dict(fit,columns=cols,train_menu_ids=fold['train_menu_ids'],test_menu_ids=fold['test_menu_ids'],unit_scope='Consequence magnitude A units;activity-magnitude B units has its own coefficient'))
   q=predict_mixture(fit,X[:,te][:,:,:,cols]);np.savez_compressed(folder/'PREDICTIONS.npz',q=q,row_indices=np.flatnonzero(te),counts=y[te]);out.append(dict(setting='standalone_mixture',regime=regime,fold=fi,scheme=fold['scheme'],model='category_standalone_and_activity_magnitudes',n=int(y[te].sum()),logloss=float(-np.sum(y[te]*np.log(q))/y[te].sum())))
  del X
  ids128=np.linspace(0,399,128).astype(int);Q={}
  for fi,fold in enumerate(splits):
   te=np.isin(ids,fold['test_menu_ids'])
   for model in model_columns():Q[fi,model]=np.zeros((sum(te),3))
  for start in range(0,128,16):
   XX,_=make_tensor(raw[ids128[start:start+16]],ms)
   for fi,fold in enumerate(splits):
    te=np.isin(ids,fold['test_menu_ids'])
    for model in model_columns():
     fit=read(HERE/f'information/primary_mixture/{regime}/fold{fi:02}/{model}/FIT.json');cols=fit['columns'];Q[fi,model]+=16/128*predict_mixture(fit,XX[:,te][:,:,:,cols])
  for (fi,model),q in Q.items():
   te=np.isin(ids,splits[fi]['test_menu_ids']);base=next(r for r in read(HERE/'results/INFORMATION_FOLD_SCORES.json') if r['setting']=='primary_mixture' and r['regime']==regime and r['fold']==fi and r['model']==model);n=int(y[te].sum());loss=float(-np.sum(y[te]*np.log(q))/n);mc.append(dict(regime=regime,fold=fi,scheme=splits[fi]['scheme'],model=model,n=n,logloss_32=base['logloss'],logloss_128=loss,difference_128_minus32=loss-base['logloss']));p=HERE/f'information/MC128/{regime}/fold{fi:02}';p.mkdir(parents=True,exist_ok=True);np.savez_compressed(p/(model+'.npz'),q=q,row_indices=np.flatnonzero(te),counts=y[te])
  print(json.dumps(dict(supplement_regime_complete=regime)),flush=True)
 save(HERE/'results/STANDALONE_INFORMATION_SCORES.json',out);save(HERE/'results/MC128_SENSITIVITY.json',mc);print('INFORMATION_SUPPLEMENT_COMPLETE',flush=True)
if __name__=='__main__':run()
