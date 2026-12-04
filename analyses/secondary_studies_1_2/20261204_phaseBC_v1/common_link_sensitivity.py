"""Retain both independently calibrated link policies without retuning main utilities."""
import itertools
import numpy as np
from context import *
from policy import *
from run_choices import init,conditional,probability

def run():
 ms=menus();splits=read(MAIN/'heldout_splits.json');inf=[];choice=[]
 for reg in ['forced','optional']:
  scope='forced_common' if reg=='forced' else 'optional_common';z=np.load(HERE/f'predictions/GLS__transfer__measured__{scope}.npz');X,layout=make_tensor(z['draws'][np.linspace(0,399,32).astype(int)],ms);y=counts(behavior(),layout)[reg];ids=np.array(layout['menu_ids'])
  for fi,fold in enumerate(splits):
   tr=np.isin(ids,fold['train_menu_ids']);te=np.isin(ids,fold['test_menu_ids'])
   for model in ['category_behavior','category_magnitude_behavior']:
    cols=model_columns()[model];folder=HERE/f'information/common_link_mixture/{reg}/fold{fi:02}/{model}';folder.mkdir(parents=True,exist_ok=True);fit=read(folder/'FIT.json') if (folder/'FIT.json').exists() else fit_guard(X[:,tr][:,:,:,cols],y[tr]);save(folder/'FIT.json',dict(fit,columns=cols,train_menu_ids=fold['train_menu_ids'],test_menu_ids=fold['test_menu_ids']));q=predict_mixture(fit,X[:,te][:,:,:,cols]);np.savez_compressed(folder/'PREDICTIONS.npz',q=q,counts=y[te],row_indices=np.flatnonzero(te));inf.append(dict(model=model,regime=reg,fold=fi,scheme=fold['scheme'],n=int(y[te].sum()),logloss=float(-np.sum(y[te]*np.log(q))/y[te].sum())))
 d=init();C=conditional(d['parts'],d['p']);ld=read(HERE/'calibration/LINK_DRAWS.json')['common'];links=[ld[i] for i in np.linspace(0,399,32).astype(int)];q=probability(C,d['keys'],links);y=d['Y']
 for reg,arm in itertools.product(['forced','optional'],['self','random']):
  mask=np.array([k[0]==reg and k[1]==arm for k in d['keys']]);n=int(y[mask].sum());choice.append(dict(model='independently_revised_common_EU',regime=reg,arm=arm,n=n,planned=23040,logloss=float(-np.sum(y[mask]*np.log(np.maximum(q[mask],1e-15)))/n),accuracy=float(y[mask][np.arange(sum(mask)),np.argmax(q[mask],1)].sum()/n),scope='Independent common sensitivity/decline/position;all32joint source/new-calibration/link draw IDs shared'))
 save(HERE/'results/COMMON_LINK_INFORMATION_SENSITIVITY.json',inf);save(HERE/'results/COMMON_LINK_CHOICE_SENSITIVITY.json',choice);np.savez_compressed(HERE/'choices/COMMON_LINK_PREDICTIONS.npz',q=q,counts=y);print('COMMON_LINK_SENSITIVITY_COMPLETE',flush=True)
if __name__=='__main__':run()
