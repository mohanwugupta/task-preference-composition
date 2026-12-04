"""Final-choice metrics,first-argmax/half-credit sensitivity and tie-model rank."""
import itertools,csv
from collections import defaultdict
import numpy as np
from context import *
from run_choices import init,conditional,probability

def run():
 d=init();allrows=read(HERE/'results/CHOICE_FOLD_SCORES.json');aggregate=[];half=[];ranks=[]
 for (regime,arm,scheme,model) in sorted({tuple(r[k] for k in ['regime','arm','scheme','model']) for r in allrows}):
  rr=[r for r in allrows if (r['regime'],r['arm'],r['scheme'],r['model'])==(regime,arm,scheme,model)];n=sum(r['n'] for r in rr);aggregate.append(dict(regime=regime,arm=arm,scheme=scheme,model=model,n=n,planned=sum(r['planned'] for r in rr),**{k:sum(r['n']*r[k] for r in rr)/n for k in ['logloss','brier','accuracy']}))
 for path in sorted((HERE/'choices').glob('*/*/fold??')):
  meta=read(path/'SCORES.json');z=np.load(path/'PREDICTIONS.npz');y=z['counts'];n=y.sum();params=read(path/'PARAMETERS.json')
  for name in z.files:
   if name in ['counts','planned','row_indices']:continue
   q=z[name];ties=np.isclose(q,q.max(1,keepdims=True),atol=1e-12,rtol=0);credit=ties/ties.sum(1,keepdims=True);half.append(dict(regime=meta[0]['regime'],arm=meta[0]['arm'],fold=meta[0]['fold'],scheme=meta[0]['scheme'],model=name,n=int(n),first_argmax_accuracy=float(y[np.arange(len(y)),np.argmax(q,1)].sum()/n),half_credit_accuracy=float((y*credit).sum()/n),predicted_tied_rows=int(sum(ties.sum(1)>1))))
  # Prediction-Jacobian rank concerns separate identifiability of t and label default.
  fi=meta[0]['fold'];fold=read(MAIN/'heldout_splits.json')[fi];keys=[k for k in d['keys'] if k[0]==meta[0]['regime'] and k[1]==meta[0]['arm'] and d['ms'][k[2]]['menu_id'] in fold['train_menu_ids']];C=conditional(d['parts'],d['p']);t=params['tie_sensitive']['t'];a=params['tie_sensitive']['default_A'];beta=params['position']['value'];eps=1e-5;J=[]
  for k in range(2):
   lo=[t,a];hi=[t,a];lo[k]-=eps;hi[k]+=eps;J.append(((probability(C,keys,d['links'],position=beta,tie=hi)-probability(C,keys,d['links'],position=beta,tie=lo))/(2*eps)).ravel())
  sv=np.linalg.svd(np.column_stack(J),compute_uv=False);rank=int(sum(sv>max(sv[0]*1e-9,1e-12)));ranks.append(dict(regime=meta[0]['regime'],arm=meta[0]['arm'],fold=fi,rank=rank,singular_values=sv.tolist(),condition=None if sv[-1]<1e-15 else float(sv[0]/sv[-1]),t=t,default_A=a,separate_parameters_identified=bool(rank==2 and sv[-1]>sv[0]/1e4),scope='Local prediction-Jacobian rank under frozen calibration;not external mechanism identification'))
 save(HERE/'results/CHOICE_AGGREGATE_SCORES.json',aggregate);save(HERE/'results/FIRST_ARGMAX_VS_HALF_CREDIT.json',half);save(HERE/'results/TIE_MODEL_IDENTIFIABILITY.json',ranks)
 old=list(csv.DictReader((MAIN/'analysis/frozen_final_choice_scores.csv').open()));save(HERE/'results/ORIGINAL_FROZEN_FINAL_SCORES_UNCHANGED.json',old);print('CHOICE_SUMMARIES_COMPLETE',flush=True)
if __name__=='__main__':run()
