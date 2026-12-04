"""Collect independent source,block-refit and final-choice paired prediction sensitivities."""
import itertools
from collections import defaultdict
import numpy as np
from context import *
from policy import behavior
from information_inference import blocks,bootstrap_weights,MODELS,CONTRASTS

def source_intervals():
 L=0.;N=0.
 for reg in ['forced','optional']:
  z=np.load(HERE/f'information/{reg}_SOURCE_DRAW_BLOCK_LOSSES.npz');L=L+z['loss'];N=N+z['n']
 _,_,_,groups=blocks();boot=[]
 for b in range(1000):
  w=bootstrap_weights(b,groups);boot.append((L[:,b%400]@w)/(N@w))
 boot=np.array(boot);out=[]
 for a,b in CONTRASTS:
  i,j=MODELS.index(a),MODELS.index(b);out.append(dict(baseline=a,alternative=b,conditional_source_plus_block_percentiles=np.percentile(boot[:,j]-boot[:,i],[2.5,97.5]).tolist(),qualification='Fixed fitted policy coefficients evaluated at coherent single utility/link draws,with linked-block resampling. This conditional estimator-distribution sensitivity differs from log loss of the marginalized32-draw prediction;not a replacement confidence interval or fitted-model posterior.'))
 save(HERE/'results/SOURCE_POLICY_SENSITIVITY.json',out)

def refit_intervals():
 rr=[]
 for p in sorted((HERE/'information/block_refits').glob('rep*.json.gz')):
  r=read(p);loss={m:0. for m in MODELS};n={m:0 for m in MODELS}
  for x in r['records']:loss[x['model']]+=x['total_loss'];n[x['model']]+=x['n']
  rr.append([loss[m]/n[m] for m in MODELS])
 assert len(rr)==100;rr=np.array(rr);out=[]
 for a,b in CONTRASTS:
  i,j=MODELS.index(a),MODELS.index(b);out.append(dict(baseline=a,alternative=b,refitted_policy_percentiles=np.percentile(rr[:,j]-rr[:,i],[2.5,97.5]).tolist(),replicates=100,heldout_scheme='Primary pair holdout;both regimes linked. Other14fold scores retained but bundle refit uncertainty not asserted.'))
 save(HERE/'results/REFITTED_POLICY_SENSITIVITY.json',out);np.savez_compressed(HERE/'information/POLICY_REFIT_SCORE_ARRAYS.npz',models=np.array(MODELS),scores=rr)

def final_choice_intervals():
 from run_choices import init
 d=init();rows,ids,bi,groups=blocks();models=['original_frozen_EU']+[r['model'] for r in read(HERE/'choices/forced/self/fold00/SCORES.json')];models=list(dict.fromkeys(models));nkeys=len(d['keys']);Q={m:np.empty((nkeys,3)) for m in models if m!='original_frozen_EU'};covered=np.zeros(nkeys,bool)
 for folder in (HERE/'choices').glob('*/*/fold??'):
  scores=read(folder/'SCORES.json')
  if scores[0]['scheme']!='pair':continue
  z=np.load(folder/'PREDICTIONS.npz');idx=z['row_indices'];covered[idx]=True
  for m in Q:Q[m][idx]=z[m]
 assert covered.all();old={};by={m['menu_id']:m for m in menus()}
 with gzip.open(REPO/'artifacts/information_seeking/round2_20261202_v1/results/final_choice_predictions.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line)
   if r['model']!='transfer' or r['neutral']!='measured' or r['choice_link']!='separate':continue
   j=[c['category'] for c in by[r['menu_id']]['categories']].index(r['revealed_category'])
   for c in r['cases']:old[r['regime'],r['menu_id'],j,c['A_state'],c['B_state']]=np.pad(c['probabilities'],(0,3-len(c['probabilities'])))
 Q['original_frozen_EU']=np.array([old[k[0],d['ms'][k[2]]['menu_id'],k[3],k[4],k[5]] for k in d['keys']]);scope=[(r,a) for r,a in itertools.product(['forced','optional'],['self','random'])];L=np.zeros((4,len(models),3840));N=np.zeros((4,3840));coverage=np.zeros((4,3840))
 for r,key in d['lookup']:
  s=scope.index((r['regime'],r['arm']));b=bi[r['draw_id']];coverage[s,b]+=1
  if r['final_choice'] not in ['A','B','DECLINE']:continue
  j=['A','B','DECLINE'].index(r['final_choice']);N[s,b]+=1;idx=d['key_ix'][key]
  for k,m in enumerate(models):L[s,k,b]-=np.log(max(Q[m][idx,j],1e-15))
 for r in d['missing']:coverage[scope.index((r['regime'],r['arm'])),bi[r['draw_id']]]+=1
 out=[];contrasts=[('original_frozen_EU','independently_revised_EU'),('independently_revised_EU','zero_position_EU'),('independently_revised_EU','EU_train_position')]+[('EU_train_position',m) for m in ['revealed_only','worst_case','probability_weighting','revelation_overweighting','reference_dependent','tie_sensitive']]
 for s,(reg,arm) in enumerate(scope):
  point=L[s].sum(1)/N[s].sum();bt=[]
  for b in range(1000):
   w=bootstrap_weights(b+20000,groups);bt.append((L[s]@w)/(N[s]@w))
  bt=np.array(bt)
  for a,b in contrasts:
   i,j=models.index(a),models.index(b);dd=point[j]-point[i];delta=bt[:,j]-bt[:,i];p=float((1+sum(abs(delta-dd)>=abs(dd)))/1001);out.append(dict(regime=reg,arm=arm,baseline=a,alternative=b,loss_difference=float(dd),linked_block_percentiles=np.percentile(delta,[2.5,97.5]).tolist(),approximate_centered_p=p,n=int(N[s].sum()),planned=int(coverage[s].sum()),scope='Conditional on training fits/calibration mixture;all24trial histories/order/regime blocks paired. No heldout model retuning.'))
  group=[r for r in out if r['regime']==reg and r['arm']==arm];order=np.argsort([r['approximate_centered_p'] for r in group]);adj=0.
  for rank,k in enumerate(order):adj=max(adj,min(1.,(len(group)-rank)*group[k]['approximate_centered_p']));group[k]['Holm_exploratory_family_p']=adj
 save(HERE/'results/FINAL_CHOICE_PAIRED_INTERVALS.json',out);np.savez_compressed(HERE/'choices/PAIRED_BLOCK_LOSSES.npz',models=np.array(models),scopes=np.array(scope),loss=L,n=N,planned=coverage)
 print('FINAL_CHOICE_INTERVALS_COMPLETE',flush=True)
if __name__=='__main__':
 import sys
 if '--refits' in sys.argv:refit_intervals()
 else:source_intervals();final_choice_intervals()
