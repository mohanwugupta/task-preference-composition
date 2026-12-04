"""Paired endpoint multiplier intervals for held-base and D-trained panels (fits fixed)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import data as D
from run_measurement import save,load
HERE=D.HERE

def interval_case(rows,probabilities,names,seed):
 nodes=sorted({n for r in rows for n in [r['i'],r['j']]});ix={n:k for k,n in enumerate(nodes)};i=np.array([ix[r['i']] for r in rows]);j=np.array([ix[r['j']] for r in rows]);n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows]);p=np.clip(np.array(probabilities),1e-12,1-1e-12);L=-w*np.log(p)-(n-w)*np.log1p(-p);rng=np.random.default_rng(seed);ww=rng.exponential(size=(1000,len(nodes)));weights=ww[:,i]*ww[:,j];loss=weights@L.T/(weights@n)[:,None];point=L.sum(1)/n.sum();return [dict(model=name,point_logloss=float(point[k]),interval=np.percentile(loss[:,k],[2.5,97.5]).tolist()) for k,name in enumerate(names)],loss

def main():
 data=D.load();out=[]
 for k,b in enumerate(data['bases']):
  names=[];prob=[];rows=None
  for name in ['pooled','transfer','partial','A_pool','A_context']:
   pp=load(HERE/f'study1/base_transfer/{b}/{name}_PAIR_PREDICTIONS.json.gz');rows=pp;names.append(name);prob.append([r['probability'] for r in pp])
  rr,draw=interval_case(rows,prob,names,20261205+100+k);out.extend(dict(held_base=b,**r,scope='R2;endpoint-only conditional independently trained fit;no global-B uncertainty leaked across held base') for r in rr)
 save(HERE/'results/R2_GROUPED_INTERVALS.json',out);allrows=[]
 folds=sorted(p.name for p in (HERE/'study1/D_target_bank').iterdir())
 for k,fold in enumerate(folds):
  sample=load(HERE/'study1/D_target_bank'/fold/'FINAL.json');allowed=set(sample['train_ids']);test=set(sample['test_ids']);rows=[r for r in data['DH'] if {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test];models=[];prob=[]
  for folder in sorted((HERE/'study1/D_bank'/fold).iterdir()):
   if not(folder/'FINAL.json').exists():continue
   z=np.load(folder/'PREDICTIONS.npz');assert np.array_equal(z['edge_stage_ids'],[r['edge_stage_id'] for r in rows]);models.append('count::'+folder.name);prob.append(z['probabilities'])
  z=np.load(HERE/'study1/D_target_bank'/fold/'PREDICTIONS.npz')
  for name in ['kernel_raw','kernel_numeric','numeric_target','semantic_target']:models.append('target::'+name);prob.append(z[name+'_probabilities'])
  rr,draw=interval_case(rows,prob,models,20261205+200+k);allrows.extend(dict(fold=fold,**r,scope='Shared endpoint multipliers;trained measurement/readout/hyperparameters fixed;no independent-fold pooling') for r in rr)
  np.savez_compressed(HERE/'study1/D_target_bank'/fold/'ENDPOINT_SENSITIVITY.npz',names=np.array(models),logloss=draw)
 save(HERE/'results/D_MODEL_GROUPED_INTERVALS.json',allrows);print('COMPLETE',flush=True)
if __name__=='__main__':main()
