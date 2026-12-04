"""50 predeclared B-only selection refits; no D observations are loaded."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import expit
import measurement as M
import selection as S
from run_measurement import HERE,PLAN,source,configs,save,load

def draw_job(draw):
 path=HERE/f'study1/selection_refits/draw{draw:03}.json.gz'
 if path.exists():return load(path)
 nodes,bases,rows,anchor=source();truth=load(HERE/'study1/B_selected.json');d=M.Dataset(nodes,bases,rows,anchor=anchor);p=M.predict(d,truth,rows);rng=np.random.default_rng(20261204+100000+draw);sim=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(rows,p)];cfgs=configs();folds=json.loads((PLAN/'study1/B_SPLITS.json').read_text())['outer'];loss=np.zeros((len(cfgs),5));weight=np.zeros_like(loss);summary=[]
 for f in folds:
  k=f['fold'];tr=[r for r in sim if r['edge_stage_id'] in set(f['train'])];vv=[r for r in sim if r['edge_stage_id'] in set(f['test'])];ds=M.Dataset(nodes,bases,tr,anchor=anchor);warm={}
  for ci,c in enumerate(cfgs):
   kk=c['mode'],c['tau'];fit=M.fit(ds,c['alpha'],c['mode'],c['tau'],warm=warm.get(kk));warm[kk]=fit['theta'];met=M.metrics(vv,M.predict(ds,fit,vv));loss[ci,k]=met['logloss'];weight[ci,k]=met['n'];summary.append(dict(fold=k,configuration=c,objective=fit['objective'],theta=fit['theta'],converged=fit['converged']))
 choose=S.select(cfgs,loss,weight);c=choose['configuration'];full=M.fit(M.Dataset(nodes,bases,sim,anchor=anchor),c['alpha'],c['mode'],c['tau']);out=dict(draw=draw,selection=choose,full_fit=full,fold_fits=summary,simulation_truth='selected B-only alpha1 no-position fit',B_only=True,seed=20261204+100000+draw);save(path,out);return dict(draw=draw,configuration=c)

def main():
 start=time.monotonic();result=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  fs=[ex.submit(draw_job,d) for d in range(50)]
  for k,f in enumerate(as_completed(fs),1):result.append(f.result());print(json.dumps(dict(selection_draws_finished=k,total=50,seconds=time.monotonic()-start)),flush=True)
 # Always load saved summaries;resumed jobs and fresh jobs have different compact return shapes.
 result=[dict(draw=d,configuration=load(HERE/f'study1/selection_refits/draw{d:03}.json.gz')['selection']['configuration']) for d in range(50)];save(HERE/'results/B_SELECTION_STABILITY.json',dict(draws=result,refits=50,simulation='Conditional parametric bootstrap of B only;repeats final5-fold selection;not all nested outer-estimator performance evaluation',D_used=False));print('COMPLETE',flush=True)
if __name__=='__main__':main()
