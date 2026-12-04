"""D_train-only measurement selection, anchored to frozen B; never score/tune on Dheldout."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from scipy.special import expit
import data as D
import measurement as M
from run_measurement import save,load
HERE=D.HERE

def masks(data,k=5):
 edges={r['edge_stage_id']:(r['i'],r['j']) for r in data['DT']};nodes=data['ids'];fixed=set(data['B']['utilities']);original=[set(e for e in edges if int(hashlib.sha256(e.encode()).hexdigest()[:8],16)%k==f) for f in range(k)];folds=[]
 for f,test in enumerate(original):
  parent={n:n for n in nodes};anch={n:n in fixed for n in nodes}
  def find(n):
   while parent[n]!=n:parent[n]=parent[parent[n]];n=parent[n]
   return n
  def join(a,b):
   a,b=find(a),find(b)
   if a!=b:parent[b]=a;anch[a]=anch[a] or anch[b]
  for e,(a,b) in edges.items():
   if e not in test:join(a,b)
  protected=set()
  for e in sorted(test):
   a,b=edges[e];ra,rb=find(a),find(b)
   if ra!=rb and not (anch[ra] and anch[rb]):join(a,b);protected.add(e)
  if any(not anch[find(n)] for n in nodes if n not in fixed):raise RuntimeError('Unanchored D fold')
  folds.append(dict(fold=f,train=sorted(set(edges)-(test-protected)),test=sorted(test-protected),protected=sorted(protected)))
 return folds

def job(args):
 name,fold,alpha=args;data=D.load();B=load(HERE/f'study1/B_{name}.json');fixed=dict(zip(B['nodes'],B['utilities']));allow=None if fold is None else set(fold['train']);rr=data['DT'] if allow is None else [r for r in data['DT'] if r['edge_stage_id'] in allow];ds=M.Dataset(data['ids'],[t['base'] for t in data['tasks']],rr,fixed=fixed,position_fixed=B['base_position']);label='full' if fold is None else 'fold'+str(fold['fold']);path=HERE/f'study1/D_measurement/{name}/{label}_alpha{alpha}.json.gz'
 if path.exists():fit=load(path)
 else:fit=M.fit(ds,alpha,'none',1.);save(path,fit)
 if fold is None:return dict(name=name,alpha=alpha,path=str(path.relative_to(HERE)),full=True)
 valid=[r for r in data['DT'] if r['edge_stage_id'] in set(fold['test'])];metric=M.metrics(valid,M.predict(ds,fit,valid));return dict(name=name,alpha=alpha,fold=fold['fold'],path=str(path.relative_to(HERE)),full=False,**metric)

def main():
 data=D.load();folds=masks(data);save(HERE/'study1/D_TRAIN_ONLY_SPLITS.json',dict(folds=folds,heldout_used=False,source='original D_train only;all438 measured B anchors fixed;protect edges to leave every free component anchored'))
 alphas=D.read(HERE/'CONFIG.json')['measurement']['alpha'];jobs=[(name,f,a) for name in ['original','selected'] for f in folds for a in alphas];start=time.monotonic();records=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  futures=[ex.submit(job,j) for j in jobs]
  for k,f in enumerate(as_completed(futures),1):
   records.append(f.result())
   if k%10==0:print(json.dumps(dict(completed=k,total=len(jobs),seconds=time.monotonic()-start)),flush=True)
 save(HERE/'study1/D_MEASUREMENT_CV.json',records);selections={}
 for name in ['original','selected']:
  scores=[]
  for a in alphas:
   rr=sorted([r for r in records if r['name']==name and r['alpha']==a],key=lambda r:r['fold']);scores.append(dict(alpha=a,loss=sum(r['logloss']*r['n'] for r in rr)/sum(r['n'] for r in rr),SE=float(np.std([r['logloss'] for r in rr],ddof=1)/np.sqrt(5))))
  best=min(scores,key=lambda r:r['loss']);chosen=max((r for r in scores if r['loss']<=best['loss']+best['SE']),key=lambda r:r['alpha']);selections[name]=dict(selected=chosen,scores=scores)
  for a in sorted({chosen['alpha'],.001,.01,.1,1}):job((name,None,a))
 save(HERE/'study1/D_MEASUREMENT_SELECTION.json',selections)
 for name,sel in selections.items():save(HERE/f'study1/D_{name}.json',load(HERE/f'study1/D_measurement/{name}/full_alpha{sel["selected"]["alpha"]}.json.gz'))
 print(json.dumps(dict(status='D_train_measurement_complete',selection=selections,seconds=time.monotonic()-start)),flush=True)
if __name__=='__main__':main()
