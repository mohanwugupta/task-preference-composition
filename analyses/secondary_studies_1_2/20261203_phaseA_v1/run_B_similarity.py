"""Calibrate a B-only similarity model with genuinely held singleton-node groups."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,sys,itertools,time,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import data as D
import measurement as M
import selection as S
from models import kernel_predictions
from run_measurement import configs,save,load
sys.path.insert(0,str(D.PLAN));from plan_checks import split_graph,check_folds
HERE=D.HERE

def fold_job(k):
 data=D.load();outdir=HERE/f'study1/B_similarity/fold{k}';done=outdir/'RESULTS.json'
 if done.exists():return load(done)
 groups={f:int(hashlib.sha256(json.dumps([20261203,f]).encode()).hexdigest()[:8],16)%5 for f in data['atoms']};held={t['id'] for t in data['tasks'] if t['q']==1 and groups[t['active'][0]]==k};nodes=[n for n in data['B']['training_node_ids'] if n not in held];allowed=set(nodes);tr=[r for r in data['B_rows'] if {r['i'],r['j']}<=allowed];val=[r for r in data['B_rows'] if {r['i'],r['j']}&held];edges={r['edge_stage_id']:(r['i'],r['j']) for r in tr};folds=split_graph(edges,3,20261503+k,1);save(outdir/'SPLIT.json',dict(known_nodes=nodes,held_nodes=sorted(held),inner_edge_folds=folds,held_outcome_labels_used_in_fit=False));anchor=next(iter(data['B']['fixed_utilities']));bases=[data['by'][n]['base'] for n in nodes];cfgs=configs();ll=np.zeros((len(cfgs),3));nn=np.zeros_like(ll)
 for f in folds:
  training=[r for r in tr if r['edge_stage_id'] in set(f['train'])];vv=[r for r in tr if r['edge_stage_id'] in set(f['test'])];ds=M.Dataset(nodes,bases,training,anchor=anchor);warm={}
  for ci,c in enumerate(cfgs):
   p=outdir/f'fits/inner{f["fold"]}_{ci}.json.gz'
   if p.exists():fit=load(p)
   else:fit=M.fit(ds,c['alpha'],c['mode'],c['tau'],warm=warm.get((c['mode'],c['tau'])));save(p,fit)
   warm[c['mode'],c['tau']]=fit['theta'];score=M.metrics(vv,M.predict(ds,fit,vv));ll[ci,f['fold']]=score['logloss'];nn[ci,f['fold']]=score['n']
 choose=S.select(cfgs,ll,nn);c=choose['configuration'];B=M.fit(M.Dataset(nodes,bases,tr,anchor=anchor),c['alpha'],c['mode'],c['tau']);save(outdir/'B.json',B);save(outdir/'MEASUREMENT_SELECTION.json',choose);ids=data['ids'];ix={s:i for i,s in enumerate(ids)};vec=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),dtype=float);reference=np.array([ix[n] for n in nodes]);query=np.array(sorted({ix[r['i']] for r in val}|{ix[r['j']] for r in val}));distance=np.maximum(np.sum(vec[query]**2,1)[:,None]+np.sum(vec[reference]**2,1)[None]-2*vec[query]@vec[reference].T,0);sort=np.argsort(distance,axis=1,kind='stable');targets=np.array(B['utilities']);points=[]
 for h,neighbor in itertools.product(D.read(HERE/'CONFIG.json')['models']['kernel_h'],D.read(HERE/'CONFIG.json')['models']['kernel_k']):
  u,diag=kernel_predictions(distance,targets,h,neighbor,sort);pred={ids[i]:float(a) for i,a in zip(query,u)};pred.update(dict(zip(nodes,B['utilities'])));score=M.metrics(val,D.probabilities(data,pred,B['base_position'],val));points.append(dict(fold=k,h=h,k=neighbor,**score,held_nodes=len(held),effective_neighbors_mean=float(np.mean(diag['effective_neighbors'])),training_configuration=c))
 save(done,points);return points

def main():
 start=time.monotonic();records=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(fold_job,k) for k in range(5)]):records.extend(f.result());print(json.dumps(dict(folds_done=len(records)//28,seconds=time.monotonic()-start)),flush=True)
 configs=[(h,k) for h,k in itertools.product(D.read(HERE/'CONFIG.json')['models']['kernel_h'],D.read(HERE/'CONFIG.json')['models']['kernel_k'])];summaries=[]
 for h,k in configs:
  rr=[r for r in records if r['h']==h and r['k']==k];summaries.append(dict(h=h,k=k,logloss=sum(r['n']*r['logloss'] for r in rr)/sum(r['n'] for r in rr),fold_losses=[r['logloss'] for r in sorted(rr,key=lambda r:r['fold'])]))
 selected=min(summaries,key=lambda r:(r['logloss'],-(99999 if r['k']=='all' else r['k']),-r['h']));save(HERE/'study1/B_SIMILARITY_SELECTION_FREEZE.json',dict(selected=selected,grid=summaries,fold_records=records,B_only=True,D_labels_used=False,validation='Held singleton atom groups,not self-neighbor identity prediction;within-group measurement refitted without held nodes/incident edges'))
 data=D.load();B=load(HERE/'study1/B_selected.json');vec=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),dtype=float);ix={n:i for i,n in enumerate(data['ids'])};reference=[ix[n] for n in B['nodes']];distance=np.maximum(np.sum(vec**2,1)[:,None]+np.sum(vec[reference]**2,1)[None]-2*vec@vec[reference].T,0);u,diag=kernel_predictions(distance,np.array(B['utilities']),selected['h'],selected['k']);pred=dict(zip(data['ids'],map(float,u)));pred.update(dict(zip(B['nodes'],B['utilities'])));q=D.probabilities(data,pred,B['base_position'],data['DH']);save(HERE/'results/R1_CALIBRATED_SIMILARITY.json',dict(selected=selected,score=M.metrics(data['DH'],q),predictions=pred,positions=B['base_position'],diagnostics=dict(effective_neighbors_mean=float(diag['effective_neighbors'].mean()),effective_neighbors_range=[float(min(diag['effective_neighbors'])),float(max(diag['effective_neighbors']))],training_target_range=[min(B['utilities']),max(B['utilities'])],composition_prediction_range=[min(pred[t['id']] for t in data['tasks'] if t['q']>=2),max(pred[t['id']] for t in data['tasks'] if t['q']>=2)]),interpretation='Bounded whole-text model;not all similarity hypotheses;B independent of D'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
