"""Six honest held-base contexts:exclude held singleton nodes/edges before all B selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import data as D
import measurement as M
import selection as S
from run_measurement import configs,save,load
from run_ladder import fit_pool,pool_prediction_for_B,candidates
sys.path.insert(0,str(D.PLAN));from plan_checks import split_graph,check_folds
HERE=D.HERE

def one(held):
 data=D.load();directory=HERE/f'study1/base_transfer/{held}';done=directory/'RESULTS.json'
 if done.exists():return load(done)
 allnodes=data['B']['training_node_ids'];nodes=[n for n in allnodes if not(data['by'][n]['base']==held and data['by'][n]['q']==1)];allowed=set(nodes);rows=[r for r in data['B_rows'] if r['i'] in allowed and r['j'] in allowed];bases=[data['by'][n]['base'] for n in nodes];anchor=next(iter(data['B']['fixed_utilities']));edges={r['edge_stage_id']:(r['i'],r['j']) for r in rows};folds=split_graph(edges,5,20261403+data['bases'].index(held),2);check_folds(edges,folds,2);save(directory/'SPLITS.json',dict(folds=folds,allowed_nodes=nodes,held_base=held,held_baseline_available=True,held_singletons_excluded=True));cfgs=configs();loss=np.zeros((len(cfgs),5));weight=np.zeros_like(loss)
 for ff in folds:
  k=ff['fold'];tr=[r for r in rows if r['edge_stage_id'] in set(ff['train'])];val=[r for r in rows if r['edge_stage_id'] in set(ff['test'])];ds=M.Dataset(nodes,bases,tr,anchor=anchor);warm={}
  for ci,c in enumerate(cfgs):
   path=directory/f'fits/fold{k}_{ci:02}.json.gz'
   if path.exists():fit=load(path)
   else:
    kk=c['mode'],c['tau'];fit=M.fit(ds,c['alpha'],c['mode'],c['tau'],warm=warm.get(kk));save(path,fit)
   warm[c['mode'],c['tau']]=fit['theta'];met=M.metrics(val,M.predict(ds,fit,val));loss[ci,k]=met['logloss'];weight[ci,k]=met['n']
 choice=S.select(cfgs,loss,weight);c=choice['configuration'];ds=M.Dataset(nodes,bases,rows,anchor=anchor);B=M.fit(ds,c['alpha'],c['mode'],c['tau']);save(directory/'B.json',B);save(directory/'SELECTION.json',choice);training_bases=[b for b in data['bases'] if b!=held];bank,delta,cov=fit_pool(data,B,rows,training_bases);cands=candidates();ploss=np.zeros((len(cands),5));pw=np.zeros_like(ploss)
 for ff in folds:
  k=ff['fold'];fit=load(directory/f'fits/fold{k}_{choice["index"]:02}.json.gz');tr=[r for r in rows if r['edge_stage_id'] in set(ff['train'])];val=[r for r in rows if r['edge_stage_id'] in set(ff['test'])];bb,_,_=fit_pool(data,fit,tr,training_bases)
  for ci,(model,inc) in enumerate(bb):
   shared=np.array(model['increments']).mean(0)
   for j,f in enumerate(data['atoms']):inc[held,f]=float(shared[j])
   met=M.metrics(val,pool_prediction_for_B(data,fit,inc,val));ploss[ci,k]=met['logloss'];pw[ci,k]=met['n']
 result=[];params={};rr=[r for r in data['DH'] if any(data['by'][n]['base']==held and data['by'][n]['q']>=2 for n in [r['i'],r['j']])]
 for kind in ['pooled','transfer','partial','A_pool','A_context']:
  ix=[i for i,c in enumerate(cands) if c['kind']==kind];mean=(ploss[ix]*pw[ix]).sum(1)/pw[ix].sum(1);se=ploss[ix].std(1,ddof=1)/np.sqrt(5);best=int(np.argmin(mean));eligible=[j for j in range(len(ix)) if mean[j]<=mean[best]+se[best]];jj=min(eligible,key=lambda j:(-cands[ix[j]]['rhod'],-cands[ix[j]]['rhoe']));ci=ix[jj];model,inc=bank[ci];shared=np.array(model['increments']).mean(0)
  for j,f in enumerate(data['atoms']):inc[held,f]=float(shared[j])
  pred=D.predictions(data,B,inc);q=D.probabilities(data,pred,B['base_position'],rr);result.append(dict(held_base=held,model=kind,regime='R2',held_baseline_available=True,training_base_count=5,**M.metrics(rr,q)));params[kind]=dict(model=model,predictions=pred,shared_unseen_base_increments=shared.tolist(),pooling_configuration=cands[ci]);save(directory/f'{kind}_PAIR_PREDICTIONS.json.gz',[dict(**r,probability=float(p)) for r,p in zip(rr,q)])
 save(directory/'PARAMETERS_AND_PREDICTIONS.json.gz',params);save(done,result);return result

def main():
 start=time.monotonic();out=[]
 with ProcessPoolExecutor(max_workers=4) as ex:
  for f in as_completed([ex.submit(one,b) for b in D.load()['bases']]):out.extend(f.result());print(json.dumps(dict(rows_complete=len(out),seconds=time.monotonic()-start)),flush=True)
 save(HERE/'results/R2_BASE_TRANSFER_SCORES.json',out);print('COMPLETE',flush=True)
if __name__=='__main__':main()
