"""Honest nested pooling performance and bounded collaborator reconstructions (B-only)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import data as D
import measurement as M
from run_ladder import fit_pool,pool_prediction_for_B,candidates
from run_measurement import save,load,getpath
HERE=D.HERE

def choose(cands,loss,weight,kind):
 ii=[i for i,c in enumerate(cands) if c['kind']==kind];mean=(loss[ii]*weight[ii]).sum(1)/weight[ii].sum(1);se=loss[ii].std(1,ddof=1)/np.sqrt(loss.shape[1]);best=int(np.argmin(mean));jj=min([j for j in range(len(ii)) if mean[j]<=mean[best]+se[best]],key=lambda j:(-cands[ii[j]]['rhod'],-cands[ii[j]]['rhoe']));return ii[jj]

def main():
 data=D.load();cands=candidates();folds=D.read(D.PLAN/'study1/B_SPLITS.json');selections=D.read(HERE/'study1/B_OUTER_SELECTIONS.json');result=[]
 for f in folds['outer']:
  k=f['fold'];cfg=selections[k]['selection']['configuration'];ll=np.zeros((len(cands),3));nn=np.zeros_like(ll)
  for inner in folds['inner'][str(k)]:
   j=inner['fold'];B=load(getpath(f'outer{k}_inner{j}',cfg));tr=[r for r in data['B_rows'] if r['edge_stage_id'] in set(inner['train'])];vv=[r for r in data['B_rows'] if r['edge_stage_id'] in set(inner['test'])];bank,_,_=fit_pool(data,B,tr)
   for ci,(model,inc) in enumerate(bank):met=M.metrics(vv,pool_prediction_for_B(data,B,inc,vv));ll[ci,j]=met['logloss'];nn[ci,j]=met['n']
  B=load(getpath(f'outer{k}',cfg));tr=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['train'])];vv=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['test'])];bank,_,_=fit_pool(data,B,tr)
  for kind in ['pooled','transfer','partial','A_pool','A_context']:
   ci=choose(cands,ll,nn,kind);model,inc=bank[ci];result.append(dict(outer=k,kind=kind,configuration=cands[ci],**M.metrics(vv,pool_prediction_for_B(data,B,inc,vv))))
 save(HERE/'results/B_HONEST_NESTED_POOLING.json',dict(rows=result,interpretation='Hyperparameters selected on inner folds;outer edge responses excluded from all measurement/pooling fits and hyperparameter selection. Full-data final pooling choice is separately sealed.'))
 # Original-scale combination models use their own B-only pooling selection.
 ll=np.zeros((len(cands),5));nn=np.zeros_like(ll);oldcfg=dict(alpha=.01,mode='shared',tau=1.)
 for f in folds['outer']:
  k=f['fold'];B=load(getpath(f'outer{k}',oldcfg));tr=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['train'])];vv=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['test'])];bank,_,_=fit_pool(data,B,tr)
  for ci,(model,inc) in enumerate(bank):met=M.metrics(vv,pool_prediction_for_B(data,B,inc,vv));ll[ci,k]=met['logloss'];nn[ci,k]=met['n']
 old=data['B'];nodes=old['training_node_ids'];B=dict(nodes=nodes,utilities=[old['utilities'][n] for n in nodes],base_position={b:old['position'] for b in data['bases']},alpha=.01,mode='shared',tau=1.,fixed=old['fixed_utilities']);B['theta']=[old['utilities'][n] for n in nodes if n not in old['fixed_utilities']]+[old['position']];bank,_,_=fit_pool(data,B,data['B_rows']);lam=D.read(HERE/'study1/B_original_CROSSFIT_CALIBRATION.json')['calibration']['lambda'];out=[];params={}
 for kind in ['pooled','transfer','partial','A_pool','A_context']:
  ci=choose(cands,ll,nn,kind);model,inc=bank[ci];params[kind]=dict(configuration=cands[ci],parameters=model)
  for calibration in [False,True]:
   for override in [True,False]:
    pred=D.predictions(data,B,inc,known_override=override);q=D.probabilities(data,pred,B['base_position'],data['DH'],lam if calibration else 1.);name=kind+('_lambda' if calibration else '')+('' if override else '_all_nodes');out.append(dict(model=name,original_B=True,independent_lambda=lam if calibration else 1.,known_B_override=override,**M.metrics(data['DH'],q)))
 save(HERE/'results/R1_COLLABORATOR_RECONSTRUCTIONS.json',dict(rows=out,parameters=params,calibration='Lambda estimated on independent Stage B crossfits;no D fit/tuning',scope='Independent plausible reconstructions;not exact collaborator replication. All-node variants change known endpoint assumptions and are not part of fair main ranking.'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
