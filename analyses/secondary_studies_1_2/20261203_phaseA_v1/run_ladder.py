"""B-only pooling selection, then retrospective reserved-D prediction ladder."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import csv,gzip,itertools,json,time
import numpy as np
from scipy.stats import spearmanr,kendalltau
import measurement as M
import composition as C
import selection as S
import data as D
from run_measurement import save,load,getpath,contrast_arrays
HERE=D.HERE

def candidates():
 rho=D.read(HERE/'CONFIG.json')['pooling']['rho'];return [dict(kind='pooled',rhoe=1.,rhod=1.),dict(kind='transfer',rhoe=1.,rhod=1.)]+[dict(kind='partial',rhoe=1.,rhod=a) for a in rho]+[dict(kind='A_pool',rhoe=a,rhod=1.) for a in rho]+[dict(kind='A_context',rhoe=a,rhod=b) for a,b in itertools.product(rho,rho)]

def fit_pool(data,B,training_rows,bases=None):
 bases=bases or data['bases'];ds=M.Dataset(B['nodes'],[data['by'][n]['base'] for n in B['nodes']],training_rows,fixed=B['fixed']);delta,T,baseline=C.increments(ds,B,data['baseline'],data['single'],bases,data['atoms']);Cu=C.covariance_at(ds,B);cov=T@Cu@T.T;ev,V=np.linalg.eigh(cov);floor=max(float(ev.max())*1e-8,1e-14);W=(V*(1/np.maximum(ev,floor)))@V.T;av=np.array([data['A'][f] for f in data['atoms']]);bank=[]
 for c in candidates():
  fit=C.gls(delta,cov,av,**c,prepared=(W,floor));inc={(b,f):float(fit['increments'][j][k]) for j,b in enumerate(bases) for k,f in enumerate(data['atoms'])};bank.append((fit,inc))
 return bank,delta,cov

def pool_prediction_for_B(data,B,inc,rr):
 u=dict(zip(B['nodes'],B['utilities']));pred={}
 for t in data['tasks']:
  if t['id'] not in u:continue
  pred[t['id']]=float(u[data['baseline'][t['base']]]+sum(inc[t['base'],f] for f in t['active']))
 return D.probabilities(data,pred,B['base_position'],rr)

def main():
 start=time.monotonic();data=D.load();rows=data['B_rows'];splits=D.read(D.PLAN/'study1/B_SPLITS.json');cands=candidates();loss=np.zeros((len(cands),5));weights=np.zeros_like(loss);outer_choice=D.read(HERE/'study1/B_OUTER_SELECTIONS.json');cache={}
 # B-only pool/shrinkage selection;alpha/order fit used for each outer iteration was chosen within its training graph.
 for f in splits['outer']:
  k=f['fold'];c=outer_choice[k]['selection']['configuration'];B=load(getpath(f'outer{k}',c));tr=[r for r in rows if r['edge_stage_id'] in set(f['train'])];val=[r for r in rows if r['edge_stage_id'] in set(f['test'])];bank,_,_=fit_pool(data,B,tr)
  for ci,(model,inc) in enumerate(bank):
   met=M.metrics(val,pool_prediction_for_B(data,B,inc,val));loss[ci,k]=met['logloss'];weights[ci,k]=met['n']
  print(json.dumps(dict(B_pool_outer=k,seconds=time.monotonic()-start)),flush=True)
 selection={}
 for kind in ['pooled','transfer','partial','A_pool','A_context']:
  cc=[i for i,c in enumerate(cands) if c['kind']==kind];mean=(loss[cc]*weights[cc]).sum(1)/weights[cc].sum(1);se=loss[cc].std(1,ddof=1)/np.sqrt(5);minimum=int(np.argmin(mean));okay=[j for j in range(len(cc)) if mean[j]<=mean[minimum]+se[minimum]];j=min(okay,key=lambda j:(-cands[cc[j]]['rhod'],-cands[cc[j]]['rhoe']));selection[kind]=dict(configuration=cands[cc[j]],index=cc[j],CV_loss=float(mean[j]),minimum_loss=float(mean[minimum]),SE=float(se[minimum]),grid=[dict(configuration=cands[i],loss=loss[i].tolist(),mean=float(mean[jj]),SE=float(se[jj])) for jj,i in enumerate(cc)])
 save(HERE/'study1/POOLING_SELECTION_FREEZE.json',dict(selection=selection,D_outcomes_used=False,selection_source='B edge validation predictions from fold-refitted utilities;full-B targets never validation labels',note='Pooling hyperparameter selection curve is conditional on nested-selected B measurement. Outer pool shrinkage curve itself is used for final shrinkage selection;do not call its minimum a selection-unbiased estimate.'))
 B=load(HERE/'study1/B_selected.json');bank,delta,cov=fit_pool(data,B,rows);np.savez_compressed(HERE/'study1/B_increment_covariance.npz',covariance=cov,increments=delta);records={kind:bank[s['index']][0] for kind,s in selection.items()};save(HERE/'study1/POOLING_FULL_PARAMETERS.json',records);u=dict(zip(B['nodes'],B['utilities']));inc={(b,f):float(delta[j,k]) for j,b in enumerate(data['bases']) for k,f in enumerate(data['atoms'])};pred={};positions={};lambdas={}
 def add(name,p,b,lam=1.):pred[name]=p;positions[name]=b;lambdas[name]=lam
 old=data['B'];oldfit=dict(nodes=old['training_node_ids'],utilities=[old['utilities'][n] for n in old['training_node_ids']],base_position={b:old['position'] for b in data['bases']});old_inc={(b,f):old['utilities'][data['single'][b,f]]-old['utilities'][data['baseline'][b]] for b in data['bases'] for f in data['atoms']};oldlam=D.read(HERE/'study1/B_original_CROSSFIT_CALIBRATION.json')['calibration']['lambda'];newlam=D.read(HERE/'study1/B_selected_CROSSFIT_CALIBRATION.json')['calibration']['lambda']
 add('archived_addition',D.predictions(data,oldfit,old_inc),oldfit['base_position']);add('archived_addition_lambda',D.predictions(data,oldfit,old_inc),oldfit['base_position'],oldlam)
 with gzip.open(D.REPO/'results/full_consequence_v2/task_predictions.json.gz','rt') as f:arch=json.load(f)['predictions']
 add('archived_transfer',{n:r['outcome_affine_transfer'] for n,r in arch.items()},oldfit['base_position'])
 add('revised_addition',D.predictions(data,B,inc),B['base_position']);add('revised_addition_lambda',D.predictions(data,B,inc),B['base_position'],newlam)
 for kind in selection:
  ii=bank[selection[kind]['index']][1];add(kind,D.predictions(data,B,ii),B['base_position'])
 for rule in ['weakened','mean']:add('revised_'+rule,D.predictions(data,B,inc,rule=rule),B['base_position'])
 oldpooled={(b,f):float(np.mean([old_inc[bb,f] for bb in data['bases']])) for b in data['bases'] for f in data['atoms']};add('archived_pooled_B',D.predictions(data,oldfit,oldpooled),oldfit['base_position']);add('archived_pooled_B_all_nodes',D.predictions(data,oldfit,oldpooled,known_override=False),oldfit['base_position'])
 save(HERE/'study1/R1_TASK_PREDICTIONS.json.gz',dict(predictions=pred,positions=positions,lambda_=lambdas,known_endpoint_policy='Measured B override for all models except explicitly named all_nodes collaborator sensitivity;not part of fair main ladder'))
 measured_old=np.array([t['archived_D'] for t in data['tasks'] if t['q']>=2]);selDpath=HERE/'study1/D_selected.json';measured_new=None
 if selDpath.exists():
  DD=load(selDpath);dd=dict(zip(DD['nodes'],DD['utilities']));measured_new=np.array([dd[t['id']] for t in data['tasks'] if t['q']>=2])
 scores=[];config_scores=[];calibration=[];ledger=[]
 for name,p in pred.items():
  q=D.probabilities(data,p,positions[name],data['DH'],lambdas[name]);met=M.metrics(data['DH'],q);pv=np.array([p[t['id']] for t in data['tasks'] if t['q']>=2]);score=dict(model=name,regime='R1',**met,Spearman_archived_D_descriptive=float(spearmanr(pv,measured_old).statistic),Spearman_revised_D_descriptive=None if measured_new is None else float(spearmanr(pv,measured_new).statistic));scores.append(score)
  for counts in sorted({tuple(sorted([data['by'][r['i']]['q'],data['by'][r['j']]['q']])) for r in data['DH']}):
   mask=np.array([tuple(sorted([data['by'][r['i']]['q'],data['by'][r['j']]['q']]))==counts for r in data['DH']]);rr=[r for r,m in zip(data['DH'],mask) if m];config_scores.append(dict(model=name,endpoint_counts=counts,**M.metrics(rr,q[mask])))
   for k in range(10):
    mm=mask&(np.minimum((q*10).astype(int),9)==k)
    if mm.any():
     n=np.array([r['n'] for r in data['DH']])[mm];w=np.array([r['wins'] for r in data['DH']])[mm];calibration.append(dict(model=name,endpoint_counts=counts,bin=k,predicted=float(n@q[mm]/n.sum()),observed=float(w.sum()/n.sum()),n=int(n.sum())))
  ledger.extend(dict(model=name,edge_stage_id=r['edge_stage_id'],i=r['i'],j=r['j'],z=r['z'],n=r['n'],wins=r['wins'],probability=float(a)) for r,a in zip(data['DH'],q))
 save(HERE/'results/R1_SCORES.json',scores);save(HERE/'results/R1_ENDPOINT_CONFIGURATION_SCORES.json',config_scores);save(HERE/'results/R1_CALIBRATION.json',calibration);save(HERE/'study1/R1_PAIR_PREDICTIONS.json.gz',ledger)
 original=np.array([old['utilities'][n] for n in B['nodes']]);new=np.array(B['utilities']);ratio=float(np.cov(original,new,ddof=0)[0,1]/np.var(original));xx=[];yy=[]
 for a,b in itertools.combinations(range(len(original)),2):
  if abs(original[a]-original[b])>1e-6:xx.append(abs(original[a]-original[b]));yy.append(abs(new[a]-new[b]))
 save(HERE/'results/B_SCALE_DIAGNOSTICS.json',dict(centered_revised_on_original_OLS_slope=ratio,median_absolute_pair_difference_ratio=float(np.median(np.array(yy)/np.array(xx))),Spearman=float(spearmanr(original,new).statistic),Kendall=float(kendalltau(original,new).statistic),original_range=[float(min(original)),float(max(original))],revised_range=[float(min(new)),float(max(new))],lambda_original=oldlam,lambda_revised=newlam))
 oldloss=next(r['logloss'] for r in scores if r['model']=='archived_addition');transferloss=next(r['logloss'] for r in scores if r['model']=='archived_transfer');save(HERE/'results/GAP_CLOSURE.json',dict(reference_gap=oldloss-transferloss,rows=[dict(model=r['model'],loss=r['logloss'],closure=(oldloss-r['logloss'])/(oldloss-transferloss)) for r in scores],interpretation='Sequential ladder-dependent proportions;not uniquely attributable contributions;all-node pooled sensitivity changes endpoint policy'))
 print(json.dumps(dict(status='R1_complete',scores=[(r['model'],r['logloss']) for r in scores],seconds=time.monotonic()-start)),flush=True)
if __name__=='__main__':main()
