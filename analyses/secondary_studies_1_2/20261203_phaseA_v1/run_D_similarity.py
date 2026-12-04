"""D training-utility target bank:all targets refit inside every purged/inner fold."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,time,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import expit,softmax
from scipy.linalg import cho_factor,cho_solve
import data as D
import measurement as M
from run_measurement import save,load
from run_D_bank import init_data,jobs
HERE=D.HERE

def target_support(data,B,allowed,rr):
 fixed={n:u for n,u in zip(B['nodes'],B['utilities']) if n in allowed};adj={n:set() for n in allowed}
 for r in rr:adj[r['i']].add(r['j']);adj[r['j']].add(r['i'])
 seen=set();todo=list(fixed)
 while todo:
  n=todo.pop()
  if n in seen:continue
  seen.add(n);todo.extend(adj[n]-seen)
 nodes=[n for n in data['ids'] if n in seen];rows=[r for r in rr if {r['i'],r['j']}<=seen];return nodes,rows,fixed,sorted(set(allowed)-seen)

def targets(data,B,allowed,rr,folder,alphas):
 nodes,rows,fixed,unsupported=target_support(data,B,allowed,rr);ds=M.Dataset(nodes,[data['by'][n]['base'] for n in nodes],rows,fixed=fixed,position_fixed=B['base_position']);fitlist=[];warm=None
 for a in alphas:
  p=folder/f'utility_alpha{a}.json.gz'
  if p.exists():fit=load(p)
  else:fit=M.fit(ds,a,'none',1.,warm=warm);save(p,fit)
  warm=fit['theta'];fitlist.append(np.array(fit['utilities']))
 save(folder/'TARGET_SUPPORT.json',dict(nodes=nodes,unsupported_training_nodes=unsupported,eligible_training_oriented_rows=len(rows),excluded_training_oriented_rows=len(rr)-len(rows),fixed_B_nodes=list(fixed),source='This fold Dtrain only;no globally fitted D utilities'))
 return nodes,np.array(fitlist).T,dict(unsupported_training_nodes=len(unsupported),excluded_training_rows=len(rr)-len(rows))

def scaled_phi(raw,reference):
 mean=raw[reference].mean(0);scale=raw[reference].std(0);mean[0]=0.;scale[scale<1e-10]=1.;return (raw-mean)/scale,dict(mean=mean.tolist(),scale=scale.tolist())

def weighted_multiple(distance,Y,h,k,sort):
 if k=='all':w=softmax(-(distance-distance.min(1,keepdims=True))/(2*h*h),axis=1);pred=w@Y;neff=1/(w*w).sum(1)
 else:
  ix=sort[:,:int(k)];dd=np.take_along_axis(distance,ix,axis=1);w=softmax(-(dd-dd.min(1,keepdims=True))/(2*h*h),axis=1);pred=np.einsum('ij,ijk->ik',w,Y[ix]);neff=1/(w*w).sum(1)
 return pred,neff

def evaluate_subset(data,B,rep,ix,allowed,rr,queries,folder,alphas):
 nodes,Y,support=targets(data,B,allowed,rr,folder,alphas);reference=np.array([ix[n] for n in nodes]);query=np.array([ix[n] for n in queries]);whole=rep['whole'];distance=np.maximum((whole[query]**2).sum(1)[:,None]+(whole[reference]**2).sum(1)[None]-2*whole[query]@whole[reference].T,0);sort=np.argsort(distance,axis=1,kind='stable');rawphi=np.column_stack([np.ones(len(data['ids'])),rep['base'],rep['s'],rep['numeric'][:,1:]]);phi,norm=scaled_phi(rawphi,reference);X=phi[reference];coefficient_alpha=D.read(HERE/'CONFIG.json')['models']['coefficient_alpha'];betas={};regression={};save(folder/'NUMERIC_TRANSFORM.json',norm)
 for a in coefficient_alpha:
  beta=cho_solve(cho_factor(X.T@X+a*np.eye(X.shape[1])),X.T@Y);betas[a]=beta;regression['numeric_target',a]=phi[query]@beta
 # Matched semantic+numeric ridge uses the same fold-specific utility targets and coefficients grid.
 rawsem=np.column_stack([np.ones(len(data['ids'])),rep['whole'],rep['base'],rep['s'],rep['numeric'][:,1:]]);sem,snorm=scaled_phi(rawsem,reference);XS=sem[reference];gram=XS.T@XS;rhs=XS.T@Y;save(folder/'SEMANTIC_TRANSFORM.json',snorm);coefs={}
 for a in coefficient_alpha:
  beta=cho_solve(cho_factor(gram+a*np.eye(gram.shape[0])),rhs);regression['semantic_target',a]=sem[query]@beta;coefs['semantic_target',a]=beta
 result={};neighborhood={};combined=np.column_stack([Y,X])
 for h,k in itertools.product(D.read(HERE/'CONFIG.json')['models']['kernel_h'],D.read(HERE/'CONFIG.json')['models']['kernel_k']):
  pred,neff=weighted_multiple(distance,combined,h,k,sort);raw=pred[:,:len(alphas)];weightedphi=pred[:,len(alphas):];result['kernel_raw',h,k,None]=raw;neighborhood[h,k]=[float(neff.mean()),float(neff.min()),float(neff.max())]
  for a in coefficient_alpha:result['kernel_numeric',h,k,a]=raw+(phi[query]-weightedphi)@betas[a]
 for (model,a),pred in regression.items():result[model,None,None,a]=pred
 known=dict(zip(B['nodes'],B['utilities']))
 for pred in result.values():
  for j,n in enumerate(queries):
   if n in known:pred[j,:]=known[n]
 save(folder/'RIDGE_PARAMETERS.json.gz',dict(numeric={str(a):b.tolist() for a,b in betas.items()},semantic={str(a):b.tolist() for (model,a),b in coefs.items()},target_alpha=alphas))
 return result,support,neighborhood,nodes

def one(name,split):
 data,B,rep,ix,groups,assignment=init_data();folder=HERE/'study1/D_target_bank'/name;marker=folder/'FINAL.json'
 if marker.exists():return load(marker)['scores']
 allowed=set(split['train']);test=set(split['test']);purged=set(split.get('purged',[]));tr=[r for r in data['DT'] if {r['i'],r['j']}<=allowed];valid=[r for r in data['DH'] if not {r['i'],r['j']}&purged and {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test];alphas=D.read(HERE/'CONFIG.json')['measurement']['alpha'];tuning={};foldsupport=[]
 for k in range(3):
  inner={n for n in split['train'] if assignment[groups[n]]!=k};aa=[r for r in tr if {r['i'],r['j']}<=inner];vv=[r for r in tr if not {r['i'],r['j']}<=inner];queries=sorted({n for r in vv for n in [r['i'],r['j']]});qix={n:j for j,n in enumerate(queries)};result,support,_,_=evaluate_subset(data,B,rep,ix,inner,aa,queries,folder/f'inner{k}',alphas);foldsupport.append(support);i=np.array([qix[r['i']] for r in vv]);j=np.array([qix[r['j']] for r in vv]);n=np.array([r['n'] for r in vv]);w=np.array([r['wins'] for r in vv])
  for key,pred in result.items():
   eta=pred[i]-pred[j];ll=((n[:,None]*np.logaddexp(0,eta)-w[:,None]*eta).sum(0)/n.sum())
   for ai,loss in enumerate(ll):tuning.setdefault((key[0],alphas[ai],key[1],key[2],key[3]),[]).append(dict(fold=k,logloss=float(loss),n=int(n.sum())))
 selected={};tunerecords=[]
 for model in ['kernel_raw','kernel_numeric','numeric_target','semantic_target']:
  candidates=[]
  for key,rows in tuning.items():
   if key[0]==model:
    mean=sum(r['logloss']*r['n'] for r in rows)/sum(r['n'] for r in rows);row=dict(model=model,target_alpha=key[1],h=key[2],k=key[3],coefficient_alpha=key[4],loss=mean,folds=rows);candidates.append(row);tunerecords.append(row)
  selected[model]=min(candidates,key=lambda r:(r['loss'],-r['target_alpha'],-(r['coefficient_alpha'] or 0),str(r['k'])))
 save(folder/'SELECTION_FREEZE.json',dict(selected=selected,tuning=tunerecords,heldout_used=False,inner_support=foldsupport))
 # Full target refits for the unique selected penalties;all per-model parameters/predictions retained.
 needed=sorted({s['target_alpha'] for s in selected.values()});result,support,diag,reference=evaluate_subset(data,B,rep,ix,allowed,tr,data['ids'],folder/'full',needed);i=np.array([ix[r['i']] for r in valid]);j=np.array([ix[r['j']] for r in valid]);scores=[];params={};arrays={};scope='R3' if name=='global_reserved_pair_benchmark' else 'double_to_triple' if name=='double_to_triple' else 'R4';unseen=np.array([any(n in test and data['by'][n]['q']>=2 for n in [r['i'],r['j']]) for r in valid])
 for model,s in selected.items():
  key=(model,s['h'],s['k'],s['coefficient_alpha']);u=result[key][:,needed.index(s['target_alpha'])];q=expit(u[i]-u[j]);scores.append(dict(fold=name,regime=scope,model=model,panel='utility_target_readout',scope='all_archived_eligible',**M.metrics(valid,q),training_valid=sum(r['n'] for r in tr),**support));arrays[model+'_utilities']=u;arrays[model+'_probabilities']=q
  if scope!='R3' and unseen.any():scores.append(dict(fold=name,regime=scope,model=model,panel='utility_target_readout',scope='unseen_composed_endpoint',**M.metrics([r for r,m in zip(valid,unseen) if m],q[unseen]),**support))
  params[model]=s
 folder.mkdir(exist_ok=True,parents=True);np.savez_compressed(folder/'PREDICTIONS.npz',**arrays,unseen_composition_mask=unseen,edge_stage_ids=np.array([r['edge_stage_id'] for r in valid]),orientation=np.array([r['z'] for r in valid]));save(marker,dict(scores=scores,selection=params,target_reference_nodes=reference,support=support,neighborhood_diagnostics={str(k):v for k,v in diag.items()},interpretation='Separate utility-target estimator panel. Numeric and semantic readouts and controlled kernel share target fits/data. Raw kernel bounded in target utility hull;numeric trend plus kernel residual need not be bounded in whole utility. No global D labels used.',train_ids=split['train'],test_ids=split['test']))
 return scores

def main():
 start=time.monotonic();save(HERE/'study1/D_TARGET_MODEL_SPEC.json',dict(folds=97,model_families=['kernel_raw','kernel_numeric','numeric_target','semantic_target'],target_penalty_grid=D.read(HERE/'CONFIG.json')['measurement']['alpha'],ridge_grid=[.1,1,10,100],h=D.read(HERE/'CONFIG.json')['models']['kernel_h'],k=D.read(HERE/'CONFIG.json')['models']['kernel_k'],inner_folds='Same3 unordered-feature groups as direct-count bank',no_global_utility_targets=True,source='Same permitted D training comparisons and independently measured B anchors;fit9 task targets inside each inner training fold',comparability='Report within target-estimator panel;do not ascribe cross-panel gains solely to functional form',source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()));allrows=[]
 with ProcessPoolExecutor(max_workers=2) as ex:
  for k,f in enumerate(as_completed([ex.submit(one,n,s) for n,s in jobs()]),1):allrows.extend(f.result());print(json.dumps(dict(folds_finished=k,total=97,seconds=time.monotonic()-start)),flush=True)
 save(HERE/'results/D_TARGET_MODEL_SCORES.json',allrows);print('COMPLETE',flush=True)
if __name__=='__main__':main()
