"""Matched observed-count D bank over all frozen purged folds plus double→triple."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import expit
import data as D
import measurement as M
from direct_models import representations,features,fit_logistic,preconditioner,FAMILIES
from run_measurement import save,load
HERE=D.HERE
CACHE=None

def init_data():
 global CACHE
 if CACHE is not None:return CACHE
 data=D.load();B=load(HERE/'study1/B_selected.json');whole=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),float);generated=np.asarray(np.load(Path(data['external']['semantic_root'])/'variable24_grounded/mean.npy'),float);rep=representations(data,B,whole,generated);ix={n:i for i,n in enumerate(data['ids'])};groups={t['id']:hashlib.sha256(json.dumps(sorted(f for f,l in t['active']) or ['baseline',t['base']],sort_keys=True,separators=(',',':')).encode()).hexdigest() for t in data['tasks']};assignment={g:int(hashlib.sha256(json.dumps([42,g],separators=(',',':')).encode()).hexdigest()[:8],16)%3 for g in set(groups.values())};CACHE=(data,B,rep,ix,groups,assignment);return CACHE

def coalesce(rr):
 counts={}
 for r in rr:
  key=r['edge_stage_id'];v=counts.setdefault(key,dict(i=r['i'],j=r['j'],n=0,wins=0,role='train',edge_stage_id=key,z=1));assert (v['i'],v['j'])==(r['i'],r['j']);v['n']+=r['n'];v['wins']+=r['wins']
 return list(counts.values())

def fit_family(name,split,family):
 data,B,rep,ix,groups,assignment=init_data();folder=HERE/'study1/D_bank'/name/family;marker=folder/'FINAL.json';npz=folder/'PREDICTIONS.npz'
 if marker.exists() and npz.exists():return load(marker)['score_rows']
 allowed=set(split['train']);test=set(split['test']);purged=set(split.get('purged',[]));tr=[r for r in data['DT'] if {r['i'],r['j']}<=allowed];rr=[r for r in data['DH'] if not {r['i'],r['j']}&purged and {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test];global_=name=='global_reserved_pair_benchmark';regime='R3' if global_ else 'double_to_triple' if name=='double_to_triple' else 'R4';alphas=D.read(HERE/'CONFIG.json')['models']['coefficient_alpha'];tuning=[]
 assert max(abs(v) for v in B['base_position'].values())==0.,'Coalescing requires frozen zero-position primary'
 for k in range(3):
  inner=[n for n in split['train'] if assignment[groups[n]]!=k];aa=set(inner);training=coalesce([r for r in tr if {r['i'],r['j']}<=aa]);valid=[r for r in tr if not {r['i'],r['j']}<=aa]
  if not training or not valid:raise RuntimeError('Empty frozen group fold;no silent skip')
  X,offset,transform,bounds,constraint=features(rep,[ix[n] for n in inner],family);i=np.array([ix[r['i']] for r in training]);j=np.array([ix[r['j']] for r in training]);A=X[i]-X[j];o=offset[i]-offset[j];n=np.array([r['n'] for r in training]);w=np.array([r['wins'] for r in training]);pre=preconditioner(A,n) if A.shape[1]>100 else None;save(folder/f'inner{k}_TRANSFORM.json',transform);warm=None
  for alpha in alphas:
   path=folder/f'inner{k}_alpha{alpha}.json.gz'
   if path.exists():fit=load(path)
   else:
    fit=fit_logistic(A,o,n,w,alpha,bounds,constraint,pre,warm=warm);fit.pop('logits',None);fit.update(training_logical_edges=[r['edge_stage_id'] for r in training],training_n=int(n.sum()));save(path,fit)
   warm=np.array(fit['coefficients']);u=offset+X@warm;q=expit(np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in valid]));met=M.metrics(valid,q);tuning.append(dict(fold=k,alpha=alpha,**met))
 scores=[dict(alpha=a,logloss=sum(r['logloss']*r['n'] for r in tuning if r['alpha']==a)/sum(r['n'] for r in tuning if r['alpha']==a)) for a in alphas];chosen=min(scores,key=lambda r:(r['logloss'],-r['alpha']))['alpha'];X,offset,transform,bounds,constraint=features(rep,[ix[n] for n in split['train']],family);training=coalesce(tr);i=np.array([ix[r['i']] for r in training]);j=np.array([ix[r['j']] for r in training]);A=X[i]-X[j];o=offset[i]-offset[j];n=np.array([r['n'] for r in training]);w=np.array([r['wins'] for r in training]);pre=preconditioner(A,n) if A.shape[1]>100 else None;fit=fit_logistic(A,o,n,w,chosen,bounds,constraint,pre);fit.pop('logits',None);u=offset+X@np.array(fit['coefficients']);q=expit(np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in rr]));metrics=M.metrics(rr,q);score_rows=[dict(fold=name,regime=regime,model=family,scope='all_archived_eligible',alpha=chosen,training_oriented_rows=len(tr),training_logical_edges=len(training),training_valid=int(n.sum()),**metrics)]
 unseen=np.array([any(v in test and data['by'][v]['q']>=2 for v in [r['i'],r['j']]) for r in rr])
 if not global_ and unseen.any():score_rows.append(dict(fold=name,regime=regime,model=family,scope='unseen_composed_endpoint',alpha=chosen,**M.metrics([r for r,m in zip(rr,unseen) if m],q[unseen])))
 folder.mkdir(exist_ok=True,parents=True);np.savez_compressed(npz,task_utilities=u,probabilities=q,edge_stage_ids=np.array([r['edge_stage_id'] for r in rr]),orientation=np.array([r['z'] for r in rr]),unseen_composition_mask=unseen);save(folder/'TRANSFORM.json',transform);save(marker,dict(fit=fit,tuning=tuning,tuning_summary=scores,score_rows=score_rows,training_node_ids=split['train'],test_node_ids=split['test'],purged_node_ids=split.get('purged',[]),B_constituents_independently_measured=True,scope_note='D-composition-training novelty;archived zero-shot-base name does not imply its independent B singletons are unavailable;see separate honest R2',source_code_sha256=hashlib.sha256((HERE/'direct_models.py').read_bytes()).hexdigest()))
 return score_rows

def jobs():
 rows=D.read(D.PLAN/'study1/ARCHIVED_D_SPLITS.json')['folds'];out=[]
 for r in rows:out.append((Path(r['relative_path']).parent.name,r['split']))
 data=D.load();out.append(('double_to_triple',dict(train=[t['id'] for t in data['tasks'] if t['q']<=2],test=[t['id'] for t in data['tasks'] if t['q']==3],purged=[])))
 return out

def main():
 start=time.monotonic();work=[(name,split,family) for name,split in jobs() for family in FAMILIES];save(HERE/'study1/D_MODEL_EXECUTION_SPEC.json',dict(families=FAMILIES,folds=len(jobs()),jobs=len(work),ridge_alpha=[.1,1,10,100],B_primary='alpha1/no-position/unit sensitivity',coalesced_orders='Exact only because independently selected position is identically zero;original oriented counts preserved',parameterization='Learn standardized departures from independent additive prediction;known B nodes fixed in every model. Nonlinear and valence constrain actual slopes,not correction signs.',numeric_controls='Identical intercept+train-standardized log1p character length+effect count for every controlled family;semantic_raw is named sensitivity',inner_groups='Original unordered signed-feature identities;seed42;all parameters/transforms estimated on inner training nodes only',source_sha256=hashlib.sha256((HERE/'direct_models.py').read_bytes()).hexdigest(),retrospective=True))
 result=[]
 # Resume identical cached fits with eight single-threaded local workers.
 with ProcessPoolExecutor(max_workers=8) as ex:
  fs=[ex.submit(fit_family,*job) for job in work]
  for k,f in enumerate(as_completed(fs),1):
   result.extend(f.result())
   if k%11==0:print(json.dumps(dict(fits_complete=k,total=len(work),seconds=time.monotonic()-start)),flush=True)
 save(HERE/'results/D_MATCHED_MODEL_SCORES.json',result);print('COMPLETE',flush=True)
if __name__=='__main__':main()
