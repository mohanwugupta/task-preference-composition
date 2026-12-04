"""Structural model overlap and actual8term prediction checks;no new fitting."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools,json
from pathlib import Path
import numpy as np
import data as D
import direct_models as F
from run_measurement import load,save
HERE=D.HERE

def main():
 data=D.load();B=load(HERE/'study1/B_selected.json');whole=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),float);generated=np.asarray(np.load(Path(data['external']['semantic_root'])/'variable24_grounded/mean.npy'),float);rep=F.representations(data,B,whole,generated);ids=data['ids'];ix={n:k for k,n in enumerate(ids)};familyrank=[];train=np.arange(len(ids));sum_identity=float(np.max(abs(rep['main'].sum(1)-rep['q'])));quadratic=float(np.max(abs(rep['context'].sum(1)-.5*(rep['s']**2-np.sum((rep['main']*np.array([[B['utilities'][B['nodes'].index(data['single'][t['base'],f])]-B['utilities'][B['nodes'].index(data['baseline'][t['base']])] for f in data['atoms']] for t in data['tasks']]))**2,axis=1)))))
 # Rank is a property of predictor geometry,not a statistical test or mechanism recovery.
 for family in F.FAMILIES:
  X,offset,meta,_,_=F.features(rep,train,family);sing=np.linalg.svd(X[rep['active']],compute_uv=False);rank=int(np.sum(sing>sing.max()*1e-9));familyrank.append(dict(model=family,columns=X.shape[1],numerical_rank=rank,relative_singular_tolerance=1e-9,condition_number=None if sing[-1]<sing[0]*1e-15 else float(sing[0]/sing[-1]),scope='Full candidate input design;does not establish model recovery'))
 save(HERE/'results/MODEL_OVERLAP.json',dict(rank=familyrank,main_indicator_sum_equals_q_max_error=sum_identity,shared_pair_product_quadratic_identity_max_error=quadratic,identities=['sum of atom indicators equals consequence count:count is not an independent linear-main direction','if all pair product coefficients equal κ,pair sum=κ*(s^2-sum(delta_f^2))/2','min(P,N)=(P+N-abs(P-N))/2:valence model re-expresses s,total magnitude and abs(s)','context contributions can split a pair interaction symmetrically or asymmetrically without changing whole-task utility;intrinsic attribution not identified'],ridge_note='Redundant coordinates can change the effective ridge penalty even when unpenalized hypothesis classes coincide.'))
 contrasts=[]
 for fold in ['global_reserved_pair_benchmark','double_to_triple']:
  for family in F.FAMILIES+['pair_pure']:
   folder=HERE/'study1/D_bank'/fold/family;p=folder/'PREDICTIONS.npz'
   if not p.exists():continue
   u=np.load(p)['task_utilities'];extra=[];pair_total=[];res=[]
   for t in data['tasks']:
    if t['q']!=3:continue
    b=t['base'];S=t['active'];base=u[ix[data['baseline'][b]]];su=sum(u[ix[data['single'][b,f]]] for f in S);pu=sum(u[ix[data['lookup'][b,tuple(sorted(pair))]]] for pair in itertools.combinations(S,2));ex=u[ix[t['id']]]-pu+su-base;pi=pu-2*su+3*base;extra.append(float(ex));pair_total.append(float(pi));res.append(float(u[ix[t['id']]]-su+2*base))
   contrasts.append(dict(fold=fold,model=family,n_triples=len(extra),mean_extra_triple=float(np.mean(extra)),mean_pair_sum=float(np.mean(pair_total)),mean_total_additive_residual=float(np.mean(res)),max_identity_error=float(max(abs(np.array(res)-np.array(pair_total)-np.array(extra)))),scope='Model-implied contrasts;controlled pair/context models include count/length nuisance and known-node conventions,so not pure zero-extra models',actual_zero_extra_contract=family=='pair_pure'))
 save(HERE/'results/A7_MODEL_IMPLIED_EXTRA_TRIPLES.json',contrasts);print('COMPLETE',flush=True)
if __name__=='__main__':main()
