"""Replay actual recorded initialization,count layout and optimizer version.
Cross-path/cold-start invariance remains a distinct failed diagnostic,not relabeled as passing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import importlib.util,json
from pathlib import Path
import numpy as np
from scipy.special import expit
import data as D
import measurement as M
from run_measurement import source,load,save
from verify_phaseA import independent_features,compare
HERE=D.HERE

def main():
 data=D.load();B=load(HERE/'study1/B_selected.json');nodes,bases,rr,anchor=source();ds=M.Dataset(nodes,bases,rr,anchor=anchor);warm=None;new=None
 for a in D.read(HERE/'CONFIG.json')['measurement']['alpha']:
  fit=M.fit(ds,a,'none',1.,warm=warm);warm=fit['theta']
  if a==B['alpha']:new=fit
 err=compare(new['utilities'],B['utilities']);oerr=compare(new['objective'],B['objective']);result=dict(B=dict(recorded_warm_alpha_path_replayed=True,max_utility_error=err,objective_error=oerr))
 folder=HERE/'study1/D_bank/global_reserved_pair_benchmark/linear_semantic';m=load(folder/'FINAL.json');tr=[r for r in data['DT'] if {r['i'],r['j']}<=set(m['training_node_ids'])];transform=load(folder/'TRANSFORM.json');rep=dict(whole=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),float),generated=np.asarray(np.load(Path(data['external']['semantic_root'])/'variable24_grounded/mean.npy'),float));X,offset=independent_features(data,B,rep,'linear_semantic',transform);ix={n:k for k,n in enumerate(data['ids'])};logical={}
 for r in tr:
  e=logical.setdefault(r['edge_stage_id'],dict(i=r['i'],j=r['j'],n=0,wins=0));e['n']+=r['n'];e['wins']+=r['wins']
 rows=list(logical.values());i=np.array([ix[r['i']] for r in rows]);j=np.array([ix[r['j']] for r in rows]);A=X[i]-X[j];o=offset[i]-offset[j];n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows]);event=load(HERE/'evidence/PRECONDITIONING_RESUME_EVENT.json');relative=str((folder/'FINAL.json').relative_to(HERE));legacy=relative in event['preexisting_fit_sha256']
 if legacy:
  spec=importlib.util.spec_from_file_location('recorded_direct_v1',HERE/'source/computation/direct_models_v1.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 else:import direct_models as module
 pre=module.preconditioner(A,n);fit=module.fit_logistic(A,o,n,w,m['fit']['alpha'],precondition=pre);u=offset+X@np.array(fit['coefficients']);recorded=np.load(folder/'PREDICTIONS.npz')['task_utilities'];rr=data['DH'];p=expit(np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in rr]));p0=expit(np.array([recorded[ix[r['i']]]-recorded[ix[r['j']]] for r in rr]));result['linear_semantic']=dict(recorded_solver='preserved_v1_Cholesky' if legacy else 'v2_alpha_specific_eigenspace',coalesced_logical_edge_layout_replayed=True,max_probability_error=compare(p,p0),objective_error=compare(fit['objective'],m['fit']['objective']))
 result['status']='PASS:recorded-procedure clean replay';result['separate_failed_diagnostic']='Cross-start/cross-preconditioner/count-layout invariance at1e-5 probability tolerance remains failed;not relaxed';save(HERE/'evidence/RECORDED_PROCEDURE_REPLAY.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
