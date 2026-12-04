"""Checkpoint2 independent Study1 anchor proposal only;does not open Study2 main data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json
import numpy as np
import data as D
import measurement as M
import composition as C
from run_measurement import save,load
HERE=D.HERE

def main():
 data=D.load();Aold=D.read(D.REPO/'results/full_consequence_v2/A_BT.json');selected=load(HERE/'study1/A_regularization/SELECTED.json');A=selected['fit'];A_nodes=A['nodes'];an={n:i for i,n in enumerate(A_nodes)};B=load(HERE/'study1/B_selected.json');DD=load(HERE/'study1/D_selected.json');Ar=D.read(D.REPO/'results/full_consequence_v2/A_counts.json');ads=M.Dataset(A_nodes,['A']*len(A_nodes),Ar,fixed=A['fixed']);p=M.predict(ads,A,Ar);draws=[]
 for d in range(200):
  f=HERE/f'study1/proposed_source_A/draw{d:03}.json.gz';n=HERE/f'study1/proposed_source_A/draw{d:03}.npz'
  if f.exists():fit=load(f)
  else:
   rng=np.random.default_rng(20261204+200000+d);rr=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(Ar,p)];fit=M.fit(M.Dataset(A_nodes,['A']*len(A_nodes),rr,fixed=A['fixed']),A['alpha'],'shared',1.,warm=A['theta']);save(f,fit);np.savez_compressed(n,A_wins=np.array([r['wins'] for r in rr],dtype=np.int16))
  draws.append(fit['utilities'])
 bu=dict(zip(B['nodes'],B['utilities']));delta=np.array([[bu[data['single'][b,f]]-bu[data['baseline'][b]] for f in data['atoms']] for b in data['bases']]);av=np.array([A['utilities'][an[data['atomids'][f]]] for f in data['atoms']]);coef=np.linalg.lstsq(np.column_stack([np.ones(delta.size),np.tile(av,6)]),delta.ravel(),rcond=None)[0];ds=M.Dataset(B['nodes'],[data['by'][n]['base'] for n in B['nodes']],data['B_rows'],fixed=B['fixed']);dv,T,_=C.increments(ds,B,data['baseline'],data['single'],data['bases'],data['atoms']);cov=T@C.covariance_at(ds,B)@T.T;gls=C.gls(dv,cov,av,'transfer');point=dict(A=dict(zip(A_nodes,A['utilities'])),B_D=dict(zip(DD['nodes'],DD['utilities'])));np.savez_compressed(HERE/'study1/PROPOSED_SOURCE_BANK_DRAWS.npz',A=np.array(draws),A_node_ids=np.array(A_nodes),B_D=np.array([np.load(HERE/f'study1/graph_refits/draw{d:03}.npz')['D_utilities'] for d in range(200)]),B_D_node_ids=np.array(DD['nodes']))
 save(HERE/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json',dict(status='Checkpoint2 proposal;not a completed Study2 predictor bank',recommended_source=dict(A_alpha=A['alpha'],A_position=A['base_position']['A'],B_alpha=B['alpha'],B_order_model=B['mode'],D_train_alpha=DD['alpha'],basis='Each source measurement selection independent of Study2 main;A/B penalties selected on their own measurement data,D on Dtrain only'),point_anchors=point,original_A_sensitivity=Aold['utilities'],bridge_OLS=dict(intercept=float(coef[0]),slope=float(coef[1]),fit_source='432 independently measured B singleton-minus-base increments'),bridge_GLS=gls,uncertainty=dict(paired_source_draws=200,path='study1/PROPOSED_SOURCE_BANK_DRAWS.npz',A_selected_prior_draws='study1/proposed_source_A',B_D_joint_draws='study1/graph_refits',primary_PhaseA_A0_draws_retained=True),includes_source_composed_task_anchors=True,why='Study2 new-B calibration fixed4164 historical B/D source nodes,not merely438 B nodes;all must be on the revised task scale',not_yet_reestimated=['20newStudy2 outcomes','120newStudy2 singletons','5neutral outcomes/30neutral task realizations','decline utility','common/separate final choice sensitivity and position','all640menu predictions'],requires_checkpoint2_approval=True,PhaseB_not_started=True,no_Study2_main_data_used=True,no_new_acquisition=True,source_prior_bank_preserved=True))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
