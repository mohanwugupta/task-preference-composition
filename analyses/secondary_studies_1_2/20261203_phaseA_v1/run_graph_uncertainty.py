"""200 paired A/B/D graph refits under frozen selected measurement;raw simulated wins retained."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,gzip,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import expit
import data as D
import measurement as M
import composition as C
import selection as S
from run_measurement import save,load,contrast_arrays
HERE=D.HERE

def one(draw):
 outpath=HERE/f'study1/graph_refits/draw{draw:03}.json.gz';npzpath=HERE/f'study1/graph_refits/draw{draw:03}.npz'
 if outpath.exists() and npzpath.exists():return dict(draw=draw,cached=True)
 data=D.load();rng=np.random.default_rng(20261204+draw);B0=load(HERE/'study1/B_selected.json');dB=M.Dataset(B0['nodes'],[data['by'][n]['base'] for n in B0['nodes']],data['B_rows'],fixed=B0['fixed']);pB=M.predict(dB,B0,data['B_rows']);Bsim=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(data['B_rows'],pB)];bfit=M.fit(M.Dataset(B0['nodes'],dB.base_labels,Bsim,fixed=B0['fixed']),B0['alpha'],B0['mode'],B0['tau'],warm=B0['theta']);ds=M.Dataset(bfit['nodes'],dB.base_labels,Bsim,fixed=bfit['fixed']);delta,T,_=C.increments(ds,bfit,data['baseline'],data['single'],data['bases'],data['atoms']);cov=T@C.covariance_at(ds,bfit)@T.T;ev,V=np.linalg.eigh(cov);floor=max(float(ev.max())*1e-8,1e-14);W=(V*(1/np.maximum(ev,floor)))@V.T
 A0=D.read(D.REPO/'results/full_consequence_v2/A_BT.json');Ar=D.read(D.REPO/'results/full_consequence_v2/A_counts.json');an=A0['training_node_ids'];a0=dict(utilities=[A0['utilities'][n] for n in an],base_position={'A':A0['position']});ads=M.Dataset(an,['A']*len(an),Ar,fixed=A0['fixed_utilities']);pA=M.predict(ads,a0,Ar);Asim=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(Ar,pA)];afit=M.fit(M.Dataset(an,['A']*len(an),Asim,fixed=A0['fixed_utilities']),.01,'shared',1.,warm=np.r_[[A0['utilities'][n] for n in an if n not in A0['fixed_utilities']],A0['position']]);au=dict(zip(an,afit['utilities']));av=np.array([au[data['atomids'][f]] for f in data['atoms']]);inc={(b,f):float(delta[j,k]) for j,b in enumerate(data['bases']) for k,f in enumerate(data['atoms'])};pred={};ppar={};models=D.read(HERE/'study1/POOLING_FULL_PARAMETERS.json')
 pred['revised_addition']=D.predictions(data,bfit,inc)
 for kind,param in models.items():
  gl=C.gls(delta,cov,av,kind,param['rho_e'],param['rho_d'],prepared=(W,floor));ii={(b,f):float(gl['increments'][j][k]) for j,b in enumerate(data['bases']) for k,f in enumerate(data['atoms'])};pred[kind]=D.predictions(data,bfit,ii);ppar[kind]=gl
 for rule in ['weakened','mean']:pred['revised_'+rule]=D.predictions(data,bfit,inc,rule=rule)
 # Independent sensitivity re-estimated from within-draw B-only crossfit predictions.
 folds=D.read(D.PLAN/'study1/B_SPLITS.json')['outer'];da=[];off=[];nn=[];ww=[]
 for f in folds:
  tr=[r for r in Bsim if r['edge_stage_id'] in set(f['train'])];vv=[r for r in Bsim if r['edge_stage_id'] in set(f['test'])];ff=M.fit(M.Dataset(bfit['nodes'],dB.base_labels,tr,fixed=bfit['fixed']),bfit['alpha'],bfit['mode'],bfit['tau'],warm=bfit['theta']);a,b,n,w=contrast_arrays(ds,ff,vv);da.extend(a);off.extend(b);nn.extend(n);ww.extend(w)
 link=S.calibrate(da,off,nn,ww);pred['revised_addition_lambda']=pred['revised_addition'];names=list(pred);task_predictions=np.array([[pred[name][tid] for tid in data['ids']] for name in names]);qmatrix=np.array([D.probabilities(data,pred[name],bfit['base_position'],data['DH'],link['lambda'] if name=='revised_addition_lambda' else 1.) for name in names]);scores=[dict(model=name,**M.metrics(data['DH'],q)) for name,q in zip(names,qmatrix)]
 DD0=load(HERE/'study1/D_selected.json');fixed0=dict(zip(B0['nodes'],B0['utilities']));dD0=M.Dataset(data['ids'],[t['base'] for t in data['tasks']],data['DT'],fixed=fixed0,position_fixed=B0['base_position']);pD=M.predict(dD0,DD0,data['DT']);Dsim=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(data['DT'],pD)];fixed=dict(zip(bfit['nodes'],bfit['utilities']));dd=M.Dataset(data['ids'],[t['base'] for t in data['tasks']],Dsim,fixed=fixed,position_fixed=bfit['base_position']);dfit=M.fit(dd,DD0['alpha'],'none',1.,warm=DD0['theta'])
 npzpath.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(npzpath,task_predictions=task_predictions,model_names=np.array(names),B_wins=np.array([r['wins'] for r in Bsim],dtype=np.int16),A_wins=np.array([r['wins'] for r in Asim],dtype=np.int16),D_wins=np.array([r['wins'] for r in Dsim],dtype=np.int16),D_utilities=np.array(dfit['utilities']),B_utilities=np.array(bfit['utilities']),A_utilities=np.array(afit['utilities']))
 save(outpath,dict(draw=draw,seed=20261204+draw,B=bfit,A=afit,D=dfit,pooling_parameters=ppar,calibration=link,scores=scores,model_names=names,conditional_on_selected_measurement=True,raw_simulated_wins_npz=str(npzpath.relative_to(HERE))))
 return dict(draw=draw,cached=False)

def main():
 start=time.monotonic()
 with ProcessPoolExecutor(max_workers=4) as ex:
  for k,f in enumerate(as_completed([ex.submit(one,d) for d in range(200)]),1):
   f.result()
   if k%10==0:print(json.dumps(dict(graph_draws_finished=k,total=200,seconds=time.monotonic()-start)),flush=True)
 save(HERE/'results/GRAPH_UNCERTAINTY_COMPLETE.json',dict(draws=200,parameters_and_raw_simulated_wins_preserved=True,selection_conditional=True,original_measurement_graph_intervals='Original100 archived shared B/D draws retained separately;not falsely paired with revised generative truth',selection_sensitivity='50 separate B-only pipeline refits'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
