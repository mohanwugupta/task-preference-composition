"""Independent A-only penalty sensitivity and B-only base-position diagnostics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,itertools,time
import numpy as np
from scipy.special import expit
import data as D
import measurement as M
import composition as C
import selection as S
from run_measurement import save,load,getpath
HERE=D.HERE

def main():
 data=D.load();A0=D.read(D.REPO/'results/full_consequence_v2/A_BT.json');rows=D.read(D.REPO/'results/full_consequence_v2/A_counts.json');nodes=A0['training_node_ids'];alpha=D.read(HERE/'CONFIG.json')['measurement']['alpha'];assign={r['edge_stage_id']:int(hashlib.sha256(r['edge_stage_id'].encode()).hexdigest()[:8],16)%5 for r in rows};loss=np.zeros((len(alpha),5));weight=np.zeros_like(loss);point=[]
 for k in range(5):
  tr=[r for r in rows if assign[r['edge_stage_id']]!=k];val=[r for r in rows if assign[r['edge_stage_id']]==k];ds=M.Dataset(nodes,['A']*len(nodes),tr,fixed=A0['fixed_utilities']);warm=None
  for ai,a in enumerate(alpha):
   path=HERE/f'study1/A_regularization/fold{k}_alpha{a}.json.gz'
   if path.exists():fit=load(path)
   else:fit=M.fit(ds,a,'shared',1.,warm);save(path,fit)
   warm=fit['theta'];met=M.metrics(val,M.predict(ds,fit,val));loss[ai,k]=met['logloss'];weight[ai,k]=met['n']
 cfg=[dict(alpha=a,mode='shared',tau=1.) for a in alpha];selected=S.select(cfg,loss,weight);chosen=selected['configuration']['alpha'];ds=M.Dataset(nodes,['A']*len(nodes),rows,fixed=A0['fixed_utilities']);full=M.fit(ds,chosen,'shared',1.);save(HERE/'study1/A_regularization/SELECTED.json',dict(selection=selected,fit=full,A_only=True,reserved_A_not_used=True));au=dict(zip(nodes,full['utilities']));Anew=np.array([au[data['atomids'][f]] for f in data['atoms']]);B=load(HERE/'study1/B_selected.json');bds=M.Dataset(B['nodes'],[data['by'][n]['base'] for n in B['nodes']],data['B_rows'],fixed=B['fixed']);delta,T,_=C.increments(bds,B,data['baseline'],data['single'],data['bases'],data['atoms']);cov=T@C.covariance_at(bds,B)@T.T;records=[]
 for kind,param in D.read(HERE/'study1/POOLING_FULL_PARAMETERS.json').items():
  gl=C.gls(delta,cov,Anew,kind,param['rho_e'],param['rho_d']);inc={(b,f):gl['increments'][j][k] for j,b in enumerate(data['bases']) for k,f in enumerate(data['atoms'])};pred=D.predictions(data,B,inc);q=D.probabilities(data,pred,B['base_position'],data['DH']);records.append(dict(model=kind,selected_A_alpha=chosen,**M.metrics(data['DH'],q),parameters=gl))
 save(HERE/'results/A_REGULARIZATION_SENSITIVITY.json',dict(A_selection=selected,rows=records,scope='Independent A-only selection;B pooling penalties held at original-A-trained selections,so conditional sensitivity rather than retuned bank winner',uncertainty='Original A200graph bank retained separately;no false claim that it is re-estimated under this selected A prior'))
 # Complete covariance for four declared order references,without selecting on D.
 positions=[];nodeeffects=[];Br=data['B_rows'];base=[data['by'][n]['base'] for n in B['nodes']];d=M.Dataset(B['nodes'],base,Br,fixed=B['fixed']);cases=[dict(alpha=.01,mode='shared',tau=1.),dict(alpha=1,mode='none',tau=1.),dict(alpha=1,mode='base_specific',tau=1.),dict(alpha=1,mode='partial_pool',tau=1000)]
 for c in cases:
  fit0=load(getpath('full',c));covpath=HERE/f'study1/order_covariances/{c["mode"]}_{c["alpha"]}_{c["tau"]}.json.gz';fit=load(covpath) if covpath.exists() else M.fit(d,c['alpha'],c['mode'],c['tau'],warm=fit0['theta'],covariance=True);o=M.Objective(d,**c);cv=np.array(fit['covariance']);poscv=o.Q@cv[len(d.free):,len(d.free):]@o.Q.T;u=np.array(fit['utilities']);save(HERE/f'study1/order_covariances/{c["mode"]}_{c["alpha"]}_{c["tau"]}.json.gz',fit)
  for j,b in enumerate(d.base_names):
   value=fit['base_position'][b];se=float(np.sqrt(max(poscv[j,j],0)));positions.append(dict(**c,base=b,position=value,SE=se,interval=[value-1.96*se,value+1.96*se],interval_scope='Conditional penalized-curvature/Wald diagnostic;not selection or population interval'))
  ref=np.array(B['utilities']);nodeeffects.append(dict(**c,utility_difference_range=[float(min(u-ref)),float(max(u-ref))],max_absolute_utility_difference=float(max(abs(u-ref))),pair_difference_change_RMS=float(np.sqrt(np.mean(((u[:,None]-u[None])-(ref[:,None]-ref[None]))**2)))))
 save(HERE/'results/B_POSITION_DIAGNOSTICS.json',dict(coefficients=positions,utility_changes=nodeeffects,selection='Primary remains B-only one-SE no-position;alternatives are diagnostics,not selected on D'))
 observed=[]
 for stage,rr in [('B',data['B_rows']),('D_train',data['DT']),('D_reserved',data['DH'])]:
  for b in data['bases']:
   same=[r for r in rr if data['by'][r['i']]['base']==data['by'][r['j']]['base']==b];n=sum(r['n'] for r in same);wins=sum(r['wins'] if r['z']==1 else r['n']-r['wins'] for r in same);observed.append(dict(stage=stage,base=b,physical_A_choices=wins,n=n,share=wins/n,scope='Raw marginal order diagnostic;not independently calibrated position coefficient'))
 save(HERE/'results/RAW_POSITION_SHARES.json',observed);print('COMPLETE',flush=True)
if __name__=='__main__':main()
