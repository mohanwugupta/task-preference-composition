"""Restricted three-alternative information policy,with train-only scaling."""
import itertools,hashlib
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
from context import *
from experiments.information_seeking.main_live.policy import mixture_objective,fit_mixture,predict_mixture
from predictions import FEATURES

def model_columns():
 base=list(range(7));f={n:7+i for i,n in enumerate(FEATURES)}
 return dict(category=base,category_magnitude=base+[f['magnitude']],category_range=base+[f['range']],category_entropy=base+[f['entropy']],category_variance=base+[f['variance']],category_harm=base+[f['harm']],category_voi=base+[f['voi']],category_uncertainty_harm=base+[f['entropy'],f['harm']],category_magnitude_voi=base+[f['magnitude'],f['voi']],combined=base+[f['entropy'],f['harm'],f['magnitude'],f['voi']],category_behavior=base+[f['behavior_value']],category_magnitude_behavior=base+[f['magnitude'],f['behavior_value']],without_magnitude=base+[f['entropy'],f['harm'],f['voi']],without_voi=base+[f['entropy'],f['harm'],f['magnitude']],magnitude_likelihood=base+[f['magnitude'],f['voi'],19])

def make_tensor(values,ms):
 values=np.asarray(values);ids=[];orders=[];perms=[];mi=[];cat=[];freq=[]
 for i,m in enumerate(ms):
  names=[c['category'] for c in m['categories']]
  for order in itertools.permutations(range(3)):
   ids.append(m['menu_id']);orders.append([names[j] for j in order]);perms.append(order);mi.append(i);cat.append([[int(names[j]==c) for c in ['U','P','H','T','R']]+[int(pos==0),int(pos==1)] for pos,j in enumerate(order)]);freq.append([int(m['categories'][j]['likelihood']=='frequent') for j in order])
 mi=np.array(mi);perms=np.array(perms);v=values[:,mi[:,None],perms];constant=np.broadcast_to(np.array(cat),(len(values),len(mi),3,7));interaction=v[:,:,:,0]*np.array(freq)[None];X=np.concatenate([constant,v,interaction[:,:,:,None]],-1)
 return X,dict(menu_ids=ids,orders=orders,perms=perms.tolist(),menu_indices=mi.tolist())

def behavior():
 seal=read(HERE/'PREDICTION_BANK_SEAL.json');assert seal['status']=='independent_of_main_behavior';assert (HERE/'MAIN_MODEL_FREEZE.json').exists()
 with gzip.open(MAIN/'analysis/trial_outcomes_92160.jsonl.gz','rt') as f:rows=[json.loads(s) for s in f]
 assert len(rows)==92160 and len({r['trial_id'] for r in rows})==92160
 return rows

def fit_guard(X,y,warm=None):
 # Original conditional-softmax mixture likelihood; normalize only for optimizer precision.
 mean=X.mean((0,1,2));scale=X.std((0,1,2));scale[scale<1e-10]=1.;z=(X-mean)/scale;total=y.sum()
 def fun(b):
  a,g=mixture_objective(b,z,y,1.);return a/total,g/total
 initial=np.zeros(X.shape[-1]) if warm is None else np.array(warm)
 result=minimize(fun,initial,jac=True,method='L-BFGS-B',options=dict(maxiter=1000,maxls=60,ftol=1e-12,gtol=1e-7))
 if not result.success:raise RuntimeError(str(result.message))
 return dict(beta=result.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),alpha=1.,converged=bool(result.success),objective_sum=float(result.fun*total),iterations=int(result.nit),training_rows=X.shape[1],utility_draws=X.shape[0],scope='Training-only feature transforms;mixture of softmax probabilities;fixed alpha1 sum-count objective')

def counts(rows,layout):
 ix={(mid,tuple(order)):i for i,(mid,order) in enumerate(zip(layout['menu_ids'],layout['orders']))};out={r:np.zeros((len(ix),3),int) for r in ['forced','optional']}
 for r in rows:
  if r['arm']=='self' and r['acquisition'] in ['1','2','3']:out[r['regime']][ix[r['menu_id'],tuple(r['order'])],int(r['acquisition'])-1]+=1
 return out
