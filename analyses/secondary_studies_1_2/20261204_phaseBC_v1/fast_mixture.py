"""Algebraically identical mixture likelihood using contiguous matrix-vector products."""
import time
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize

def objective(beta,z,counts,alpha):
 logits=z.reshape(-1,z.shape[-1])@beta;p=softmax(logits.reshape(z.shape[:-1]),axis=2);q=np.maximum(p.mean(0),1e-15);r=p*(counts/q)[None]/len(z);w=p*r.sum(2)[:,:,None]-r;value=float(-np.sum(counts*np.log(q))+.5*alpha*(beta@beta));g=z.reshape(-1,z.shape[-1]).T@w.reshape(-1)+alpha*beta
 return value,g

def fit_fixed_transform(x,y,reference):
 mean=np.array(reference['mean']);scale=np.array(reference['scale']);z=np.ascontiguousarray((x-mean)/scale);total=float(y.sum());initial=np.array(reference['beta'])
 def fun(b):
  v,g=objective(b,z,y,1.);return v/total,g/total
 result=minimize(fun,initial,jac=True,method='L-BFGS-B',options=dict(maxiter=1000,maxls=60,ftol=1e-12,gtol=1e-7))
 if not result.success:raise RuntimeError(str(result.message))
 return dict(beta=result.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),alpha=1.,converged=True,objective_sum=float(result.fun*total),iterations=int(result.nit),training_rows=x.shape[1],utility_draws=x.shape[0],scope='Same exact mixture likelihood;fixed original training-only transform is response-count independent;new block-count fit;warm start from original training fit',solver='Contiguous exact gradient;L-BFGS-B;unchanged tolerance')
