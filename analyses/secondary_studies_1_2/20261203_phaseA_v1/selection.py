"""B-only validation, one-SE selection, and independent positive sensitivity."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def select(configs,loss,weights):
 loss=np.asarray(loss,float);weights=np.asarray(weights,float)
 if not np.isfinite(loss).all():raise ValueError('Candidate failure;selection prohibited')
 mean=(loss*weights).sum(1)/weights.sum(1);se=loss.std(1,ddof=1)/np.sqrt(loss.shape[1]);best=int(np.argmin(mean));eligible=np.flatnonzero(mean<=mean[best]+se[best]);df={'none':0,'shared':1,'base_specific':6,'partial_pool':6}
 key=lambda k:(df[configs[k]['mode']],-configs[k]['alpha'],-configs[k]['tau'],configs[k]['mode'])
 winner=int(min(eligible,key=key));return dict(index=winner,configuration=configs[winner],minimum_index=best,minimum_loss=float(mean[best]),minimum_SE=float(se[best]),selected_loss=float(mean[winner]),eligible=eligible.tolist(),means=mean.tolist(),SE=se.tolist(),tie_rule='order df ascending;alpha descending;tau descending;mode lexical')

def calibrate(delta,offset,n,w):
 delta,offset,n,w=map(lambda a:np.asarray(a,float),(delta,offset,n,w))
 def obj(t):
  lam=np.exp(t[0]);eta=lam*delta+offset;return float((n*np.logaddexp(0,eta)-w*eta).sum()+1e-6*t[0]**2),np.array([((n*expit(eta)-w)*lam*delta).sum()+2e-6*t[0]])
 r=minimize(obj,np.zeros(1),jac=True,method='L-BFGS-B',options=dict(maxiter=5000,ftol=1e-11,gtol=1e-7,maxls=40))
 if not r.success:raise RuntimeError(str(r.message))
 return dict(lambda_=float(np.exp(r.x[0])),**{'lambda':float(np.exp(r.x[0]))},log_lambda=float(r.x[0]),objective=float(r.fun),converged=bool(r.success),n=float(n.sum()),gradient=float(r.jac[0]))
