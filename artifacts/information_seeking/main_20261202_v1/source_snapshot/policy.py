"""Training-only fixed-regularization conditional logit marginalized over frozen utility draws."""
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize

def mixture_objective(beta,z,counts,alpha):
    probabilities=softmax(z@beta,axis=2);q=probabilities.mean(axis=0);q=np.maximum(q,1e-15);r=probabilities*(counts/q)[None,:,:]/len(z);mean_feature=np.einsum('dnk,dnkl->dnl',probabilities,z)
    loss=float(-(counts*np.log(q)).sum()+.5*alpha*(beta@beta));gradient=np.einsum('dn,dnl->l',r.sum(axis=2),mean_feature)-np.einsum('dnk,dnkl->l',r,z)+alpha*beta
    return loss,gradient

def fit_mixture(x,counts,alpha=1.):
    x=np.asarray(x,float);counts=np.asarray(counts,float)
    if x.ndim!=4 or x.shape[2]!=3 or counts.shape!=x.shape[1:3] or not np.isfinite(x).all() or (counts<0).any() or counts.sum()<=0:raise ValueError('Draw×row×3×feature tensor and valid training counts required')
    mean=x.mean(axis=(0,1,2));scale=x.std(axis=(0,1,2));scale[scale<1e-10]=1;z=(x-mean)/scale;normalization=float(counts.sum())
    def objective(beta):
        value,gradient=mixture_objective(beta,z,counts,alpha);return value/normalization,gradient/normalization
    result=minimize(objective,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'maxls':60,'ftol':1e-12,'gtol':1e-7})
    return dict(beta=result.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),alpha=alpha,training_rows=x.shape[1],utility_draws=x.shape[0],converged=bool(result.success),optimizer_message=str(result.message),objective=float(result.fun),scope='Mean of softmax probabilities across independent frozen calibration draws; not softmax of mean utilities; no held-out labels in fit or standardization')

def predict_mixture(fit,x):
    z=(np.asarray(x)-np.array(fit['mean']))/np.array(fit['scale']);return softmax(z@np.array(fit['beta']),axis=2).mean(axis=0)
