"""Training-only standardized, regularized conditional logit; explicit final-choice links."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax,expit

def fit_conditional(x,y,alpha=1.,weights=None):
    x=np.asarray(x,float);y=np.asarray(y)
    if x.ndim!=3 or x.shape[1]!=3 or not np.isfinite(x).all() or len(x)!=len(y):raise ValueError('Finite menu-by-three-candidate features required')
    counts=np.eye(3)[y.astype(int)] if y.ndim==1 else y.astype(float)
    if counts.shape!=(len(x),3) or (counts<0).any():raise ValueError('Invalid category counts')
    mean=x.mean(axis=(0,1));scale=x.std(axis=(0,1));scale[scale<1e-10]=1
    z=(x-mean)/scale
    weights=np.ones(len(x)) if weights is None else np.asarray(weights,float)
    def objective(beta):
        score=z@beta;p=softmax(score,axis=1);tot=counts.sum(axis=1)
        loss=float(np.sum(weights*(tot*logsumexp(score,axis=1)-(counts*score).sum(axis=1)))+.5*alpha*(beta@beta))
        residual=weights[:,None]*(p*tot[:,None]-counts)
        gradient=np.einsum('nkd,nk->d',z,residual)+alpha*beta
        return loss,gradient
    normalization=float(counts.sum())
    def normalized(beta):
        value,gradient=objective(beta);return value/normalization,gradient/normalization
    result=minimize(normalized,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':500,'maxls':60,'ftol':1e-12,'gtol':1e-7})
    if not result.success:raise RuntimeError(str(result.message)+' gradient='+str(float(np.max(abs(result.jac)))))
    return dict(beta=result.x.tolist(),mean=mean.tolist(),scale=scale.tolist(),alpha=alpha,training_menus=len(x),unconstrained=True)

def predict_conditional(fit,x):
    x=np.asarray(x,float)
    return softmax(((x-np.array(fit['mean']))/np.array(fit['scale']))@np.array(fit['beta']),axis=1)

def final_probabilities(a,b,regime,link,decline=None,swap=False):
    if swap:a,b=b,a
    if regime=='forced':
        p=float(expit(link.get('lambda_forced',1)*(a-b)+link.get('position_forced',0)))
        return [p,1-p]
    if regime!='optional' or decline is None:raise ValueError('Optional choice requires calibrated or explicitly sensitivity-labeled decline')
    return softmax(link.get('lambda_optional',1)*np.array([a,b,decline])+np.array([1,0,-1])*link.get('position_optional',0)).tolist()
