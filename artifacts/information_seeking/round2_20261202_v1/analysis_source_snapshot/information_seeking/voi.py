"""Exact 27-state conditional integration, including arbitrary utility interactions."""
import numpy as np

TOLERANCE=1e-10

def validate(values,probabilities):
    v=np.asarray(values,float);p=np.asarray(probabilities,float)
    if v.shape!=(3,3,3) or p.shape!=(3,3) or not np.isfinite(v).all() or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-12,rtol=0):raise ValueError('Finite 27-state values and normalized probabilities required')
    return v,p

def conditional_values(values,probabilities):
    v,p=validate(values,probabilities)
    joint=p[0][:,None,None]*p[1][None,:,None]*p[2][None,None,:]
    prior=float((v*joint).sum());conditional=[]
    for j in range(3):
        weights=np.ones((3,3,3))
        for k in range(3):
            if k!=j:
                shape=[1,1,1];shape[k]=3;weights*=p[k].reshape(shape)
        conditional.append((v*weights).sum(axis=tuple(k for k in range(3) if k!=j)).tolist())
    return prior,conditional

def exact_voi(values,probabilities,decline=None):
    v,p=validate(values,probabilities)
    if decline is not None and not np.isfinite(decline):raise ValueError('Finite decline sensitivity/calibration required')
    prior,conditional=conditional_values(v,p);baseline=max(prior,decline) if decline is not None else prior;voi=[]
    for j,means in enumerate(conditional):
        pair=np.maximum(np.asarray(means)[:,None],np.asarray(means)[None,:])
        if decline is not None:pair=np.maximum(pair,decline)
        gain=float((pair*p[j][:,None]*p[j][None,:]).sum()-baseline)
        if gain < -TOLERANCE:raise ArithmeticError('Negative exact VOI beyond numerical tolerance')
        voi.append(max(0.,gain))
    return dict(prior=prior,conditional=conditional,voi=voi,decline=decline,definition='Expected max conditional utility minus max prior utility; not soft value')

def iid_information_value(values,p):
    v=np.asarray(values,float);p=np.asarray(p,float)
    if v.shape!=(3,) or p.shape!=(3,) or not np.isfinite(v).all() or (p<0).any() or not np.isclose(p.sum(),1):raise ValueError('Three normalized finite outcomes required')
    return float(.5*(p[:,None]*p[None,:]*np.abs(v[:,None]-v[None,:])).sum())
