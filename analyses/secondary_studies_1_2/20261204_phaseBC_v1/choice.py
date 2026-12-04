"""Bounded uncertainty accounts with explicit neutral-state interventions."""
import itertools
import numpy as np
from scipy.special import softmax

def state_evaluations(v,p,j,r,model='EU',parameter=None):
 v=np.array(v,float,copy=True);p=np.array(p,float,copy=True);original=v.copy()
 if model=='power':
  p=p**parameter;p/=p.sum(1,keepdims=True)
 if model=='reference':
  for k in [1,2]:
   neutral=np.expand_dims(np.take(original,1,axis=k+1),k+1);v+=(parameter-1)*np.minimum(original-neutral,0)
 if model=='revelation':
  ref=np.expand_dims(original.mean(axis=1),1) if j==0 else np.expand_dims(np.take(original,1,axis=j+1),j+1);v=v+parameter*(original-ref)
 p[j]=np.eye(3)[r]
 if model=='revealed_only':
  for k in [1,2]:
   if k!=j:p[k]=[0,1,0]
 weights=p[0,:,None,None]*p[1,None,:,None]*p[2,None,None,:];EU=(v*weights).sum((1,2,3))
 if model=='worst':EU=(1-parameter)*EU+parameter*np.take(v,r,axis=j+1).min(axis=(1,2))
 return EU

def choice_probabilities(a,b,links,optional,zero_position=False,position=None):
 lam=np.array([l['lambda_optional' if optional else 'lambda_forced'] for l in links]);D=np.array([l['decline'] for l in links]);bias=np.zeros(len(links)) if zero_position else np.array([l['position_optional'] if optional else l['position_forced']/2 for l in links])
 if position is not None:bias[:]=position
 val=np.stack([a,b,D],-1) if optional else np.stack([a,b],-1)
 return softmax(lam[:,None]*val+bias[:,None]*np.linspace(1,-1,val.shape[-1]),-1)

def tie_loss_gradient(theta,base_probability,concentration,counts):
 t,p=theta;default=np.array([p,1-p]+([0.] if base_probability.shape[-1]==3 else []));q=((1-t*concentration[:,:,None])*base_probability+t*concentration[:,:,None]*default).mean(0);q=np.maximum(q,1e-15);dt=(concentration[:,:,None]*(default-base_probability)).mean(0);dp=(t*concentration).mean(0)[:,None]*np.array([1.,-1.]+([0.] if q.shape[-1]==3 else []));n=counts.sum();return float(-(counts*np.log(q)).sum()/n),np.array([-np.sum(counts*dt/q),-np.sum(counts*dp/q)])/n
