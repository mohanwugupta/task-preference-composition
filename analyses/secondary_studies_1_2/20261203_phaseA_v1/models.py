"""Restricted compositional accounts and stable bounded similarity. No acquisition."""
import numpy as np
from scipy.special import softmax

def kernel_predictions(squared_distance,targets,h,k='all',sorted_indices=None):
 d=np.asarray(squared_distance,float);y=np.asarray(targets,float)
 if h<=0 or d.ndim!=2 or d.shape[1]!=len(y):raise ValueError('Invalid kernel shapes')
 ix=np.argsort(d,axis=1,kind='stable') if sorted_indices is None else sorted_indices
 if k!='all':ix=ix[:,:min(int(k),len(y))]
 dist=np.take_along_axis(d,ix,axis=1);logw=-(dist-dist.min(1,keepdims=True))/(2*h*h);w=softmax(logw,axis=1);q=np.sum(w*y[ix],axis=1)
 return q,dict(effective_neighbors=1/np.sum(w*w,axis=1),min_weight=w.min(1),max_weight=w.max(1))
