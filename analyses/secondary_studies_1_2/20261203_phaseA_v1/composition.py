"""Independent increment pooling, GLS and factorial marginal algebra."""
import itertools
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
import measurement as M

def covariance_at(d,fit):
 o=M.Objective(d,fit['alpha'],fit['mode'],fit['tau']);N=len(d.nodes);P=o.size;D=np.zeros((len(d.rows),P));ix={k:i for i,k in enumerate(d.free)}
 for row,(i,j) in enumerate(zip(d.i,d.j)):
  if i in ix:D[row,ix[i]]=1
  if j in ix:D[row,ix[j]]=-1
 D[:,len(d.free):]=d.z[:,None]*(o.Q[d.bi]+o.Q[d.bj])/2;u,b=o.unpack(np.array(fit['theta']));p=expit(u[d.i]-u[d.j]+d.z*(b[d.bi]+b[d.bj])/2);H=D.T@((d.n*p*(1-p))[:,None]*D);H[:len(d.free),:len(d.free)]+=fit['alpha']*(np.eye(len(d.free))-np.ones((len(d.free),len(d.free)))/N);H[len(d.free):,len(d.free):]+=o.pen
 cv=cho_solve(cho_factor(H),np.eye(P));C=np.zeros((N,N));C[np.ix_(d.free,d.free)]=cv[:len(d.free),:len(d.free)];return C

def increments(d,fit,baseline_ids,single_ids,bases,atoms):
 u=np.array(fit['utilities']);T=np.zeros((len(bases)*len(atoms),len(d.nodes)));a=np.array([u[d.ix[baseline_ids[b]]] for b in bases]);delta=[]
 for j,b in enumerate(bases):
  for k,f in enumerate(atoms):
   row=j*len(atoms)+k;T[row,d.ix[single_ids[b,f]]]=1;T[row,d.ix[baseline_ids[b]]]=-1;delta.append(float(T[row]@u))
 return np.array(delta).reshape(len(bases),len(atoms)),T,a

def gls(delta,cov,a,kind,rhoe=1.,rhod=1.,prepared=None):
 delta=np.asarray(delta,float);K,F=delta.shape;a=np.asarray(a,float);y=delta.ravel()
 if kind=='pooled':return dict(kind=kind,increments=np.tile(delta.mean(0),(K,1)).tolist(),coefficients=delta.mean(0).tolist(),covariance_floor=0.,rho_e=rhoe,rho_d=rhod)
 Z=np.kron(np.ones((K,1)),np.eye(F));D=np.vstack([np.eye(K-1),-np.ones(K-1)]) if K>1 else np.zeros((1,0));Zdev=np.kron(D,np.eye(F));linear=np.column_stack([np.ones(K*F),np.tile(a,K)])
 if kind=='transfer':X=linear;pen=np.zeros((2,2))
 elif kind=='partial':X=np.column_stack([Z,Zdev]);pen=np.zeros((K*F,K*F));pen[F:,F:]=rhod*np.kron(D.T@D,np.eye(F))
 else:
  X=np.column_stack([linear,Z]+([Zdev] if kind=='A_context' else []));pen=np.zeros((X.shape[1],X.shape[1]));pen[2:2+F,2:2+F]=rhoe*np.eye(F)
  if kind=='A_context':pen[2+F:,2+F:]=rhod*np.kron(D.T@D,np.eye(F))
 if prepared is None:
  ev,V=np.linalg.eigh(np.asarray(cov,float));floor=max(ev.max()*1e-8,1e-14);W=(V*(1/np.maximum(ev,floor)))@V.T
 else:W,floor=prepared
 normal=X.T@W@X+pen;rhs=X.T@W@y;coef=cho_solve(cho_factor(normal),rhs);pred=(X@coef).reshape(K,F)
 return dict(kind=kind,increments=pred.tolist(),coefficients=coef.tolist(),rho_e=rhoe,rho_d=rhod,covariance_floor=float(floor),training_GLS_residual=float((y-X@coef)@W@(y-X@coef)),dimensions=len(coef))

def contrasts(values,features):
 def u(s):return values[tuple(sorted(s))]
 pair=[u((a,b))-u((a,))-u((b,))+u(()) for a,b in itertools.combinations(features,2)];total=u(features)-sum(u((f,)) for f in features)+(len(features)-1)*u(())
 return dict(pairs=pair,pair_sum=sum(pair),total_additive_residual=total,extra_triple=total-sum(pair) if len(features)==3 else None)
