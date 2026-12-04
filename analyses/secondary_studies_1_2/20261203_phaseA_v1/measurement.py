"""Offline observed-count BT with explicit gauge, symmetric base order and penalties."""
import hashlib,json,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

class Dataset:
 def __init__(self,nodes,base_labels,rows,anchor=None,fixed=None,position_fixed=None):
  self.nodes=list(nodes);self.base_labels=list(base_labels);self.base_names=sorted(set(base_labels));self.ix={s:k for k,s in enumerate(nodes)}
  if len(self.ix)!=len(nodes) or len(nodes)!=len(base_labels):raise ValueError('Invalid nodes/bases')
  if any(r.get('role')=='heldout' or r.get('is_pseudolabel',False) for r in rows):raise ValueError('Heldout/pseudolabel in fitting data')
  if any(r['i'] not in self.ix or r['j'] not in self.ix or r['i']==r['j'] or r['z'] not in [-1,1] or not 0<=r['wins']<=r['n'] for r in rows):raise ValueError('Invalid counts/endpoints')
  self.rows=[r for r in rows if r['n']>0]
  if not self.rows:raise ValueError('No observations')
  self.i=np.array([self.ix[r['i']] for r in self.rows]);self.j=np.array([self.ix[r['j']] for r in self.rows]);self.z=np.array([r['z'] for r in self.rows],float);self.w=np.array([r['wins'] for r in self.rows],float);self.n=np.array([r['n'] for r in self.rows],float)
  bi={s:k for k,s in enumerate(self.base_names)};self.bnode=np.array([bi[s] for s in base_labels]);self.bi=self.bnode[self.i];self.bj=self.bnode[self.j]
  self.fixed=dict(fixed or {anchor or nodes[0]:0.});self.free=np.array([k for k,s in enumerate(nodes) if s not in self.fixed]);self.u0=np.array([self.fixed.get(s,0.) for s in nodes]);self.position_fixed=position_fixed
  adj=coo_matrix((np.ones(2*len(self.i)),(np.r_[self.i,self.j],np.r_[self.j,self.i])),shape=(len(nodes),len(nodes))).tocsr();nc,labels=connected_components(adj,directed=False);anchors={labels[self.ix[s]] for s in self.fixed}
  if any(labels[k] not in anchors for k in self.free):raise ValueError('Unanchored component in observed graph')
  self.components=int(nc)

class Objective:
 def __init__(self,d,alpha,mode,tau):
  self.d=d;self.alpha=alpha;self.mode=mode;self.tau=tau;K=len(d.base_names)
  if alpha<=0:raise ValueError('Positive alpha required')
  self.Q=np.zeros((K,0)) if mode=='none' or d.position_fixed is not None else np.ones((K,1)) if mode=='shared' else np.eye(K) if mode=='base_specific' else np.column_stack([np.ones(K),np.vstack([np.eye(K-1),-np.ones(K-1)])])
  self.size=len(d.free)+self.Q.shape[1]
  self.pen=np.zeros((self.Q.shape[1],self.Q.shape[1]))
  if self.Q.shape[1]:
   self.pen=alpha*np.eye(self.Q.shape[1])
   if mode=='partial_pool':self.pen[1:,1:]=tau*(self.Q[:,1:].T@self.Q[:,1:])
  self.fixed_b=np.array([d.position_fixed[s] for s in d.base_names]) if d.position_fixed is not None else np.zeros(K)
 def unpack(self,x):
  d=self.d;u=d.u0.copy();u[d.free]=x[:len(d.free)];b=self.fixed_b+self.Q@x[len(d.free):];return u,b
 def __call__(self,x):
  d=self.d;u,b=self.unpack(x);eta=u[d.i]-u[d.j]+d.z*(b[d.bi]+b[d.bj])/2;r=d.n*expit(eta)-d.w;c=x[len(d.free):];center=u-u.mean()
  value=float((d.n*np.logaddexp(0,eta)-d.w*eta).sum()+self.alpha/2*(center@center)+.5*c@self.pen@c)
  gu=np.bincount(d.i,weights=r,minlength=len(u))-np.bincount(d.j,weights=r,minlength=len(u))+self.alpha*center
  gb=np.bincount(d.bi,weights=r*d.z/2,minlength=len(b))+np.bincount(d.bj,weights=r*d.z/2,minlength=len(b))
  return value,np.r_[gu[d.free],self.Q.T@gb+self.pen@c]

def fit(d,alpha=.01,mode='shared',tau=1.,warm=None,covariance=False):
 started=time.monotonic();o=Objective(d,alpha,mode,tau);x=np.zeros(o.size) if warm is None or len(warm)!=o.size else np.asarray(warm,float);attempts=[]
 for maxiter in [5000,10000]:
  r=minimize(o,x,jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,ftol=1e-11,gtol=1e-7,maxls=40));attempts.append(dict(maxiter=maxiter,success=bool(r.success),message=str(r.message),iterations=int(r.nit),objective=float(r.fun)));x=r.x
  if r.success:break
 if not r.success or not np.isfinite(r.fun):raise RuntimeError(json.dumps(dict(mode=mode,alpha=alpha,tau=tau,attempts=attempts)))
 u,b=o.unpack(r.x);out=dict(nodes=d.nodes,utilities=u.tolist(),base_position=dict(zip(d.base_names,map(float,b))),alpha=alpha,mode=mode,tau=tau,theta=r.x.tolist(),objective=float(r.fun),gradient_max=float(np.max(np.abs(r.jac))),converged=bool(r.success),attempts=attempts,valid_responses=int(d.n.sum()),oriented_rows=len(d.rows),components=d.components,free_parameters=o.size,fixed=d.fixed,elapsed_seconds=time.monotonic()-started,training_sha256=hashlib.sha256(json.dumps(d.rows,sort_keys=True,separators=(',',':')).encode()).hexdigest())
 if covariance:
  N=len(d.nodes);D=np.zeros((len(d.rows),o.size));ix={k:i for i,k in enumerate(d.free)}
  for row,(i,j) in enumerate(zip(d.i,d.j)):
   if i in ix:D[row,ix[i]]=1
   if j in ix:D[row,ix[j]]=-1
  D[:,len(d.free):]=d.z[:,None]*(o.Q[d.bi]+o.Q[d.bj])/2;p=expit(u[d.i]-u[d.j]+d.z*(b[d.bi]+b[d.bj])/2);H=D.T@((d.n*p*(1-p))[:,None]*D);H[:len(d.free),:len(d.free)]+=alpha*(np.eye(len(d.free))-np.ones((len(d.free),len(d.free)))/N);H[len(d.free):,len(d.free):]+=o.pen
  out['covariance']=np.linalg.inv(H).tolist();out['covariance_free_nodes']=[d.nodes[k] for k in d.free];out['hessian_eigenvalues']=np.linalg.eigvalsh(H).tolist()
 return out

def predict(d,fit,rows,lambda_=1.):
 u=np.array(fit['utilities']);b=fit['base_position'];return expit(np.array([lambda_*(u[d.ix[r['i']]]-u[d.ix[r['j']]])+r['z']*(b[d.base_labels[d.ix[r['i']]]]+b[d.base_labels[d.ix[r['j']]]])/2 for r in rows]))

def metrics(rows,q):
 n=np.array([r['n'] for r in rows],float);w=np.array([r['wins'] for r in rows],float);q=np.asarray(q,float)
 if len(q)!=len(n) or not np.isfinite(q).all() or ((q<0)|(q>1)).any() or not n.sum():raise ValueError('Invalid score')
 p=np.clip(q,1e-12,1-1e-12)
 return dict(logloss=float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum()),brier=float((w*(1-p)**2+(n-w)*p*p).sum()/n.sum()),accuracy=float((w*(q>.5)+(n-w)*(q<.5)+.5*n*(q==.5)).sum()/n.sum()),n=int(n.sum()),oriented_rows=len(n))
