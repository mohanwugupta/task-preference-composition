"""Observed-count restricted D model bank with exact gradients and known-node overrides."""
import time,itertools
import numpy as np
from scipy.optimize import minimize,LinearConstraint
from scipy.special import expit
from scipy.linalg import cholesky,solve_triangular

def objective(beta,X,offset,n,w,alpha):
 eta=offset+X@beta;r=n*expit(eta)-w
 return float((n*np.logaddexp(0,eta)-w*eta).sum()+alpha/2*np.dot(beta,beta)),X.T@r+alpha*beta

def preconditioner(X,n):
 H=X.T@((n*.25)[:,None]*X);ev,V=np.linalg.eigh(H)
 return dict(eigenvalues=np.maximum(ev,0.),eigenvectors=V,projected=X@V)

def fit_logistic(X,offset,n,w,alpha,bounds=None,constraint=None,precondition=None,warm=None):
 X,offset,n,w=map(lambda x:np.asarray(x,float),(X,offset,n,w));start=time.monotonic();P=X.shape[1]
 if precondition is not None:
  if isinstance(precondition,dict):
   ev=precondition['eigenvalues'];V=precondition['eigenvectors'];scale=np.sqrt(ev+alpha);R=V/scale;Z=precondition['projected']/scale
  else:R,Z=precondition
  def fun(z):
   b=R@z;eta=offset+Z@z;r=n*expit(eta)-w
   return float((n*np.logaddexp(0,eta)-w*eta).sum()+alpha/2*(b@b)),Z.T@r+alpha*(R.T@b)
  initial=np.zeros(P) if warm is None else (precondition['eigenvectors'].T@warm)*scale if isinstance(precondition,dict) else np.linalg.solve(R,warm)
 else:fun=lambda b:objective(b,X,offset,n,w,alpha);initial=np.zeros(P) if warm is None else warm
 method='SLSQP' if constraint is not None else 'L-BFGS-B';constraints=() if constraint is None else (LinearConstraint(constraint,-1.,np.inf),);attempts=[]
 for maximum in [2000,4000]:
  options=dict(maxiter=maximum,ftol=1e-10) if method=='SLSQP' else dict(maxiter=maximum,ftol=1e-11,gtol=1e-7,maxls=60)
  result=minimize(fun,initial,jac=True,method=method,bounds=bounds,constraints=constraints,options=options);attempts.append(dict(success=bool(result.success),message=str(result.message),objective=float(result.fun),iterations=int(result.nit)));initial=result.x
  if result.success:break
 if not result.success or not np.isfinite(result.fun):raise RuntimeError(str(attempts))
 beta=R@result.x if precondition is not None else result.x;eta=offset+X@beta;return dict(coefficients=beta.tolist(),objective=float(result.fun),alpha=alpha,converged=bool(result.success),attempts=attempts,gradient_max=float(np.max(abs(objective(beta,X,offset,n,w,alpha)[1]))),seconds=time.monotonic()-start,logits=eta.tolist(),solver=method,preconditioned_equivalent_objective=precondition is not None)

FAMILIES=['numeric','additive','nonlinear','valence','context','context_base','pair_only','linear_main','linear_semantic','linear_semantic_raw','linear_generated']

def representations(data,B,whole,generated):
 N=len(data['tasks']);atoms=data['atoms'];am={f:i for i,f in enumerate(atoms)};bases=data['bases'];bm={b:i for i,b in enumerate(bases)};u=dict(zip(B['nodes'],B['utilities']));delta={(b,f):u[data['single'][b,f]]-u[data['baseline'][b]] for b in bases for f in atoms};S=[];P=[];NN=[];main=np.zeros((N,len(atoms)));base=np.array([u[data['baseline'][t['base']]] for t in data['tasks']]);q=np.array([t['q'] for t in data['tasks']]);active=q>=2;known=np.array([t['id'] in u for t in data['tasks']]);pairs=sorted({tuple(p) for t in data['tasks'] for p in itertools.combinations(t['active'],2)});pi={p:j for j,p in enumerate(pairs)};pair=np.zeros((N,len(pairs)));dpairs=sorted({tuple(sorted([f[0][0],g[0][0]])) for f,g in pairs});di={p:j for j,p in enumerate(dpairs)};context=np.zeros((N,len(dpairs)))
 for i,t in enumerate(data['tasks']):
  dd=[delta[t['base'],f] for f in t['active']];S.append(sum(dd));P.append(sum(max(v,0) for v in dd));NN.append(sum(max(-v,0) for v in dd))
  for f in t['active']:main[i,am[f]]=1
  for f,g in itertools.combinations(t['active'],2):pair[i,pi[f,g]]=1;context[i,di[tuple(sorted([f[0][0],g[0][0]]))]]+=delta[t['base'],f]*delta[t['base'],g]
 return dict(s=np.array(S),positive=np.array(P),negative=np.array(NN),base=base,q=q,known=known,active=active,main=main,pair=pair,context=context,base_s=np.array([[S[i]*((t['base']==b)-(t['base']==bases[-1])) for b in bases[:-1]] for i,t in enumerate(data['tasks'])]),whole=whole,generated=generated,numeric=np.column_stack([np.ones(N),np.log1p([len(t['text']) for t in data['tasks']]),q]),pair_keys=pairs,dimension_pairs=dpairs)

def features(rep,train_indices,family):
 train=np.array(train_indices,int);s=rep['s'];c=max(float(s[train].std()),1e-6);core=np.zeros((len(s),0));center=False
 if family=='additive':core=s[:,None]
 elif family=='nonlinear':core=np.column_stack([s,np.tanh(s/c)])
 elif family=='valence':core=np.column_stack([rep['positive'],-rep['negative'],np.minimum(rep['positive'],rep['negative'])])
 elif family=='context':core=rep['context']
 elif family=='context_base':core=np.column_stack([rep['context'],rep['base_s']])
 elif family=='pair_only':core=rep['pair']
 elif family=='linear_main':core=rep['main']
 elif family in ['linear_semantic','linear_semantic_raw']:core=rep['whole'];center=True
 elif family=='linear_generated':core=rep['generated'];center=True
 nu=rep['numeric'].copy()
 if family=='linear_semantic_raw':nu=nu[:,:1]
 nmean=nu[train].mean(0);nmean[0]=0.;nscale=nu[train].std(0);nscale[nscale<1e-10]=1.;nu=(nu-nmean)/nscale
 mean=core[train].mean(0) if center else np.zeros(core.shape[1]);scale=core[train].std(0);scale[scale<1e-10]=1.;X=np.column_stack([(core-mean)/scale,nu]);X[rep['known']]=0.;offset=rep['base']+s;bounds=None;constraint=None
 if family=='valence':bounds=[(-scale[j],None) if j in [0,1] else (None,None) for j in range(X.shape[1])]
 if family=='nonlinear':
  bounds=[(-scale[0],None)]+[(None,None)]*(X.shape[1]-1);constraint=np.zeros((1,X.shape[1]));constraint[0,0]=1/scale[0];constraint[0,1]=1/(scale[1]*c)
 return X,offset,dict(family=family,training_indices=train.tolist(),core_mean=mean.tolist(),core_scale=scale.tolist(),numeric_mean=nmean.tolist(),numeric_scale=nscale.tolist(),nonlinear_c=c,core_dimensions=core.shape[1],dimensions=X.shape[1],independent_additive_offset=True,known_B_override=True,ridge_center='zero learned departures from independent additive prediction;all coefficients standardized'),bounds,constraint
