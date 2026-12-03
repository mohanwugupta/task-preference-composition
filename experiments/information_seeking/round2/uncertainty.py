"""Joint proper-prior uncertainty, regularization sensitivity, and unpenalized conditional profiles."""
from pathlib import Path
import json,gzip
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize_scalar,brentq
from ..common import freeze,csv_write
from .bracketing import updated_fit,combined_counts,original_state,identification

def log_density(fit,rows):
    names=list(fit['utilities']);index={n:i for i,n in enumerate(names)};free=fit['covariance_parameters'];ix=np.array([index[n] for n in free]);base=np.array([fit['utilities'][n] for n in names]);i=np.array([index[r['i']] for r in rows]);j=np.array([index[r['j']] for r in rows]);z=np.array([r['z'] for r in rows]);w=np.array([r['wins'] for r in rows]);n=np.array([r['n'] for r in rows]);alpha=fit['regularizer']
    def objective(values):
        u=base.copy();u[ix]=values;score=u[i]-u[j]+fit['position']*z;centered=u-u.mean();err=w-n*expit(score)
        value=float((w*score-n*np.logaddexp(0,score)).sum()-.5*alpha*(centered@centered))
        gradient=(np.bincount(i,weights=err,minlength=len(u))-np.bincount(j,weights=err,minlength=len(u)))[ix]-alpha*centered[ix]
        return value,gradient
    return objective,free,base[ix]

def sample_joint(fit,rows,seed=20261202,draws=1000,burn=300):
    objective,names,mode=log_density(fit,rows);cov=np.array(fit['covariance']);L=np.linalg.cholesky(cov+np.eye(len(mode))*1e-10);chains=[];acceptance=[]
    for chain in range(2):
        rng=np.random.default_rng(seed+chain);q=rng.normal(0,.1,len(mode));eps=.15;values=[];accepted=[]
        def lp(q):
            value,gradient=objective(mode+L@q);return value,L.T@gradient
        value,gradient=lp(q)
        for iteration in range(burn+draws):
            p=rng.normal(size=len(mode));p0=p.copy();proposal=q.copy();newvalue=value;newgrad=gradient.copy();step=eps*rng.uniform(.8,1.2);p+=.5*step*newgrad
            for k in range(int(rng.integers(6,15))):
                proposal+=step*p;newvalue,newgrad=lp(proposal);p+=step*newgrad
            p-=.5*step*newgrad
            ratio=newvalue-value+.5*(p0@p0-p@p)
            accept=bool(np.isfinite(ratio) and np.log(rng.random())<min(0.,ratio))
            if accept:q=proposal;value=newvalue;gradient=newgrad
            accepted.append(accept)
            if iteration<burn and (iteration+1)%25==0:eps=float(np.clip(eps*np.exp(.5*(np.mean(accepted[-25:])-.75)),.005,.8))
            if iteration>=burn:values.append((mode+L@q).tolist())
        chains.append(values);acceptance.append(float(np.mean(accepted[burn:])))
    a=np.array(chains);within=a.var(axis=1,ddof=1).mean(axis=0);between=draws*a.mean(axis=1).var(axis=0,ddof=1);rhat=np.sqrt(((draws-1)/draws*within+between/draws)/np.maximum(within,1e-15))
    # Initial-positive-sequence ESS approximation; all chains and diagnostics are retained.
    ess=[]
    for d in range(a.shape[2]):
        centered=a[:,:,d]-a[:,:,d].mean(axis=1,keepdims=True);variance=np.mean(centered**2);rho=[]
        for lag in range(1,min(300,draws//2)):
            value=float(np.mean(centered[:,:-lag]*centered[:,lag:])/max(variance,1e-15))
            if value<=0:break
            rho.append(value)
        ess.append(float(2*draws/(1+2*sum(rho))))
    return dict(parameters=names,chains=chains,acceptance=acceptance,Rhat=rhat.tolist(),ESS=ess,converged=bool(max(rhat)<1.1 and min(ess)>=100),scope='Conditional joint posterior under proper Gaussian L2 prior and fixed archived anchors. Saturation/open likelihood bounds and regularization sensitivity are reported separately; this is not a population confidence interval.')

def conditional_profiles(fit,rows,targets):
    output=[];u=fit['utilities'];beta=fit['position'];ids={r['target']:r for r in identification(fit,rows,targets)}
    for target in targets:
        local=[r for r in rows if target in (r['i'],r['j'])];sign=np.array([1 if r['i']==target else -1 for r in local]);offset=np.array([(-u[r['j']] if r['i']==target else u[r['i']])+beta*r['z'] for r in local]);n=np.array([r['n'] for r in local]);w=np.array([r['wins'] for r in local])
        def ll(v):
            score=sign*v+offset;return float((w*score-n*np.logaddexp(0,score)).sum())
        point=u[target];bounds=[point-128,point+128];result=minimize_scalar(lambda v:-ll(v),bounds=bounds,method='bounded');best=ll(result.x);interval=[]
        for side,bound in [(-1,bounds[0]),(1,bounds[1])]:
            if best-ll(bound)<1.920729410347062:interval.append(None)
            else:
                left,right=sorted([result.x,bound]);interval.append(float(brentq(lambda v:best-ll(v)-1.920729410347062,left,right)))
        item=ids[target];output.append(dict(target=target,point=point,conditional_likelihood_interval=interval,**{k:v for k,v in item.items() if k!='target'},scope='Unpenalized conditional profile holding other free utilities at fitted values; directed-path flags detect joint separation; joint uncertainty uses posterior draws. Null endpoint means no finite bound in searched128-unit direction.'))
    return output

def run(root):
    if (Path(root)/'uncertainty/DIAGNOSTICS.json').exists():
        raise FileExistsError('Completed uncertainty analysis is immutable; use a fresh versioned analysis root')
    root=Path(root);out=root/'uncertainty';out.mkdir(exist_ok=True);d=original_state();summary=[]
    for scale in ['A','B']:
        rows=combined_counts(root,scale)
        for alpha in [.001,.01,.1,1.]:
            name=scale+'_alpha'+str(alpha);fit=updated_fit(root,scale,alpha,covariance=True);freeze(out/(name+'_fit.json'),fit)
            path=out/(name+'_posterior.json.gz')
            if not path.exists():
                sample=sample_joint(fit,rows,seed=20261202+(0 if scale=='A' else 100))
                with gzip.open(path,'wt') as f:json.dump(sample,f,separators=(',',':'))
            else:
                with gzip.open(path,'rt') as f:sample=json.load(f)
            summary.append(dict(scale=scale,alpha=alpha,max_Rhat=max(sample['Rhat']),min_ESS=min(sample['ESS']),acceptance=sample['acceptance'],converged=sample['converged']))
            if alpha==.01:csv_write(out/(scale+'_profiles.csv'),conditional_profiles(fit,rows,d['targets'][scale]))
            print(json.dumps(dict(event='posterior_complete',scale=scale,alpha=alpha,converged=sample['converged'])),flush=True)
    freeze(out/'DIAGNOSTICS.json',summary)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
