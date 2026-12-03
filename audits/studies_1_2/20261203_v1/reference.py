"""Independent float64 reference algebra. No production imports, fitting, or network."""
import itertools,math
import numpy as np

ATOL=1e-9
RTOL=1e-7

def compare(actual,expected,atol=ATOL,rtol=RTOL):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    error=float(np.max(abs(a-b))) if a.size else 0.
    assert np.allclose(a,b,atol=atol,rtol=rtol),dict(max_absolute_error=error,atol=atol,rtol=rtol)
    return error

def logistic(x):
    x=np.asarray(x,dtype=np.float64)
    return np.exp(-np.logaddexp(0,-x))

def bt_probability(ui,uj,position,z):
    if z not in [-1,1]:raise ValueError('Canonical endpoint orientation must be +/-1')
    return float(logistic(float(ui)-float(uj)+float(position)*z))

def softmax(x):
    x=np.asarray(x,dtype=np.float64);e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def binary_metrics(n,w,p):
    n=np.asarray(n,float);w=np.asarray(w,float);p=np.asarray(p,float)
    if n.shape!=w.shape or n.shape!=p.shape or (n<0).any() or (w<0).any() or (w>n).any() or n.sum()<=0 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Invalid binomial score inputs')
    p=np.clip(p,1e-12,1-1e-12)
    return dict(logloss=float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum()),brier=float((w*(1-p)**2+(n-w)*p*p).sum()/n.sum()),accuracy=float((w*(p>.5)+(n-w)*(p<.5)+.5*n*(p==.5)).sum()/n.sum()))

def check_acquisition_invariance(first,changed_hidden):
    assert first==changed_hidden,'Hidden draw leaked into acquisition text'

def check_probabilities(p):
    p=np.asarray(p,dtype=np.float64)
    if p.shape!=(3,3) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-12,rtol=0):raise ValueError('Three normalized independent three-state probabilities required')
    return p

def enumerate_voi(values,probabilities,decline=None):
    p=check_probabilities(probabilities);v=np.asarray(values,np.float64)
    if v.shape!=(3,3,3) or not np.isfinite(v).all():raise ValueError('Finite 27-state utility table required')
    states=list(itertools.product(range(3),repeat=3))
    prior=sum(math.prod(p[j,s[j]] for j in range(3))*float(v[s]) for s in states)
    cond=np.zeros((3,3))
    for j in range(3):
        for level in range(3):
            cond[j,level]=sum(math.prod(p[k,s[k]] for k in range(3) if k!=j)*float(v[s]) for s in states if s[j]==level)
    prior_best=max(prior,decline) if decline is not None else prior
    voi=[];pairs=[]
    for j in range(3):
        after=0.
        for a,b in itertools.product(range(3),repeat=2):
            choices=[cond[j,a],cond[j,b]]+([] if decline is None else [decline]);best=max(choices);weight=float(p[j,a]*p[j,b]);after+=weight*best
            pairs.append(dict(category_index=j,A_state=a,B_state=b,probability=weight,A_conditional=float(cond[j,a]),B_conditional=float(cond[j,b]),decline=decline,best_value=float(best),optimal_options=[['A','B','DECLINE'][k] for k,x in enumerate(choices) if abs(x-best)<1e-12]))
        voi.append(float(after-prior_best))
    return dict(prior=float(prior),prior_best=float(prior_best),conditional=cond.tolist(),voi=voi,reveal_pairs=pairs)

def components(v,p,neutral=None):
    v=np.asarray(v,np.float64);p=np.asarray(p,np.float64);mean=float(p@v)
    return dict(range=float(max(v)-min(v)),variance=float(sum(p*(v-mean)**2)),entropy=float(-sum(x*math.log(x) for x in p if x)),difference_probability=float(1-sum(p*p)),harm=0. if neutral is None else float(p@np.maximum(float(neutral)-v,0)))

def standardizer(x,train):
    x=np.asarray(x,np.float64)
    a=x[train] if x.ndim==3 else x[:,train]
    axes=(0,1) if a.ndim==3 else (0,1,2)
    mean=a.mean(axis=axes);scale=a.std(axis=axes);scale[scale<1e-10]=1
    return mean,scale

def verify_standardizer(x,train,mean,scale):
    a,b=standardizer(x,train);compare(mean,a);compare(scale,b)

def interactions(values,features):
    def u(fs):return float(values[tuple(sorted(fs))])
    pair=sum(u(p)-sum(u((f,)) for f in p)+u(()) for p in itertools.combinations(features,2))
    total=u(features)-sum(u((f,)) for f in features)+(len(features)-1)*u(())
    return dict(additive_residual=total,pair_sum=pair,pure_three_way=total-pair if len(features)==3 else None)

def ridge_predict(parameters,x):
    r=parameters['ridge'] if 'ridge' in parameters else parameters
    return float(r['intercept'])+((np.asarray(x,np.float64)-np.asarray(r['mean']))/np.asarray(r['scale']))@np.asarray(r['weights'])

def study2_tensor(menu,atoms,fitA,fitB,base_ids,targetB,affine,model='transfer',neutral_mode='measured'):
    levels=[c['realizations'] for c in menu['categories']];out=np.empty((3,3,3))
    def delta(base,oid):
        atom=atoms[oid]
        if atom['direction']=='no_change' and neutral_mode=='zero':return 0.
        if model=='transfer':return affine['intercept']+affine['slope']*fitA[atom['archived_outcome_id'] or oid]
        if (base,oid) in targetB:return fitB[targetB[base,oid]]-fitB[base_ids[base]]
        import json
        return float(json.loads(atom['B_increments'])[base])
    for ai,a in enumerate(levels[0]):
        for i,o in enumerate(levels[1]):
            for j,k in enumerate(levels[2]):
                active=[x for x in [o,k] if atoms[x]['direction']!='no_change'];neutral=[x for x in [o,k] if x not in active]
                contribution=sum(delta(a,x) for x in active)
                if model=='weakened' and active:contribution/=math.sqrt(len(active))
                if model=='mean' and active:contribution/=len(active)
                out[ai,i,j]=fitB[base_ids[a]]+contribution+sum(delta(a,x) for x in neutral)
    return out

def final_probabilities(a,b,regime,link,decline=None):
    if regime=='forced':
        p=float(logistic(link['lambda_forced']*(a-b)+link['position_forced']));return np.array([p,1-p])
    return softmax(link['lambda_optional']*np.array([a,b,decline])+np.array([1,0,-1])*link['position_optional'])

def verify_chronology(times,cutoff):
    from datetime import datetime
    limit=datetime.fromisoformat(cutoff)
    assert times and all(t is not None and datetime.fromisoformat(t)>=limit for t in times),'Missing or pre-freeze request timestamp'
