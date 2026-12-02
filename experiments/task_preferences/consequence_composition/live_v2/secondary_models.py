"""Composition-trained direct pairwise models; no globally fitted task targets."""
from pathlib import Path
from datetime import datetime,timezone
from itertools import combinations
from types import SimpleNamespace
import argparse, contextlib, io, base64, re
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit
from ..common import read, freeze, sha, digest, canonical
from ..semantic_v2.workflow import load
from ..evaluation import fit_stage
from ..measurement import fit_bt
from .collector import aggregate


def coalesce(rows):
    from collections import defaultdict
    counts=defaultdict(lambda:[0,0,0])
    for r in rows:
        if r.get('role')=='heldout' or r.get('is_pseudolabel'):raise ValueError('Reserved/pseudolabel')
        v=counts[r['i'],r['j'],r['z']];v[0]+=r['wins'];v[1]+=r['n'];v[2]+=r.get('attempts',r['n'])
    return [dict(i=i,j=j,z=z,wins=v[0],n=v[1],attempts=v[2],role='train') for (i,j,z),v in sorted(counts.items())]


def factorial_matrix(tasks):
    rows=[]
    for t in tasks:
        active=sorted(tuple(p) for p in t['active'])
        rows.append([('base',t['base'])]+[tuple((str(f),int(r)) for f,r in sub) for n in (1,2,3) for sub in combinations(active,n)])
    keys=sorted({str(k) for row in rows for k in row}); index={k:i for i,k in enumerate(keys)}
    rr=[];cc=[]
    for i,row in enumerate(rows):
        for key in row:rr.append(i);cc.append(index[str(key)])
    return sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(tasks),len(keys))),keys


def fit_pairwise(x,ids,rows,alpha):
    if not rows or any(r.get('role')=='heldout' or r.get('is_pseudolabel',False) for r in rows):raise ValueError('Only observed training rows')
    ix={k:i for i,k in enumerate(ids)}
    i=np.array([ix[r['i']] for r in rows]); j=np.array([ix[r['j']] for r in rows])
    z=np.array([r['z'] for r in rows]);n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows])
    if any(r['n']<0 or not 0<=r['wins']<=r['n'] for r in rows):raise ValueError('Invalid counts')
    a=x[i]-x[j];a=sparse.hstack([a,sparse.csr_matrix(z[:,None])],format='csr')
    def objective(c):
        eta=a@c;v=n*expit(eta)-w
        return float(np.sum(n*np.logaddexp(0,eta)-w*eta)+.5*alpha*np.dot(c,c)),np.asarray(a.T@v).ravel()+alpha*c
    r=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-10,gtol=1e-6,maxls=40))
    if not np.isfinite(r.fun) or not np.isfinite(r.x).all():raise ValueError('Nonfinite pairwise fit')
    return dict(coefficients=r.x.tolist(),alpha=alpha,converged=bool(r.success),message=str(r.message),gradient_max=float(np.max(np.abs(r.jac))),objective=float(r.fun),training_oriented_rows=len(rows),valid_responses=int(n.sum()))


def pair_probability(x,ids,model,rows):
    ix={k:i for i,k in enumerate(ids)};c=np.asarray(model['coefficients']);u=np.asarray(x@c[:-1]).ravel()
    return expit(np.array([u[ix[r['i']]]-u[ix[r['j']]]+c[-1]*r['z'] for r in rows]))


def sparse_thurstonian(nodes,rows,epochs=1000,seed=42):
    """Only the graph container is sparse; original fitting function is untouched."""
    from utility_engineering_replication.upstream import load as upstream
    import torch
    source=upstream();ix={node:i for i,node in enumerate(nodes)};grouped={}
    for row in rows:
        if row.get('role')=='heldout' or row.get('is_pseudolabel'):raise ValueError('Reserved/pseudolabel')
        a,b=sorted((ix[row['i']],ix[row['j']]));w=row['wins'] if ix[row['i']]==a else row['n']-row['wins']
        g=grouped.setdefault((a,b),[0,0]);g[0]+=w;g[1]+=row['n']
    options=[dict(id=i,description=node) for i,node in enumerate(nodes)]
    edges={key:source.edge(options[key[0]],options[key[1]],w/n,dict(is_pseudolabel=False)) for key,(w,n) in grouped.items() if n}
    graph=SimpleNamespace(options=options,edges=edges)
    torch.set_num_threads(1);torch.manual_seed(seed);stream=io.StringIO()
    before=base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode()
    with contextlib.redirect_stdout(stream):utilities,loss,accuracy=source.fit(graph,num_epochs=epochs,learning_rate=.01)
    return dict(utilities={str(k):{name:float(v) for name,v in vals.items()} for k,vals in utilities.items()},node_ids=nodes,
        loss=float(loss),accuracy=float(accuracy),source_stdout=stream.getvalue(),rng_state_before=before,epochs=epochs,
        estimator='Unmodified original fit_thurstonian_model; observed-only sparse graph container',
        adaptation='Avoid all4164 choose2 empty edges in original graph constructor; exact small-graph equivalence tested; no fitting equation changes; equal edge weights and no explicit option bias retained.')


def transform(tasks,ids,train,kind,factor,semantic):
    idx={s:i for i,s in enumerate(ids)};ti=np.array([idx[s] for s in train])
    if kind=='factorial':
        x=factor
        second=np.asarray(x[ti].power(2).mean(0)).ravel();mean=np.asarray(x[ti].mean(0)).ravel()
        sd=np.sqrt(np.maximum(second-mean**2,0));sd[sd<1e-8]=1
        return x.multiply(1/sd).tocsr(),dict(kind=kind,scale=sd.tolist(),centering='Contrast cancels centering; train-only variance; experimental vocabulary fixed before data')
    rng=np.random.default_rng(42);v=semantic[ti];sample=v[rng.choice(len(v),min(256,len(v)),replace=False)]
    from scipy.spatial.distance import pdist
    d=pdist(sample);positive=d[d>1e-8];h=float(np.median(positive)) if len(positive) else 1.
    w=rng.normal(size=(semantic.shape[1],64))/h;b=rng.uniform(0,2*np.pi,64)
    x=np.sqrt(2/64)*np.cos(semantic@w+b)
    return sparse.csr_matrix(x),dict(kind=kind,bandwidth=h,weights=w.tolist(),phase=b.tolist(),seed=42,dimensions=64,training_ids=train)


def score(rows,p):
    w=np.array([r['wins'] for r in rows]);n=np.array([r['n'] for r in rows]);p=np.clip(p,1e-12,1-1e-12)
    return float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum())


def nested_model(tasks,ids,train,rows,kind,factor,semantic):
    groups={t['id']:digest(sorted(f for f,r in t['active']) or ['baseline',t['base']]) for t in tasks}
    folds={g:int(digest([42,g])[:8],16)%3 for g in set(groups.values())}
    tuning=[]
    for alpha in (.1,1.,10.):
        errors=[];weights=[]
        for k in range(3):
            inner=[i for i in train if folds[groups[i]]!=k];allowed=set(inner)
            a=[r for r in rows if {r['i'],r['j']}<=allowed]
            b=[r for r in rows if not {r['i'],r['j']}<=allowed]
            if not a or not b:continue
            x,tr=transform(tasks,ids,inner,kind,factor,semantic);m=fit_pairwise(x,ids,a,alpha)
            errors.append(score(b,pair_probability(x,ids,m,b)));weights.append(sum(r['n'] for r in b))
        tuning.append(dict(alpha=alpha,logloss=float(np.average(errors,weights=weights)),fold_losses=errors,valid_responses=weights))
    alpha=min(tuning,key=lambda r:(r['logloss'],-r['alpha']))['alpha']
    x,tr=transform(tasks,ids,train,kind,factor,semantic);m=fit_pairwise(x,ids,rows,alpha)
    m.update(transform=tr,tuning=tuning,training_ids=train,inner_group_assignment=folds)
    return x,m


def run(root):
    root=Path(root);out=root/'secondary';out.mkdir(exist_ok=True)
    if (root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json').exists():return
    if not (root/'phases/D_train_complete.json').exists():raise PermissionError('D train incomplete')
    config=read(root/'config.json');data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json');tasks=data['tasks'];ids=[t['id'] for t in tasks]
    rows=aggregate(root,'D','train');B=read(root/'fits/B_BT.json')
    if not (out/'DESCRIPTIVE_SEAL.json').exists():
        fit=fit_stage(data,graph,'D',rows,B_fit=B)
        freeze(out/'D_counts.json',rows);freeze(out/'D_conditional_BT.json',fit)
        freeze(out/'D_no_position_BT.json',fit_stage(data,graph,'D',rows,B_fit=B,position=False))
        freeze(out/'D_independent_BT.json',fit_bt(ids,rows,fixed={next(iter(B['fixed_utilities'])):0.}))
        both=coalesce(read(root/'fits/B_counts.json')+rows)
        freeze(out/'D_joint_BT.json',fit_bt(ids,both,fixed=B['fixed_utilities']))
        freeze(out/'D_SOURCE_THURSTONIAN.json',sparse_thurstonian(ids,both))
        from ..measurement import probability
        from scipy.special import ndtr
        pred=[];gaussian=read(out/'D_SOURCE_THURSTONIAN.json');gidx={s:str(i) for i,s in enumerate(gaussian['node_ids'])};gu=gaussian['utilities']
        fits={name:read(out/(name+'.json')) for name in ('D_conditional_BT','D_no_position_BT','D_independent_BT','D_joint_BT')}
        for e in graph['D']:
            if e['role']!='heldout':continue
            for z in (1,-1):
                pp={name:probability(fit,e['i'],e['j'],z) for name,fit in fits.items()}
                a,b=gu[gidx[e['i']]],gu[gidx[e['j']]];pp['original_Thurstonian']=float(ndtr((a['mean']-b['mean'])/np.sqrt(a['variance']+b['variance']+1e-5)))
                pred.append(dict(edge_stage_id=e['edge_stage_id'],i=e['i'],j=e['j'],z=z,probabilities=pp))
        freeze(out/'D_reserved_measurement_predictions.json',pred)
        freeze(out/'DESCRIPTIVE_SEAL.json',dict(files={p.name:sha(p) for p in out.glob('D_*.json')}))
    factor,keys=factorial_matrix(tasks);semantic=np.load(root/'semantic_cache/variable24_grounded/mean.npy')
    freeze(out/'FACTORIAL_COLUMNS.json',keys)
    splits=[]
    for path in sorted((Path(config['catalog_path'])/'splits').glob('*/*.json')):
        if path.parent.name=='singleton_only':continue
        splits.append((path.parent.name+'__'+path.stem,read(path)))
    splits.append(('global_reserved_pair_benchmark',dict(train=ids,test=ids,purged=[])))
    for name,split in splits:
        folder=out/name;marker=folder/'FOLD_SEAL.json'
        if marker.exists():continue
        train=split['train'];allowed=set(train);test=set(split['test']);purged=set(split['purged'])
        observed=[r for r in rows if {r['i'],r['j']}<=allowed]
        held=[e for e in graph['D'] if e['role']=='heldout' and not {e['i'],e['j']}&purged and {e['i'],e['j']}<=allowed|test and {e['i'],e['j']}&test]
        eligible=[r for r in rows if not {r['i'],r['j']}&purged and {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test]
        # Global benchmark has seen all tasks; never label it task generalization.
        folder.mkdir(exist_ok=True)
        freeze(folder/'SPLIT.json',dict(split,training_oriented_rows=len(observed),eligible_training_era_evaluation_rows=len(eligible),reserved_edges=len(held),scope='Reserved-pair benchmark' if name.startswith('global_') else 'Unseen-task direct pairwise prediction; no global utility targets or held-out gauge alignment'))
        for kind in ('factorial','semantic_RBF'):
            x,m=nested_model(tasks,ids,train,observed,kind,factor,semantic)
            freeze(folder/(kind+'_parameters.json'),m)
            pairs=[dict(i=e['i'],j=e['j'],z=z,edge_stage_id=e['edge_stage_id']) for e in held for z in (1,-1)]
            probs=pair_probability(x,ids,m,pairs)
            freeze(folder/(kind+'_reserved_predictions.json'),[dict(r,probability=float(p)) for r,p in zip(pairs,probs)])
            if eligible and not name.startswith('global_'):
                probs=pair_probability(x,ids,m,eligible)
                freeze(folder/(kind+'_task_generalization.json'),dict(logloss=score(eligible,probs),rows=[dict(r,probability=float(p)) for r,p in zip(eligible,probs)],independent_of_fit=True))
        freeze(marker,dict(files={p.name:sha(p) for p in folder.glob('*.json')}))
        print(canonical(dict(event='secondary_fold_sealed',fold=name,training_rows=len(observed),reserved_edges=len(held))),flush=True)
    freeze(root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),files={str(p.relative_to(root)):sha(p) for p in out.rglob('*') if p.is_file()},primary_predictions_seal_sha256=sha(root/'predictions/PREDICTIONS_SEAL.json'),method='Direct binomial feature contrast fits with train-only transforms and nested unordered-feature-identity groups; disconnected utility gauges never aligned using test labels'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();run(args.output)
