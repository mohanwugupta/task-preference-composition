"""Known-policy simulations on supplied menus; synthetic high values are never empirical calibration."""
from collections import Counter
from pathlib import Path
import itertools,json,time
import numpy as np
from scipy.special import softmax
from .common import csv_write,freeze,digest
from .sources import inventory
from .utility import Utility,probabilities
from .voi import exact_voi
from .models import fit_conditional,predict_conditional,final_probabilities

CANDIDATES=['uniform','position','category','range','entropy','difference_probability','variance','harm','voi','category_voi','category_uncertainty_harm','combined']
GENERATORS=['uniform','position','category','range','entropy','harm','voi','category_voi']
FEATURES={'range':[8],'entropy':[9],'difference_probability':[10],'variance':[11],'harm':[12],'voi':[13], 'category_voi':list(range(1,6))+[13], 'category_uncertainty_harm':list(range(1,6))+[9,12], 'combined':list(range(1,6))+[9,12,13]}

def model_columns(name):
    if name=='uniform':return []
    if name=='position':return [6,7]
    if name=='category':return list(range(1,8))
    return FEATURES[name]+[6,7]

def synthetic_calibration(multiplier=1.5):
    """Hypothetical signal scenario, explicitly segregated from calibration and predictions."""
    u=Utility();A={};B={}
    for c,b,d in itertools.product(['U','P','H','T','R'],[1,2],['decrease','increase']):
        low=f'{c}{b}_low_{d}';high=f'{c}{b}_high_{d}'
        A[high]=multiplier*float(u.atoms[low]['A_utility'])
        for activity in u.base:B[activity+'_'+high]=multiplier*u.increment(activity,low,'singleton')
    return dict(A=A,B_increments=B,provenance='SYNTHETIC RECOVERY ONLY: scaled archived endpoint utility; no claim of measured high stakes')

def features(menus,decline,synthetic_multiplier=1.5):
    u=Utility(synthetic_calibration(synthetic_multiplier));ids=['activity','U','P','H','T','R'];allrows=[];families=[];menu_ids=[]
    for menu in menus:
        ps=probabilities(menu);exact=exact_voi(u.tensor(menu),ps,decline);basis=[]
        for j,c in enumerate(menu['categories']):
            v=np.array(exact['conditional'][j]);p=np.array(ps[j]);mean=p@v
            harm=0. if j==0 else float(p@np.maximum(v[1]-v,0))
            category=np.eye(6)[ids.index(c['category'])]
            basis.append(np.r_[category,[0,0],np.ptp(v),-sum(q*np.log(q) for q in p if q),1-p@p,p@((v-mean)**2),harm,exact['voi'][j]])
        for order in itertools.permutations(range(3)):
            rows=np.array([basis[j] for j in order]);rows[:,6:8]=np.array([[1,0],[0,1],[0,0]])
            allrows.append(rows);families.append(''.join(menu['category_pair'])+'_c'+str(menu['consequence_bundle']));menu_ids.append(menu['menu_id'])
    return np.array(allrows),families,menu_ids

def standardized(x):
    scale=x.std(axis=(0,1));scale[scale<1e-9]=1
    return (x-x.mean(axis=(0,1)))/scale,scale

def generator_probabilities(name,x,signal):
    z,scale=standardized(x);beta=np.zeros(x.shape[-1])
    if name=='position':beta[6]=signal
    elif name=='category':beta[:6]=signal*np.array([.2,-.4,1.5,.8,.4,-.8])
    elif name=='category_voi':beta[:6]=.4*signal*np.array([.2,-.4,1.5,.8,.4,-.8]);beta[13]=signal
    elif name!='uniform':beta[FEATURES[name][0]]=signal
    raw=beta/scale;raw[:6]-=raw[0] # Activity is the zero-reference category, not an unidentifiable intercept.
    return softmax(z@beta,axis=1),raw

def counts_sample(p,rng,repetitions=6):
    uniform=rng.random((len(p),repetitions))
    samples=(uniform[:,:,None]>p.cumsum(axis=1)[:,None,:]).sum(axis=2)
    return np.stack([(samples==j).sum(axis=1) for j in range(3)],axis=1)

def clustered_covariance(x,counts,fit,groups):
    z=(x-np.array(fit['mean']))/np.array(fit['scale']);p=predict_conditional(fit,x);n=counts.sum(axis=1)
    h=np.eye(x.shape[-1])*fit['alpha']
    for k in range(3):
        for j in range(3):h+=np.einsum('n,ni,nj->ij',n*p[:,k]*((k==j)-p[:,j]),z[:,k,:],z[:,j,:])
    score=np.einsum('nkd,nk->nd',z,counts-n[:,None]*p);group=np.asarray(groups)
    summed=np.array([score[group==g].sum(axis=0) for g in np.unique(group)])
    inverse=np.linalg.pinv(h);return inverse@(summed.T@summed)@inverse

def run(out,seeds=50,signals=(.5,1.5,3.),decline_grid=(None,-8.,0.,8.)):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);menus,_,_=inventory();records=[];start=time.monotonic()
    pairs=sorted({''.join(m['category_pair']) for m in menus})
    freeze(out/'PROTOCOL.json',dict(seeds=seeds,signals=list(signals),decline_grid=list(decline_grid),synthetic_high_multiplier=1.5,generators=GENERATORS,candidates=CANDIDATES,alpha=1.,replications_per_cell=6,outer='Five rotating blocks of two held-out category pairs; all arms/regimes/orders/reps remain grouped',primary_grid='All640 supplied menus; synthetic new values are model-recovery scenarios, NOT measured endpoints or readiness evidence',uncertainty='Menu-family clustered sandwich for coefficients; finite inventory. Final-choice sensitivities use actual pre-generated matched six-state draws.'))
    for D in decline_grid:
        X,families,menuids=features(menus,D);groups=np.array(families);pair_ids=np.array([x.split('_')[0] for x in families])
        for signal,generator in itertools.product(signals,GENERATORS):
            p,true_beta=generator_probabilities(generator,X,signal)
            for seed in range(seeds):
                rng=np.random.default_rng(20261202+seed);counts=counts_sample(p,rng)
                held={pairs[i] for i in range(len(pairs)) if i%5==seed%5};test=np.array([x in held for x in pair_ids]);train=~test
                fits={};scores={}
                for candidate in CANDIDATES:
                    cols=model_columns(candidate)
                    if not cols:pred=np.full((test.sum(),3),1/3)
                    else:
                        fit=fit_conditional(X[train][:,:,cols],counts[train],alpha=1.)
                        fits[candidate]=fit;pred=predict_conditional(fit,X[test][:,:,cols])
                    scores[candidate]=float(-(counts[test]*np.log(np.clip(pred,1e-12,1))).sum()/counts[test].sum())
                best=min(CANDIDATES,key=lambda c:(scores[c],len(model_columns(c))))
                near=[c for c in CANDIDATES if scores[c]<=scores[best]+.005]
                rec=dict(decline=D,signal=signal,generator=generator,seed=seed,selected=best,correct_family=best==generator,within_005_of_best=generator in near,scores=scores)
                if generator!='uniform':
                    fit=fits[generator];cols=model_columns(generator);cov=clustered_covariance(X[train][:,:,cols],counts[train],fit,groups[train]);std=np.sqrt(np.maximum(np.diag(cov),0))/np.array(fit['scale']);coefficient=np.array(fit['beta'])/np.array(fit['scale']);truth=true_beta[cols];active=np.abs(truth)>1e-8
                    rec.update(parameter_MAE=float(np.mean(abs(coefficient[active]-truth[active]))),parameter_coverage=float(np.mean(abs(coefficient[active]-truth[active])<=1.96*std[active])),parameters=coefficient.tolist(),true_parameters=truth.tolist())
                records.append(rec)
                with (out/'cases_progress.jsonl').open('a') as stream:stream.write(json.dumps(rec,separators=(',',':'))+'\n')
            print(json.dumps(dict(event='recovery_generator_complete',decline=D,signal=signal,generator=generator,cases=len(records),seconds=round(time.monotonic()-start,1))),flush=True)
    with (out/'cases.jsonl').open('x') as f:
        for r in records:f.write(json.dumps(r,separators=(',',':'))+'\n')
    summary=[];confusion=[]
    for D,signal,generator in itertools.product(decline_grid,signals,GENERATORS):
        selected=[r for r in records if (r['decline'],r['signal'],r['generator'])==(D,signal,generator)]
        summary.append(dict(decline=D,signal=signal,generator=generator,seeds=len(selected),correct_family=float(np.mean([r['correct_family'] for r in selected])),within_005_of_best=float(np.mean([r['within_005_of_best'] for r in selected])),coefficient_MAE=None if generator=='uniform' else float(np.mean([r['parameter_MAE'] for r in selected])),clustered_interval_coverage=None if generator=='uniform' else float(np.mean([r['parameter_coverage'] for r in selected]))))
        for winner,n in Counter(r['selected'] for r in selected).items():confusion.append(dict(decline=D,signal=signal,generator=generator,selected=winner,count=n,proportion=n/len(selected)))
    csv_write(out/'summary.csv',summary);csv_write(out/'confusion.csv',confusion)
    freeze(out/'SUMMARY.json',dict(simulation_cases=len(records),summaries=summary,all_moderate_generators_above_80=all(s['correct_family']>=.8 for s in summary if s['signal']==1.5),scope='Conditional synthetic scenario, not empirical stakes validation or proof of mechanism',seconds=time.monotonic()-start))
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--seeds',type=int,default=50);a=p.parse_args();run(a.output,seeds=a.seeds)
