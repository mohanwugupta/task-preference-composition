"""Focused recovery on the independently measured inventory, with predictive equivalence sets."""
from pathlib import Path
import itertools,json,time
import numpy as np
from scipy.special import softmax
from ..common import csv_write,freeze,read
from ..sources import inventory
from ..utility import probabilities
from ..models import fit_conditional,predict_conditional
from ..recovery import counts_sample,generator_probabilities,model_columns
from .predictions import Inputs,exact_batch
from .bracketing import FIRST

CANDIDATES=['category','entropy','difference_probability','range','variance','harm','voi','category_voi']
GENERATORS=['category','entropy','harm','voi','category_voi']

def compare_policies(p,q):
    p=np.asarray(p);q=np.asarray(q)
    gap=float(np.mean(np.sum(p*np.log(np.maximum(p,1e-15)/np.maximum(q,1e-15)),axis=1)))
    return dict(mathematically_equal=bool(np.max(abs(p-q))<=1e-10),empirically_indistinguishable=gap<=.005,expected_log_loss_gap=gap)

def features(menus,u,decline,neutral):
    categories=['activity','U','P','H','T','R'];output=[];pairs=[]
    for menu in menus:
        ps=probabilities(menu);ex=exact_batch(u.tensor(menu,'transfer',neutral),ps,decline);basis=[]
        for j,c in enumerate(menu['categories']):
            v=ex['conditional'][0,j];p=np.array(ps[j]);mean=p@v
            harm=0. if j==0 else float(p@np.maximum(v[1]-v,0))
            basis.append(np.r_[np.eye(6)[categories.index(c['category'])],[0,0],np.ptp(v),-sum(p*np.log(p)),1-p@p,p@((v-mean)**2),harm,ex['voi'][0,j]])
        for order in itertools.permutations(range(3)):
            rows=np.array([basis[j] for j in order]);rows[:,6:8]=[[1,0],[0,1],[0,0]];output.append(rows);pairs.append(''.join(menu['category_pair']))
    return np.array(output),np.array(pairs)

def fit_predict(name,X,counts,train,test):
    cols=model_columns(name);fit=fit_conditional(X[train][:,:,cols],counts[train],alpha=1.)
    return predict_conditional(fit,X[test][:,:,cols]),fit

def run(root,seeds=50):
    if (Path(root)/'recovery/cases.jsonl').exists():
        raise FileExistsError('Recovery outputs already exist; use a fresh versioned analysis root, not append duplicate cases')
    root=Path(root);out=root/'recovery';out.mkdir(exist_ok=True);menus,_,_=inventory();u=Inputs(root);links={x:read(FIRST/'fits'/('LINK_'+x.upper()+'.json')) for x in ['common','separate']};start=time.monotonic();records=[];oracle=[]
    scenarios=[('measured_forced',None,'measured'),('measured_optional_separate',links['separate']['decline'],'measured'),('measured_optional_common',links['common']['decline'],'measured'),('zero_optional_separate',links['separate']['decline'],'zero')]
    freeze(out/'PROTOCOL.json',dict(seeds=seeds,signals=[.5,1.5,3.],scenarios=scenarios,candidates=CANDIDATES,generators=GENERATORS,menus=640,synthetic_utilities=False,scope='Synthetic information choices using measured independent utilities; not collected information seeking',outer_split='Five rotating held-out blocks of two entire category pairs; all menu variants and six orders stay together',repetitions_per_menu_order=6,equivalence_tolerance=1e-10,indistinguishability_log_loss=.005,moderate_separable_recovery_target=.8,coefficients='Unconstrained conditional logit with train-only standardization, alpha1; this assesses predictive family identifiability, not uniquely positive mechanistic parameters',nested_models='Report all families within0.005 of minimum; category+VOI contains category as zero VOI limit',uncertainty='Primary posterior-mean utility scenario; utility uncertainty and regularizer effects separately reported for every menu, not a universal worst-case recovery guarantee'))
    for scenario,D,neutral in scenarios:
        X,groups=features(menus,u,D,neutral);pairs=sorted(set(groups))
        for signal,generator in itertools.product([.5,1.5,3.],GENERATORS):
            p,truth=generator_probabilities(generator,X,signal)
            cached={}
            for block in range(5):
                test=np.isin(groups,[pair for i,pair in enumerate(pairs) if i%5==block]);train=~test;population={}
                for candidate in CANDIDATES:
                    q,fit=fit_predict(candidate,X,p*6,train,test);population[candidate]=compare_policies(p[test],q)
                cached[block]=(train,test,population)
                oracle.append(dict(scenario=scenario,signal=signal,generator=generator,fold=block,rivals=population))
            for seed in range(seeds):
                train,test,population=cached[seed%5];counts=counts_sample(p,np.random.default_rng(20261202+seed));scores={};fits={}
                for candidate in CANDIDATES:
                    q,fit=fit_predict(candidate,X,counts,train,test);scores[candidate]=float(-(counts[test]*np.log(np.maximum(q,1e-15))).sum()/counts[test].sum());fits[candidate]=fit
                best=min(scores,key=scores.get);near=[name for name in CANDIDATES if scores[name]<=scores[best]+.005]
                comparisons={}
                for left,right in [('category','voi'),('entropy','voi'),('harm','voi'),('difference_probability','voi')]:
                    if generator not in [left,right]:continue
                    rival=right if generator==left else left;gap=population[rival]['expected_log_loss_gap']-population[generator]['expected_log_loss_gap']
                    comparisons[left+'_versus_'+right]=dict(true_family=generator,rival=rival,population_gap=gap,clearly_separable=gap>.005,recovered=scores[generator]<scores[rival],indistinguishable_in_sample=abs(scores[generator]-scores[rival])<=.005)
                rec=dict(scenario=scenario,signal=signal,generator=generator,seed=seed,scores=scores,near_best_families=near,true_family_near_best=generator in near,comparisons=comparisons,fit_parameters={k:dict(beta=f['beta'],mean=f['mean'],scale=f['scale']) for k,f in fits.items()})
                records.append(rec)
                with (out/'cases.jsonl').open('a') as f:f.write(json.dumps(rec,separators=(',',':'))+'\n')
            print(json.dumps(dict(event='focused_recovery',scenario=scenario,signal=signal,generator=generator,cases=len(records),seconds=round(time.monotonic()-start,1))),flush=True)
    summaries=[]
    for scenario,_,_ in scenarios:
        for signal in [.5,1.5,3.]:
            for target in ['category_versus_voi','entropy_versus_voi','harm_versus_voi','difference_probability_versus_voi']:
                cases=[r['comparisons'][target] for r in records if r['scenario']==scenario and r['signal']==signal and target in r['comparisons']];clear=[r for r in cases if r['clearly_separable']]
                summaries.append(dict(scenario=scenario,signal=signal,comparison=target,cases=len(cases),clearly_separable_cases=len(clear),recovery_if_separable=float(np.mean([r['recovered'] for r in clear])) if clear else None,indistinguishable_in_sample=float(np.mean([r['indistinguishable_in_sample'] for r in cases])),acceptance_met=bool(clear and np.mean([r['recovered'] for r in clear])>=.8)))
    csv_write(out/'focused_summary.csv',summaries);freeze(out/'POPULATION_EQUIVALENCE.json',oracle);freeze(out/'SUMMARY.json',dict(cases=len(records),summary=summaries,all_moderate_primary_separable_pass=all(r['acceptance_met'] for r in summaries if r['signal']==1.5 and r['scenario'] in ['measured_forced','measured_optional_separate'] and r['clearly_separable_cases']),equivalences=['For forced equal-probability additive three-state categories, VOI equals2/9 range; those policy families are equivalent after scaling.','Entropy is constant across three uniform distributions; fixed-category and entropy+category policies cannot separate entropy effects in the equal-probability subset.','A category+VOI family nests category and VOI. Near-best sets are retained; a unique mechanistic winner is not forced.'],seconds=time.monotonic()-start))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
