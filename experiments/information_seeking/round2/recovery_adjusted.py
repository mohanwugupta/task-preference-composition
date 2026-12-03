"""Category-adjusted theoretical recovery, including exact uncertainty-family equivalence."""
from pathlib import Path
import itertools,json,time
import numpy as np
from scipy.special import softmax
from ..common import freeze,csv_write,read
from ..sources import inventory
from ..models import fit_conditional,predict_conditional
from ..recovery import counts_sample,standardized
from .bracketing import FIRST
from .predictions import Inputs
from .recovery import features,compare_policies

BASE=list(range(1,8))
COLS={'category':BASE,'category_entropy':BASE+[9],'category_difference':BASE+[10],'category_range':BASE+[8],'category_variance':BASE+[11],'category_harm':BASE+[12],'category_voi':BASE+[13],'combined':BASE+[9,12,13]}
GEN=['category','category_entropy','category_harm','category_voi']

def uncertainty_equivalence(categories,entropy,difference):
    x=np.column_stack([categories,np.asarray(difference)]);beta=np.linalg.lstsq(x,np.asarray(entropy),rcond=None)[0];error=float(np.max(abs(x@beta-entropy)))
    return dict(max_absolute_residual=error,equivalent_given_category_intercepts=error<1e-10,linear_coefficients=beta.tolist(),definition='Entropy is an affine function of difference probability on the two consequence likelihood levels. An activity-category intercept absorbs its one fixed uniform distribution. Therefore these conditional-logit families span identical logits after category adjustment.')

def run(root):
    root=Path(root);out=root/'recovery_category_adjusted';out.mkdir(exist_ok=False);menus,_,_=inventory();u=Inputs(root);link={x:read(FIRST/'fits'/('LINK_'+x.upper()+'.json')) for x in ['common','separate']};scenarios=[('measured_forced',None,'measured'),('measured_optional_separate',link['separate']['decline'],'measured'),('measured_optional_common',link['common']['decline'],'measured'),('zero_optional_separate',link['separate']['decline'],'zero')];records=[];population=[];start=time.monotonic()
    freeze(out/'PROTOCOL.json',dict(seeds=50,signals=[.5,1.5,3.],scenarios=scenarios,generators=GEN,candidates=COLS,utility_inputs='Independent measured primary utility point estimates; posterior utility-policy uncertainty reported separately',grouping='Five rotating two-category-pair holdouts; all variants/orders stay grouped',nested_comparison='Fixed category nested in category+VOI; assess incremental predictive signal, not artificial unique selection at zero VOI coefficient',correct_family='Near-best sets retained; recovery requirement applies only when population held-out log-loss gap exceeds0.005',acceptance_target=.8,alpha=1.,positivity='Feature coefficients unconstrained; predictive family recovery does not uniquely identify motivational sign',purpose='Supplement pure-policy recovery with category-adjusted rivals and analytical equivalences; no main observations, altered gates or stimulus downselection'))
    for scenario,D,neutral in scenarios:
        X,groups=features(menus,u,D,neutral);pairs=sorted(set(groups));z,_=standardized(X);equiv=uncertainty_equivalence(X[:,:,:6].reshape(-1,6),X[:,:,9].ravel(),X[:,:,10].ravel());assert equiv['equivalent_given_category_intercepts'];freeze(out/('EQUIVALENCE_'+scenario+'.json'),equiv)
        for signal,generator in itertools.product([.5,1.5,3.],GEN):
            beta=np.zeros(X.shape[-1]);beta[:6]=signal*(1 if generator=='category' else .4)*np.array([.2,-.4,1.5,.8,.4,-.8])
            if generator!='category':beta[COLS[generator][-1]]=signal
            p=softmax(z@beta,axis=1);cache={}
            for fold in range(5):
                test=np.isin(groups,[pair for i,pair in enumerate(pairs) if i%5==fold]);train=~test;loss={}
                for candidate,cols in COLS.items():
                    fitted=fit_conditional(X[train][:,:,cols],p[train]*6);q=predict_conditional(fitted,X[test][:,:,cols]);loss[candidate]=compare_policies(p[test],q)['expected_log_loss_gap']
                cache[fold]=(train,test,loss);population.append(dict(scenario=scenario,signal=signal,generator=generator,fold=fold,expected_excess_log_loss=loss))
            for seed in range(50):
                train,test,oracle=cache[seed%5];counts=counts_sample(p,np.random.default_rng(20261202+seed));scores={};parameters={}
                for candidate,cols in COLS.items():
                    fit=fit_conditional(X[train][:,:,cols],counts[train]);q=predict_conditional(fit,X[test][:,:,cols]);scores[candidate]=float(-(counts[test]*np.log(np.maximum(q,1e-15))).sum()/counts[test].sum());parameters[candidate]=dict(beta=fit['beta'],mean=fit['mean'],scale=fit['scale'])
                comparisons={}
                for rival in ['category','category_entropy','category_harm']:
                    target='category_voi'
                    if generator not in [rival,target]:continue
                    other=target if generator==rival else rival;gap=oracle[other]-oracle[generator];comparisons[rival+'_versus_voi']=dict(true_family=generator,rival=other,population_gap=gap,clearly_separable=gap>.005,recovered=scores[generator]<scores[other],near_equivalent=abs(scores[generator]-scores[other])<=.005)
                best=min(scores.values());rec=dict(scenario=scenario,signal=signal,generator=generator,seed=seed,scores=scores,near_best=[name for name,value in scores.items() if value<=best+.005],comparisons=comparisons,parameters=parameters);records.append(rec)
                with (out/'cases.jsonl').open('a') as stream:stream.write(json.dumps(rec,separators=(',',':'))+'\n')
            print(json.dumps(dict(event='category_adjusted_recovery',scenario=scenario,signal=signal,generator=generator,cases=len(records),seconds=round(time.monotonic()-start,1))),flush=True)
    summary=[]
    for scenario,_,_ in scenarios:
        for signal,target in itertools.product([.5,1.5,3.],['category_versus_voi','category_entropy_versus_voi','category_harm_versus_voi']):
            rows=[r['comparisons'][target] for r in records if r['scenario']==scenario and r['signal']==signal and target in r['comparisons']];clear=[r for r in rows if r['clearly_separable']];rate=float(np.mean([r['recovered'] for r in clear])) if clear else None;summary.append(dict(scenario=scenario,signal=signal,comparison=target,cases=len(rows),separable_cases=len(clear),recovery_if_separable=rate,acceptance_met=bool(clear and rate>=.8),indistinguishable_in_sample=float(np.mean([r['near_equivalent'] for r in rows]))))
    csv_write(out/'focused_summary.csv',summary);freeze(out/'POPULATION_GAPS.json',population);freeze(out/'SUMMARY.json',dict(cases=len(records),summary=summary,moderate_primary_separable_pass=all(r['acceptance_met'] for r in summary if r['signal']==1.5 and r['scenario'] in ['measured_forced','measured_optional_separate'] and r['separable_cases']),equivalences=['Category+entropy and category+difference-probability are exactly equivalent model families on this inventory after a linear parameter transformation. Equal numerical penalties on transformed coefficients need not yield identical regularized estimates.','Category+VOI nests fixed category at zero VOI effect; null case cannot be uniquely assigned by predictive log loss.','Forced uniform additive VOI equals2/9 range.'],scope='No requirement is relaxed; explicitly nonseparable cases reported, not forced correct labels. Point-input recovery is not uniform recovery over utility uncertainty.',seconds=time.monotonic()-start))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
