"""Propagate independent decline/link uncertainty, using only existing calibration responses."""
from pathlib import Path
import gzip,json,copy,itertools
import numpy as np
from scipy.special import softmax
from ..common import read,freeze,sha,csv_write
from ..calibration_results import receipts,link_rows,link_probabilities
from ..calibration import fit_link
from ..sources import inventory
from ..utility import probabilities
from .bracketing import FIRST
from .anchors import ARCHIVE,ModularInputs
from .predictions import Inputs,MODELS,exact_batch,optimal_probabilities

def run(root):
    root=Path(root);out=root/'link_uncertainty';out.mkdir(exist_ok=False);rows=link_rows(receipts(FIRST),'train');graph=read(ARCHIVE/'results/JOINT_GRAPH_BOOTSTRAP.json');samples={};summary=[]
    for name in ['common','separate']:
        fit=read(FIRST/'fits'/('LINK_'+name.upper()+'.json'));rng=np.random.default_rng(20261203+(name=='common'));samples[name]={mode:[] for mode in ['fixed_anchors','modular_anchors']}
        for k in range(100):
            simulated=[]
            for row in rows:
                r=copy.deepcopy(row);r['counts']=rng.multinomial(sum(r['counts']),link_probabilities(row,fit)).tolist();simulated.append(r)
            conditional=fit_link(simulated,common_sensitivity=name=='common');varied=copy.deepcopy(simulated)
            for row in varied:
                tasks=sorted(n for n in row['choices'] if n!='DECLINE');row['utilities']=[graph['draws'][k]['D']['utilities'][tasks[0]],graph['draws'][k]['D']['utilities'][tasks[1]] if len(tasks)>1 else 0.]
            modular=fit_link(varied,common_sensitivity=name=='common');samples[name]['fixed_anchors'].append(conditional);samples[name]['modular_anchors'].append(modular)
        for mode in samples[name]:
            summary.append(dict(link=name,scope=mode,repetitions=100,intervals={param:np.quantile([r[param] for r in samples[name][mode]],[.025,.975]).tolist() for param in ['decline','lambda_forced','lambda_optional','position_forced','position_optional']}))
    freeze(out/'BOOTSTRAP_LINK_PARAMETERS.json',samples);freeze(out/'PARAMETER_INTERVALS.json',summary)
    conditional=Inputs(root,posterior=True);refits=[]
    for k in range(100):
        with gzip.open(root/'anchor_sensitivity'/('refit_'+str(k)+'.json.gz'),'rt') as f:refits.append(json.load(f))
    modular=ModularInputs(root,refits);menus,_,_=inventory();policies=[]
    # Same100 source-anchor indices as modular utilities; four posterior draws per source refit.
    with gzip.open(out/'final_choice_uncertainty.jsonl.gz','wt') as stream:
        for scope,u in [('fixed_anchors',conditional),('modular_anchors',modular)]:
            for menu in menus:
                for model,neutral in itertools.product(MODELS,['measured','zero']):
                    ex=exact_batch(u.tensor(menu,model,neutral),probabilities(menu));means=ex['conditional']
                    for name in ['common','separate']:
                        boot=samples[name][scope]*4;D=np.array([r['decline'] for r in boot]);optional=exact_batch(u.tensor(menu,model,neutral),probabilities(menu),D);best=optimal_probabilities(optional['voi']).mean(axis=0)
                        policies.append(dict(scope=scope,menu_id=menu['menu_id'],model=model,neutral=neutral,link=name,draws=400,probability_each_category_best=best.tolist(),voi_interval=np.quantile(optional['voi'],[.025,.975],axis=0).tolist()))
                        for regime in ['forced','optional']:
                            lam=np.array([r['lambda_'+regime] for r in boot]);position=np.array([r['position_'+regime] for r in boot]);cases=[]
                            for j in range(3):
                                for a,b in itertools.product(range(3),repeat=2):
                                    if regime=='forced':
                                        score=lam*(means[:,j,a]-means[:,j,b])+position;q=1/(1+np.exp(-score));q=np.stack([q,1-q],axis=1)
                                    else:q=softmax(lam[:,None]*np.stack([means[:,j,a],means[:,j,b],D],axis=1)+position[:,None]*np.array([1,0,-1]),axis=1)
                                    cases.append(dict(category_index=j,A_state=a,B_state=b,probability_mean=q.mean(axis=0).tolist(),interval=np.quantile(q,[.025,.975],axis=0).tolist()))
                            stream.write(json.dumps(dict(scope=scope,menu_id=menu['menu_id'],model=model,neutral=neutral,link=name,regime=regime,cases=cases),separators=(',',':'))+'\n')
            print(json.dumps(dict(event='link_uncertainty_predictions',scope=scope,menus=640)),flush=True)
    csv_write(out/'optional_policy_uncertainty.csv',policies)
    freeze(out/'METHOD.json',dict(bootstrap_repetitions=100,utility_draws=400,main_calls=0,scope='Parametric response-count bootstrap of independent original training-only choice/decline calibration; both common and separate links. Additional modular source-anchor variation uses matching archived B→D draw indices. Utility draws translated by source-refit MAP changes. Approximate modular uncertainty, not a fully joint Bayesian posterior. Original fitted links remain unchanged.',heldout_used=False,prior_utility_observations_replaced=False,limitations=['Original source graph bootstrap and fixed affine map remain conditional assumptions','Independent model calls assumed by count bootstrap; not population uncertainty','Uniform bootstrap repetition weights; limited Monte Carlo resolution'],source_training_ledger_sha256=sha(FIRST/'FINAL_LEDGER.sqlite')))
    stats={scope:{name:sum(max(r['probability_each_category_best'])<.8 for r in policies if (r['scope'],r['link'],r['model'],r['neutral'])==(scope,name,'transfer','measured')) for name in ['common','separate']} for scope in ['fixed_anchors','modular_anchors']};freeze(out/'SUMMARY.json',dict(optional_transfer_menus_without_80percent_category_certainty=stats,scope='Additional uncertainty in independently estimated decline and choice sensitivities; primary point predictions not changed.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
