"""Independent scalar replay of all point VOIs; complete saved-draw propagation checks."""
from pathlib import Path
import gzip,json,itertools
import numpy as np
from ..common import read,freeze
from ..sources import inventory
from ..utility import probabilities
from ..voi import exact_voi
from .predictions import Inputs,MODELS,exact_batch,optimal_probabilities
from .bracketing import FIRST

def run(root):
    root=Path(root);menus,_,_=inventory();point=Inputs(root);post=Inputs(root,posterior=True)
    with gzip.open(root/'predictions/menu_predictions.json.gz','rt') as f:saved=json.load(f)
    links={x:read(FIRST/'fits'/('LINK_'+x.upper()+'.json')) for x in ['common','separate']};maximum=0;maximum_post=0;cases=0
    for menu in menus:
        ps=probabilities(menu)
        for neutral,model in itertools.product(['measured','zero'],MODELS):
            values=point.tensor(menu,model,neutral)[0];sample=post.tensor(menu,model,neutral)
            for regime,D in [('forced',None),('optional_common',links['common']['decline']),('optional_separate',links['separate']['decline'])]:
                exact=exact_voi(values,ps,D);record=saved[menu['menu_id']][neutral+'__'+model+'__'+regime];error=max(abs(exact['prior']-record['prior_expected_utility']),np.max(abs(np.array(exact['voi'])-record['voi'])),np.max(abs(np.array(exact['conditional'])-record['conditional_expected_utilities'])));maximum=max(maximum,float(error));assert error<1e-10
                draws=exact_batch(sample,ps,D);p=optimal_probabilities(draws['voi']).mean(axis=0);error=np.max(abs(p-record['posterior_optimal_category_probability']));maximum_post=max(maximum_post,float(error));assert error<1e-12;assert np.allclose(np.quantile(draws['voi'],[.025,.975],axis=0),record['voi_interval']);cases+=1
    freeze(root/'PREDICTION_REPLAY.json',dict(status='all_menu_point_and_posterior_predictions_replayed',menus=len(menus),prediction_cases=cases,posterior_draws_per_case=400,scalar_exact_max_difference=maximum,posterior_best_probability_max_difference=maximum_post,API_calls=0,source_anchor_uncertainty='Separate modular sensitivity is preserved and explicitly approximate.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
