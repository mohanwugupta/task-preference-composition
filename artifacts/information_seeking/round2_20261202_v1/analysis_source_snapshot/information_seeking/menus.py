"""Diagnostics for the supplied inventory. No replacement or preference-based selection."""
import itertools,math,json
import numpy as np
from .common import SOURCE,csv_rows
from .sources import study1
from .utility import Utility,MissingCalibration,probabilities
from .voi import exact_voi

MODELS=['transfer','singleton','weakened','mean']

def diagnostics(menu,utility=None,decline_grid=(-8,0,8)):
    u=utility or Utility();result=[];p=probabilities(menu)
    for model in MODELS:
        try:values=u.tensor(menu,model);forced=exact_voi(values,p)
        except MissingCalibration as error:
            for category in menu['categories']:
                result.append(dict(menu_id=menu['menu_id'],model=model,regime='pending',decline=None,category=category['category'],status='pending_independent_endpoint_calibration',missing=str(error),voi=None,range=None,entropy=float(-sum(v*math.log(v) for v in p[len(result)%3] if v)),prior=None,mean=None,variance=None,worst=None,negative_probability=None,expected_negative=None,expected_absolute=None,pair_differs=None))
            continue
        for regime,decline in [('forced',None)]+[('optional_sensitivity',d) for d in decline_grid]:
            exact=forced if decline is None else exact_voi(values,p,decline)
            for j,category in enumerate(menu['categories']):
                v=np.array(exact['conditional'][j]);prob=np.array(p[j]);neutral=0 if j==0 else v[1]
                relative=v-neutral;mean=float(prob@v);activity=j==0
                result.append(dict(menu_id=menu['menu_id'],model=model,regime=regime,decline=decline,category=category['category'],status='archived_only_provisional_neutral_assumption' if decline is None else 'uncalibrated_decline_sensitivity_not_primary_prediction',missing='',voi=exact['voi'][j],range=float(np.ptp(v)),entropy=float(-sum(q*math.log(q) for q in prob if q)),prior=exact['prior'],mean=mean,variance=float(prob@((v-mean)**2)),worst=None if activity else float(relative.min()),negative_probability=None if activity else float(prob@(relative<0)),expected_negative=None if activity else float(prob@np.maximum(-relative,0)),expected_absolute=None if activity else float(prob@abs(relative)),pair_differs=float(1-prob@prob)))
    return result

def archived_candidate_pairs():
    d=study1();m=d['affine'];rows=[]
    for category in ['U','P','H','T','R']:
        negative=[a for a in d['atoms'] if a['feature']==category+'-'];positive=[a for a in d['atoms'] if a['feature']==category+'+']
        for n,p in itertools.product(negative,positive):
            v=[m['intercept']+m['slope']*float(n['A_logit_utility']),0,m['intercept']+m['slope']*float(p['A_logit_utility'])]
            rows.append(dict(category=category,negative_id=n['outcome_id'],positive_id=p['outcome_id'],values=v,range=max(v)-min(v),mean_uniform=sum(v)/3,mean_rare=.1*v[0]+.1*v[2],mean_frequent=.4*v[0]+.4*v[2],role='Archival nine-pair diagnostic only; supplied Study2 candidates remain unchanged'))
    return rows

def proposed_stakes_report():
    atoms={a['id']:a for a in csv_rows(SOURCE/'atomic_outcomes.csv')};u=Utility();rows=[]
    for c,bundle in itertools.product(['U','P','H','T','R'],[1,2]):
        values=[u.increment('B01',f'{c}{bundle}_low_{direction}') for direction in ['decrease','increase']]
        rows.append(dict(category=c,bundle=bundle,nominal_low_range=max(values+[0])-min(values+[0]),empirical_high_range=None,ratio=None,probability_high_exceeds_low=None,ready=False,reason='20 new endpoint A utilities /120 new B singleton increments are unmeasured. No seed inheritance or nominal monotonicity assumption.',required='Independent calibration plus joint range-uncertainty evidence; explicit-neutral pilot; researcher review'))
    return rows
