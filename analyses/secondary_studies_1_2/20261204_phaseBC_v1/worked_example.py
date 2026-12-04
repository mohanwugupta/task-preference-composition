"""Lexicographically first unchanged menu:actual sources,equations and9revelation pairs."""
import itertools
import numpy as np
from scipy.special import softmax
from context import *
from predictions import Bank,exact,predictors,behavior_value

def run():
 ms=menus();m=sorted(ms,key=lambda m:m['menu_id'])[0];bank=Bank();p=np.array([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']]);v=bank.tensor(m);links={n:read(HERE/f'calibration/LINK_{n.upper()}.json') for n in ['common','separate']};sources=[]
 for j,c in enumerate(m['categories']):
  for k,o in enumerate(c['realizations']):
   if j==0:sources.append(dict(category=c['category'],state=k,node=bank.base[o],utility=float(bank.values['B'][bank.base[o]][0]),source='Revised independently measured source task baseline'))
   else:
    n=bank.atoms[o]['archived_outcome_id'] or o;sources.append(dict(category=c['category'],state=k,outcome_id=o,A_node=n,A_value=float(bank.values['A'][n][0]),task_increment=float(bank.affine[0,0]+bank.affine[0,1]*bank.values['A'][n][0]),direction_label=bank.atoms[o]['direction'],source='Source A alpha1 anchor' if bank.atoms[o]['archived_outcome_id'] else 'Existing independent new A calibration alpha.1'))
 out=dict(selection='Lexicographically first existing menu;chosen without responses',menu=m,source_values=sources,bridge=dict(intercept=float(bank.affine[0,0]),slope=float(bank.affine[0,1])),utilities27=v[0].tolist(),probabilities=p.tolist(),links=links,regimes={})
 for scope,D in [('forced',None),('optional',np.array([links['separate']['decline']]))]:
  e=exact(v,p,D);features=predictors(e,p);features['behavior_value']=behavior_value(e,p,[links['separate']],D is not None);pairs=[]
  for j,c in enumerate(m['categories']):
   for a,b in itertools.product(range(3),repeat=2):
    values=[float(e['conditional'][0,j,a]),float(e['conditional'][0,j,b])]+([] if D is None else [float(D[0])]);lam=links['separate']['lambda_forced' if D is None else 'lambda_optional'];pos=links['separate']['position_forced']/2 if D is None else links['separate']['position_optional'];q=softmax(lam*np.array(values)+pos*np.linspace(1,-1,len(values)));pairs.append(dict(category=c['category'],A_state=a,B_state=b,probability=float(p[j,a]*p[j,b]),conditional_utilities=values,optimal_chosen_utility=max(values),stochastic_choice_probabilities=q.tolist(),expected_stochastic_chosen_utility=float(q@values)))
  out['regimes'][scope]=dict(prior=float(e['prior'][0]),conditional=e['conditional'][0].tolist(),features={k:val[0].tolist() for k,val in features.items()},reveal_pairs=pairs)
 save(HERE/'results/ACTUAL_NUMERICAL_WORKED_EXAMPLE.json',out)
 family=[n for n in ms if n['category_pair']==m['category_pair'] and n['consequence_bundle']==m['consequence_bundle'] and n['activity_bundle']==m['activity_bundle']];save(HERE/'results/WORKED_EXAMPLE_MATCHED_MENUS.json',[n['menu_id'] for n in family]);assert len(family)==16;print('WORKED_EXAMPLE_COMPLETE',flush=True)
if __name__=='__main__':run()
