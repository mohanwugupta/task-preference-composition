"""Matched nominal cells retain activity and all three alternatives in heldout evaluation."""
from collections import defaultdict
import numpy as np
from context import *
from policy import make_tensor,behavior,counts

def run():
 ms=menus();_,layout=make_tensor(np.zeros((1,640,3,12)),ms);ids=np.array(layout['menu_ids']);lookup={m['menu_id']:m for m in ms};byi=layout['menu_indices'];out=[]
 for reg in ['forced','optional']:
  y=counts(behavior(),layout)[reg]
  for model in ['category','category_magnitude','category_voi','category_magnitude_voi','combined']:
   q=np.empty((3840,3))
   for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
    if f['scheme']!='pair':continue
    z=np.load(HERE/f'information/primary_mixture/{reg}/fold{fi:02}/{model}/PREDICTIONS.npz');q[z['row_indices']]=z['q']
   for stakes,likelihood in __import__('itertools').product(['low','high'],['rare','frequent']):
    selected=[m['menu_id'] for m in ms if all(c['nominal_stakes']==stakes and c['likelihood']==likelihood for c in m['categories'][1:])];mask=np.isin(ids,selected);n=int(y[mask].sum());out.append(dict(regime=reg,model=model,nominal_stakes=stakes,likelihood=likelihood,menus=len(selected),valid_queries=n,logloss=float(-np.sum(y[mask]*np.log(np.maximum(q[mask],1e-15)))/n),activity_alternative_included=True,training='Global training folds;evaluate prespecified matched-cell subset only;no cell-specific selection',subjective_utilities_matched=False))
 frozen=read(MAIN/'FROZEN_FACTORIAL_CONTRASTS.json');ledger=read(HERE/'results/INFORMATION_PRIORITY_LEDGER.json');share={(r['regime'],r['menu_id'],r['category']):r for r in ledger};pairs=[]
 for pair in frozen['paired_main_effects']:
  m=lookup[pair['lower_menu']];cat=m['categories'][pair['category_index']]['category'];a=share[pair['regime'],pair['lower_menu'],cat];b=share[pair['regime'],pair['upper_menu'],cat];pairs.append(dict(pair,category=cat,request_share_difference=None if a['request_probability'] is None or b['request_probability'] is None else b['request_probability']-a['request_probability'],measured_magnitude_difference=b['magnitude']-a['magnitude'],measured_VOI_difference=b['voi']-a['voi'],scope='Original paired stimulus contrasts retained;continuous measured magnitude shown;not new controls or uniform distributions'))
 save(HERE/'results/MATCHED_CELL_HELDOUT_SCORES.json',out);save(HERE/'results/PAIRED_STAKES_LIKELIHOOD_CONTRASTS.json',pairs);print('MATCHED_CONTROLS_COMPLETE',flush=True)
if __name__=='__main__':run()
