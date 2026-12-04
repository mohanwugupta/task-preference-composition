"""Signs and exact reparameterization of the already-fitted combined policy;no new fit."""
import numpy as np
from context import *
from predictions import FEATURES

def run():
 out=[]
 for reg in ['forced','optional']:
  for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
   z=read(HERE/f'information/primary_mixture/{reg}/fold{fi:02}/combined/FIT.json');raw={name:float(z['beta'][z['columns'].index(7+FEATURES.index(name))]/z['scale'][z['columns'].index(7+FEATURES.index(name))]) for name in ['magnitude','voi','entropy','harm']};out.append(dict(regime=reg,fold=fi,scheme=f['scheme'],raw_coefficients=raw,forced_symmetric_consequence_reparameterization=None if reg!='forced' else dict(rare_M_slope=raw['magnitude']+.18*raw['voi'],frequent_M_slope=raw['magnitude']+.48*raw['voi'],slope_difference=.30*raw['voi']),interpretation='Under exact neutral-middle symmetric-distribution identity,V and M×frequency are alternate coordinates. A negative partialVcoefficient is not positive normative-VOI support and cannot be treated as a causal effect of independently changingV. Optional outside-optionVOI lacks the same simple identity.'))
 save(HERE/'results/COMBINED_POLICY_COEFFICIENTS.json',out);print('COEFFICIENT_INTERPRETATION_COMPLETE',flush=True)
if __name__=='__main__':run()
