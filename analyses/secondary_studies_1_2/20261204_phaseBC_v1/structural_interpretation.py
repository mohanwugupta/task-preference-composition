"""Algebraic overlap and explicit limitations of the frozen likelihood-interaction contrast."""
import numpy as np
from context import *
from predictions import FEATURES

def run():
 ms=menus();z=np.load(HERE/'predictions/GLS__transfer__measured__forced.npz');x=z['point'];ix={n:i for i,n in enumerate(FEATURES)};cat=np.array([[int(c['category']==n) for n in ['U','P','H','T','R']] for m in ms for c in m['categories']]);M=x[:,:,ix['magnitude']].ravel();V=x[:,:,ix['voi']].ravel();freq=np.array([int(c['likelihood']=='frequent') for m in ms for c in m['categories']]);product=M*freq;design=np.column_stack([cat,M,V,product]);scale=design.std(0);sv=np.linalg.svd(design/np.maximum(scale,1e-12),compute_uv=False);identities=[]
 for i,m in enumerate(ms):
  for j,c in enumerate(m['categories']):
   if j==0:continue
   p=np.array(c['percent'])/100;means=z['conditional_point'][i,j];neutral_between=bool(min(means[0],means[2])<=means[1]<=max(means[0],means[2]));rule=p[0]*(1-p[0])*x[i,j,ix['range']];err=abs(V[i*3+j]-rule)
   if neutral_between:assert err<1e-9
   identities.append(dict(menu_id=m['menu_id'],category=c['category'],neutral_between_endpoints=neutral_between,exact_symmetric_probability_range_identity_error=float(err),magnitude_V_interaction_identity_error=float(abs(V[i*3+j]-(.18*x[i,j,ix['magnitude']]+.30*freq[i*3+j]*x[i,j,ix['magnitude']])))))
 save(HERE/'results/LIKELIHOOD_INTERACTION_METHOD_REVIEW.json',dict(status='computed_frozen_contrast;not_a_clean_hierarchical_moderation_test',frozen_formula='category+M+V versus category+M+V+M×frequent',issue='No independently free frequent main-effect coefficient;increment can mix moderation with a likelihood intercept shift. Preserve existing fits and do not interpret it as isolated moderation.',additional_overlap='For symmetric tail probability t and measured neutral between endpoints,V=t(1−t)R. With R=2M,rare/frequent main distributions imply V=.18M+.30M×frequent. These accounts overlap exactly on that subset;remaining leverage comes from activity/neutral-order exceptions.',design_singular_values=sv.tolist(),design_rank=int(sum(sv>sv[0]*1e-9)),neutral_between_conditions=sum(r['neutral_between_endpoints'] for r in identities),consequence_menu_conditions=len(identities),identities=identities,proposed_amendment='Researcher-review a hierarchical likelihood main-effect sensitivity and explicitly test equivalence/collinearity before any such new fit. No affected new model fit here.',original_fourth_primary_contrast_retained=True,acceptance_criteria_not_relaxed=True))
 old=read(HERE/'results/MODEL_OVERLAP.json')
 for r,m in zip(old['argmax_disagreement'],ms):
  i=next(k for k,q in enumerate(ms) if q['menu_id']==r['menu_id']);r['ties']={n:bool(np.isclose(x[i,:,ix[n]],np.max(x[i,:,ix[n]]),atol=1e-9,rtol=0).sum()>1) for n in ['magnitude','entropy','harm','voi','behavior_value']}
 save(HERE/'results/MODEL_OVERLAP_WITH_TIE_MASKS.json',old);print('STRUCTURAL_INTERPRETATION_COMPLETE',flush=True)
if __name__=='__main__':run()
