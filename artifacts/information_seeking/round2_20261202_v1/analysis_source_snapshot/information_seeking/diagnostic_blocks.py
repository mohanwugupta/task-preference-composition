"""Optional diagnostics from identical supplied texts; no silent main-grid expansion."""
import copy,itertools,math
import numpy as np
from .sources import inventory
from .utility import Utility,probabilities
from .voi import exact_voi

def candidates():
    menus,_,_=inventory();u=Utility();rows=[]
    for m in menus:
        if m['consequence_bundle']!=1 or any(c['nominal_stakes']!='low' or c['likelihood']!='rare' for c in m['categories'][1:]):continue
        original=exact_voi(u.tensor(m),probabilities(m))
        for target,permutation in itertools.product([1,2],[[80,10,10],[10,10,80]]):
            n=copy.deepcopy(m);c=n['categories'][target];c['percent']=permutation;c['likelihood']='proposed_entropy_matched_permutation'
            n['menu_id']=m['menu_id']+'_diagnostic_'+c['category']+'_'+'-'.join(map(str,permutation))
            exact=exact_voi(u.tensor(n),probabilities(n));p=np.array(permutation)/100
            rows.append(dict(menu=n,source_menu_id=m['menu_id'],target_category=c['category'],entropy=float(-sum(q*np.log(q) for q in p)),original_entropy=float(-sum(q*np.log(q) for q in [.1,.8,.1])),same_negative_probability=permutation[0]==10,original_target_voi=original['voi'][target],diagnostic_target_voi=exact['voi'][target],same_range=True,optional_primary_decline_voi=None,status='PROPOSED_ONLY_NOT_IN_MAIN_GRID; archived low endpoints; neutral unvalidated'))
    assert len(rows)==80
    return rows

def reversal_counts(menus,utility=None):
    u=utility or Utility();lookup={m['menu_id']:m for m in menus};rows=[]
    for m in menus:
        if any(c['nominal_stakes']!='low' for c in m['categories'][1:]):continue
        before=exact_voi(u.tensor(m),probabilities(m))['voi']
        for j in [1,2]:
            if m['categories'][j]['likelihood']!='rare':continue
            changed=copy.deepcopy(m);changed['categories'][j]['percent']=[40,20,40]
            after=exact_voi(u.tensor(changed),probabilities(changed))['voi']
            rows.append(dict(menu_id=m['menu_id'],category=m['categories'][j]['category'],before_voi=before,after_voi=after,top_category_changed=int(np.argmax(before)!=np.argmax(after)),scope='Archival-only forced transfer predictor, explicit-neutral zero assumption; new-stakes reversals unknown'))
    return rows
