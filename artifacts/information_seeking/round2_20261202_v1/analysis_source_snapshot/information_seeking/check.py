"""Count generated trials independently of the construction code."""
from collections import Counter,defaultdict
import itertools,json,math
import numpy as np
from .sources import inventory

def check_trials(trials):
    menus,catalog,atoms=inventory();lookup={m['menu_id']:m for m in menus};ids=set();counts=Counter();assign=defaultdict(list);swaps=defaultdict(list);orders=defaultdict(set);draws={};shared=defaultdict(set);unique_samples={};pairs=Counter();cellset=set()
    calls=0
    for t in trials:
        assert t['trial_id'] not in ids;ids.add(t['trial_id']);cellset.add(t['cell_id'])
        menu=lookup[t['menu_id']];names=[c['category'] for c in menu['categories']]
        assert set(t['order'])==set(names) and set(t['hidden'])==set(names)
        assert t['assigned'] in names and t['regime'] in ['forced','optional'] and t['arm'] in ['self','random']
        assert all(sorted(v)==[0,1,2] for v in t['realization_orders'].values())
        key=(t['menu_id'],tuple(t['order']),t['regime'],t['arm']);counts[key]+=1
        if t['arm']=='random':assign[key].append(t['assigned'])
        swaps[key].append(t['swap'])
        for category,o in t['realization_orders'].items():orders[key+(category,)].add(tuple(o))
        body=json.dumps(t['hidden'],sort_keys=True)
        if t['draw_id'] in draws:assert draws[t['draw_id']]==body
        draws[t['draw_id']]=body;shared[t['draw_id']].add((t['regime'],t['arm']))
        unique_samples[t['draw_id']]=(t['menu_id'],t['hidden'])
        if t['arm']=='random':pairs[(t['menu_id'],tuple(t['order']),t['regime'],t['assigned'],t['swap'])]+=1
        calls+=2 if t['arm']=='self' else 1
    assert len(ids)==92160 and len(cellset)==15360 and calls==138240
    assert len(counts)==15360 and set(counts.values())=={6}
    assert all(Counter(v)=={c:2 for c in lookup[k[0]]['categories'] for c in [c['category']]} for k,v in assign.items())
    assert all(Counter(v)=={False:3,True:3} for v in swaps.values())
    assert all(len(v)==6 for v in orders.values())
    assert set(pairs.values())=={1}
    assert len(draws)==3840 and all(len(v)==4 for v in shared.values())
    # Monte Carlo check across distinct hidden draws, not matched duplicates. Five-sigma reporting tolerance.
    frequencies=defaultdict(Counter);N=Counter();cross=defaultdict(Counter)
    for menu_id,hidden in unique_samples.values():
        m=lookup[menu_id]
        for c in m['categories']:
            category=c['category'];prob=tuple([1/3]*3 if category=='activity' else [x/100 for x in c['percent']])
            for side in range(2):frequencies[(category,prob)][hidden[category][side]]+=1;N[category,prob]+=1
            cross[category,prob][tuple(hidden[category])]+=1
    frequency_report=[]
    for (category,p),n in N.items():
        for level in range(3):
            actual=frequencies[category,p][level];expected=n*p[level];tol=5*math.sqrt(n*p[level]*(1-p[level]))+1
            assert abs(actual-expected)<=tol
        observed=np.array([[cross[category,p][i,j] for j in range(3)] for i in range(3)]);expected=observed.sum()*np.outer(p,p)
        # Report association instead of claiming the deterministic file proves IID.
        chi=float(((observed-expected)**2/expected).sum())
        frequency_report.append(dict(category=category,p=p,draws=n,counts=dict(frequencies[category,p]),A_by_B_counts=observed.tolist(),independence_chi_square=chi))
    return dict(status='structural_checks_passed',trials=len(ids),presentation_cells=len(cellset),menus=len(menus),planned_primary_calls=calls,matched_draw_clusters=len(draws),random_reveals_per_category_per_cell=2,swaps_per_cell=3,assigned_category_by_swap_cells=1,realization_permutations_per_category_per_cell=6,latent_frequency_checks=frequency_report,full_cross_of_three_realization_orders=False,scientific_readiness=False,reason='Empirical new endpoint, neutral, decline calibration and researcher review pending')
