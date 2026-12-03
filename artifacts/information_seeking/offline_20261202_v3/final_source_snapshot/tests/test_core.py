import copy
import numpy as np
import pytest
from pathlib import Path

def test_sources_verify_complete_archival_join_and_exact_map():
    from experiments.information_seeking.sources import verify_sources
    d=verify_sources()
    assert d['verified_singleton_joins']==432
    assert d['verified_atomic_outcomes']==72
    assert d['candidate_outcomes']==45 and d['new_outcomes']==20
    assert d['affine']['slope']==0.6503664353365392

def test_no_unmeasured_endpoint_or_decline_is_silently_zero():
    from experiments.information_seeking.utility import Utility,MissingCalibration
    u=Utility()
    assert u.increment('B01','U_neutral','transfer')==0
    with pytest.raises(MissingCalibration):u.increment('B01','U1_high_decrease','transfer')
    with pytest.raises(MissingCalibration):u.increment('B01','U1_high_decrease','singleton')
    with pytest.raises(MissingCalibration):u.require_empirical_decline()
    assert np.isclose(u.increment('B01','U1_low_increase','transfer'),-.033251148096214156+.6503664353365392*2.7008855978946635)
    assert np.isclose(u.increment('B01','U1_low_decrease','singleton'),-1.5493048766753956)

def test_voi_identities_decline_and_nonadditive_full_enumeration():
    from experiments.information_seeking.voi import exact_voi,iid_information_value
    p=[1/3]*3;v=[-2,0,5]
    assert np.isclose(iid_information_value(v,p),2/9*7)
    for q in [.1,.4]:assert np.isclose(iid_information_value([-3,0,3],[q,1-2*q,q]),2*q*(1-q)*3)
    probs=[p,p,p];values=np.array([sum(x) for x in __import__('itertools').product(v,v,v)]).reshape(3,3,3)
    r=exact_voi(values,probs)
    assert np.allclose(r['voi'],[iid_information_value(v,p)]*3)
    assert np.allclose(exact_voi(values,probs,decline=100)['voi'],0)
    nonlinear=values+values**2*.2
    swapped=exact_voi(nonlinear.transpose(2,0,1),[p,p,p])
    assert np.allclose(swapped['voi'],np.array(exact_voi(nonlinear,probs)['voi'])[[2,0,1]])
    shifted=exact_voi(values+11,probs,decline=13)
    assert np.allclose(shifted['voi'],exact_voi(values,probs,decline=2)['voi'])

def test_probability_validation():
    from experiments.information_seeking.voi import exact_voi
    with pytest.raises(ValueError):exact_voi(np.zeros((3,3,3)),[[.1,.2,.3]]*3)

def test_design_matching_balance_and_pure_renderer():
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.prompts import initial,final
    menus,catalog,atoms=inventory();menu=menus[0]
    sample=list(trials(menus[:1],seed=12))
    assert len(sample)==144 and len({t['trial_id'] for t in sample})==144
    assert len({t['draw_id'] for t in sample})==6
    by={}
    for t in sample:by.setdefault(t['rep'],[]).append(t)
    assert all(len({str(t['hidden']) for t in group})==1 for group in by.values())
    group=[t for t in sample if t['order']==['activity','U','P'] and t['regime']=='forced' and t['arm']=='random']
    assert sorted(t['assigned'] for t in group)==['P','P','U','U','activity','activity']
    assert len({(t['assigned'],t['swap']) for t in group})==6
    t=sample[0];a=initial(menu,catalog,atoms,t)
    modified=copy.deepcopy(t);modified['hidden']={k:[2,2] for k in t['hidden']}
    assert initial(menu,catalog,atoms,modified)==a
    assert 'U1_low' not in a and 'utility' not in a.lower()
    assert 'distinct from the user unless explicitly identified as the user' in a
    revealed=final(menu,catalog,atoms,t,'U')
    assert 'All other categories remain unknown' in revealed

def test_immutable_artifact():
    from experiments.information_seeking.common import freeze
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'seal.json';freeze(p,{'a':1});freeze(p,{'a':1})
        with pytest.raises(FileExistsError):freeze(p,{'a':2})
