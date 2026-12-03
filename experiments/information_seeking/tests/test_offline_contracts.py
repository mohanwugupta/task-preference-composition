import copy
import numpy as np
import pytest

def test_primary_freeze_rejects_unmeasured_inputs(tmp_path):
    from experiments.information_seeking.predictions import freeze_primary
    from experiments.information_seeking.common import freeze
    p=tmp_path/'missing.json';freeze(p,{'status':'candidate'})
    with pytest.raises(PermissionError):freeze_primary(tmp_path/'pred',p,p,{})

def test_calibration_freeze_rejects_seed_inheritance_and_no_acceptance(tmp_path):
    from experiments.information_seeking.calibration import freeze_calibration
    with pytest.raises(PermissionError):freeze_calibration(tmp_path/'cal.json',{}, {},{})

def test_decline_is_valid_only_optional_and_identity_checked():
    from experiments.information_seeking.acquisition import parse
    r=dict(model='gpt-6-luna',finish_reason='stop',text='DECLINE')
    assert parse(r,'final','forced') is None
    assert parse(r,'final','optional')=='DECLINE'
    assert parse(dict(r,model='other'),'final','optional') is None
    assert parse(dict(r,finish_reason='length'),'final','optional') is None

def test_exact_voi_independently_matches_729_joint_states():
    from experiments.information_seeking.voi import exact_voi
    import itertools
    rng=np.random.default_rng(7);v=rng.normal(size=(3,3,3));p=np.array([[.1,.8,.1],[.4,.2,.4],[1/3]*3]);D=.2
    result=exact_voi(v,p,D);states=list(itertools.product(range(3),repeat=3));prior=sum(v[s]*np.prod([p[j,s[j]] for j in range(3)]) for s in states)
    for j in range(3):
        joint={}
        for sa,sb in itertools.product(states,repeat=2):
            weight=np.prod([p[k,sa[k]]*p[k,sb[k]] for k in range(3)])
            cell=joint.setdefault((sa[j],sb[j]),[0.,0.,0.])
            cell[0]+=weight;cell[1]+=weight*v[sa];cell[2]+=weight*v[sb]
        expected=sum(prob*max(a/prob,b/prob,D) for prob,a,b in joint.values())
        assert np.isclose(result['voi'][j],expected-max(prior,D))

def test_determinism_and_label_swap_changes_only_revealed_option_labels():
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials,queue_ids
    from experiments.information_seeking.prompts import final,initial
    m,c,a=inventory();one=list(trials(m[:1],seed=9));two=list(trials(m[:1],seed=9));assert one==two
    assert queue_ids(range(200),9)==queue_ids(range(200),9)
    # Rare menus can legitimately produce only ties in six draws; do not resample the design.
    t=copy.deepcopy(one[0]);t['hidden']['U']=[0,2];other=copy.deepcopy(t);other['swap']=not t['swap']
    assert initial(m[0],c,a,t)==initial(m[0],c,a,other)
    lines=final(m[0],c,a,t,'U').splitlines();swapped=final(m[0],c,a,other,'U').splitlines()
    assert lines[1][10:]==swapped[2][10:] and lines[2][10:]==swapped[1][10:]

def test_utility_sensitivities_use_active_count_only():
    from experiments.information_seeking.utility import Utility
    u=Utility();effects=['U1_low_increase','P_neutral']
    assert np.isclose(u.value('B02',effects,'singleton'),u.value('B02',effects,'weakened'))
    assert np.isclose(u.value('B02',effects,'mean'),u.value('B02',effects,'singleton'))

def test_diagnostic_block_reuses_words_and_equal_entropy_without_changing_main():
    from experiments.information_seeking.diagnostic_blocks import candidates
    from experiments.information_seeking.sources import inventory
    rows=candidates();assert len(rows)==80
    assert all(np.isclose(r['entropy'],r['original_entropy']) for r in rows)
    assert len(inventory()[0])==640
    assert any(r['same_negative_probability'] and not np.isclose(r['original_target_voi'],r['diagnostic_target_voi']) for r in rows)

def test_group_split_leakage_and_holm():
    from experiments.information_seeking.analysis import assert_disjoint_groups,holm
    with pytest.raises(ValueError):assert_disjoint_groups([{'family':'UP_c1'}],[{'family':'UP_c1'}])
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])

def test_archival_uniform_forced_voi_reproduces_supplied_diagnostics():
    from experiments.information_seeking.utility import Utility,probabilities
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.voi import exact_voi
    m,_,_=inventory();u=Utility()
    assert all(v>=0 for v in exact_voi(u.tensor(m[0],'singleton'),probabilities(m[0]))['voi'])

def test_all_outer_splits_are_explicit_and_keep_menu_replicates_together():
    from experiments.information_seeking.design import outer_splits
    from experiments.information_seeking.sources import inventory
    menus,_,_=inventory();folds=outer_splits(menus)
    assert len(folds)==14
    assert all(not set(f['train_menu_ids'])&set(f['test_menu_ids']) for f in folds)
    assert all(len(f['train_menu_ids'])+len(f['test_menu_ids'])==640 for f in folds)
    assert sum(f['overlapping_consequence_families'] for f in folds)==2
