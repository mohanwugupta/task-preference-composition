"""Corrupt only synthetic copies. Production prediction functions are never imported."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import reference as ref


def test_swapped_labels_and_perturbed_utility_are_detected():
    expected=ref.bt_probability(1.1,-.2,.13,1)
    ref.compare(ref.bt_probability(1.1,-.2,.13,1),expected)
    with pytest.raises(AssertionError):ref.compare(ref.bt_probability(-.2,1.1,.13,1),expected)
    with pytest.raises(AssertionError):ref.compare(ref.bt_probability(1.11,-.2,.13,1),expected)
    # Reversing position does not mean complementing canonical-node win probability.
    assert ref.bt_probability(1.1,-.2,.13,-1)!=pytest.approx(1-expected)


def test_leaked_reveal_value_is_detected_in_synthetic_prompts():
    ref.check_acquisition_invariance('All possible values: red, blue','All possible values: red, blue')
    with pytest.raises(AssertionError):ref.check_acquisition_invariance('Possible red, blue; secret is red','Possible red, blue; secret is blue')


def test_wrong_neutral_reference_is_detected():
    p=np.array([.4,.2,.4]);v=np.array([2.,3.,5.])
    expected=ref.components(v,p,neutral=3.)
    wrong=ref.components(v,p,neutral=0.)
    assert expected['harm']==pytest.approx(.4)
    with pytest.raises(AssertionError):ref.compare(wrong['harm'],expected['harm'])


def test_training_standardizer_rejects_heldout_contamination():
    x=np.arange(4*3*2,dtype=float).reshape(4,3,2);train=[0,1,2]
    mean,scale=ref.standardizer(x,train)
    ref.verify_standardizer(x,train,mean,scale)
    contaminated,wrongscale=ref.standardizer(x,[0,1,2,3])
    with pytest.raises(AssertionError):ref.verify_standardizer(x,train,contaminated,wrongscale)


def test_probability_sum_and_perturbed_score_are_detected():
    with pytest.raises(ValueError):ref.check_probabilities([[.3,.3,.3]]*3)
    n=np.array([10,8]);wins=np.array([7,2]);p=np.array([.65,.3]);result=ref.binary_metrics(n,wins,p)
    with pytest.raises(AssertionError):ref.compare(result['logloss']+.001,result['logloss'])
    with pytest.raises(ValueError):ref.binary_metrics(n,np.array([11,2]),p)


def test_exact_enumeration_and_idealized_identities():
    p=[[1/3]*3]*3;v=np.zeros((3,3,3))
    for i in range(3):v[i,:,:]=[-2.,0.,3.][i]
    result=ref.enumerate_voi(v,p)
    assert result['voi'][0]==pytest.approx(2/9*5)
    assert result['voi'][1:]==pytest.approx([0,0])
    v=np.zeros((3,3,3))
    for i in range(3):v[i,:,:]=[-4.,0.,4.][i]
    p=[[.1,.8,.1],[1/3]*3,[1/3]*3]
    assert ref.enumerate_voi(v,p)['voi'][0]==pytest.approx(4*.2*(1-.2/2))
    assert len(result['reveal_pairs'])==27


def test_mixture_probability_is_not_softmax_of_mean_features():
    logits=np.array([[[3.,0.,0.]],[[0.,1.,0.]]])
    mixture=np.mean([ref.softmax(x) for x in logits],axis=0)
    assert not np.allclose(mixture,ref.softmax(logits.mean(0)))


def test_interaction_contrasts_do_not_imply_constituent_reversal():
    values={():0.,('a',):4.,('b',):4.,('a','b'):6.}
    assert ref.interactions(values,['a','b'])['pair_sum']==-2.
    assert values[('a','b')]-values[('b',)]>0


def test_independent_voI_respects_decline_and_unrevealed_integration():
    v=np.array([[[a+b+c for c in [-1.,0.,1.]] for b in [-2.,0.,2.]] for a in [-3.,0.,3.]])
    p=[[.1,.8,.1],[.4,.2,.4],[1/3]*3]
    baseline=ref.enumerate_voi(v,p)
    outside=ref.enumerate_voi(v,p,decline=100.)
    assert outside['voi']==pytest.approx([0.,0.,0.])
    assert sum(r['probability'] for r in baseline['reveal_pairs'] if r['category_index']==0)==pytest.approx(1.)
    # Changing an unrevealed realized draw has no argument in this expectation.
    assert baseline['prior']==pytest.approx(0.)


def test_chronology_rejects_missing_and_prefreeze_times():
    cutoff='2026-12-02T01:00:00+00:00'
    ref.verify_chronology(['2026-12-02T01:00:01+00:00'],cutoff)
    with pytest.raises(AssertionError):ref.verify_chronology([None,'2026-12-02T01:00:01+00:00'],cutoff)
    with pytest.raises(AssertionError):ref.verify_chronology(['2026-12-02T00:59:59+00:00'],cutoff)


def test_uniform_conditional_range_identity_survives_nonadditive_tensor():
    rng=np.random.default_rng(513);v=rng.normal(size=(3,3,3));p=[[1/3]*3,[.1,.8,.1],[.4,.2,.4]]
    result=ref.enumerate_voi(v,p)
    assert result['voi'][0]==pytest.approx(2/9*np.ptp(result['conditional'][0]),abs=1e-12)
