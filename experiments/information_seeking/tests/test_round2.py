import numpy as np
import pytest

def test_probability_formats_preserve_probabilities_answers_and_split():
    from experiments.information_seeking.round2.comprehension import questions,render
    dev=questions('development');held=questions('validation')
    assert not {q['family'] for q in dev}&{q['family'] for q in held}
    assert {q['context'] for q in dev}=={'abstract','evaluative'}
    for q in dev[:30]:
        assert q['answer'] in ['1','2']
        for format in ['percentage','natural_frequency','table']:
            text=render(q,format)
            assert q['left_label'] in text and q['right_label'] in text
            assert 'correct answer' not in text.lower()

def test_measured_neutral_replaces_only_explicit_neutral_not_omission():
    from experiments.information_seeking.round2.utilities import MeasuredUtility
    cal={'A':{'U_neutral':2.},'B_increments':{'B01_U_neutral':3.}}
    u=MeasuredUtility(cal,neutral_mode='measured')
    assert np.isclose(u.increment('B01','U_neutral','transfer'),-.033251148096214156+.6503664353365392*2)
    assert u.value('B01',[],'singleton')==0
    assert u.value('B01',['U_neutral'],'singleton')==3
    assert MeasuredUtility(cal,neutral_mode='zero').increment('B01','U_neutral')==0

def test_shared_cap_includes_first_calibration_without_mutating_it(tmp_path):
    from experiments.information_seeking.round2.run import cumulative_journal
    j=cumulative_journal(tmp_path,prior_cost=.548454505871,prior_hash='source')
    assert j.report()['settled']==.548454505871 and j.report()['cap']==20
    j2=cumulative_journal(tmp_path,prior_cost=.548454505871,prior_hash='source')
    assert j2.report()['n_jobs']==1

def test_development_selection_cannot_use_heldout():
    from experiments.information_seeking.round2.comprehension import choose_format
    with pytest.raises(ValueError):choose_format([{'split':'validation'}])

def test_adaptive_selection_excludes_used_pairs_and_target_itself():
    from experiments.information_seeking.round2.bracketing import select_anchor
    assert select_anchor('x',{'x':1.,'a':1.1,'b':2.},used={tuple(sorted(['x','a']))})=='b'

def test_uniform_three_level_additive_voi_equals_range_for_measured_neutral():
    from experiments.information_seeking.voi import iid_information_value
    v=[-4,2,7]
    assert np.isclose(iid_information_value(v,[1/3]*3),2/9*11)

def test_vectorized_exact_integration_matches_scalar_with_interactions_and_decline():
    from experiments.information_seeking.round2.predictions import exact_batch
    from experiments.information_seeking.voi import exact_voi
    rng=np.random.default_rng(712);v=rng.normal(size=(7,3,3,3));p=np.array([[.1,.8,.1],[.4,.2,.4],[1/3]*3])
    for D in [None,-.3,1.]:
        batch=exact_batch(v,p,D)
        for i in range(7):
            scalar=exact_voi(v[i],p,D)
            for key in ['prior','conditional','voi']:assert np.allclose(batch[key][i],scalar[key])

def test_recovery_distinguishes_equivalence_from_small_predictive_gap():
    from experiments.information_seeking.round2.recovery import compare_policies
    p=np.array([[.2,.3,.5],[.3,.4,.3]])
    assert compare_policies(p,p)['mathematically_equal']
    assert not compare_policies(p,p[:,::-1])['mathematically_equal']
    assert compare_policies(p,p+np.array([[1e-5,-1e-5,0]]))['empirically_indistinguishable']

def test_joint_posterior_gradient_matches_centered_penalized_likelihood():
    from experiments.information_seeking.round2.uncertainty import log_density
    fit={'utilities':{'a':0.,'x':2.,'y':-1.},'covariance_parameters':['x','y'],'regularizer':.1,'position':.2}
    rows=[{'i':'x','j':'a','z':1,'wins':4,'n':8},{'i':'y','j':'x','z':-1,'wins':1,'n':4}]
    objective,names,mode=log_density(fit,rows);v,grad=objective(mode);eps=1e-5
    numerical=[(objective(mode+eps*np.eye(2)[i])[0]-objective(mode-eps*np.eye(2)[i])[0])/(2*eps) for i in range(2)]
    assert np.allclose(grad,numerical,atol=1e-7)

def test_completed_calibration_reentry_never_constructs_paid_client(tmp_path,monkeypatch):
    import experiments.information_seeking.round2.run as collector
    from experiments.information_seeking.common import freeze
    freeze(tmp_path/'COLLECTION_COMPLETE.json',{'main_calls':0})
    def forbidden():raise AssertionError('Completed run constructed paid client')
    monkeypatch.setattr(collector,'Native',forbidden)
    collector.run(tmp_path)

def test_main_prompts_omit_explicit_comprehension_reminder():
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.prompts import initial
    menus,catalog,atoms=inventory();t=next(trials(menus,20261202));prompt=initial(menus[0],catalog,atoms,t)
    assert 'Unknown realizations are not absent effects.' not in prompt
    assert 'Which category more often' not in prompt
    assert 'Draws across categories are independent.' in prompt

def test_exact_voi_accepts_independent_decline_utility_draws():
    from experiments.information_seeking.round2.predictions import exact_batch
    from experiments.information_seeking.voi import exact_voi
    rng=np.random.default_rng(83);v=rng.normal(size=(5,3,3,3));p=np.array([[1/3]*3]*3);D=np.array([-3,-1,0,1,3.])
    actual=exact_batch(v,p,D)['voi']
    expected=np.array([exact_voi(values,p,d)['voi'] for values,d in zip(v,D)])
    assert np.allclose(actual,expected)

def test_entropy_and_difference_probability_are_equivalent_with_category_intercepts():
    from experiments.information_seeking.round2.recovery_adjusted import uncertainty_equivalence
    categories=np.eye(3)[[0,0,1,1,2]];entropy=np.array([.639031859650177,.1, .639031859650177,.1,1.09861228866811])
    # Two consequence probability types plus a single fixed activity distribution.
    p=np.array([.34,.64,.34,.64,2/3]);entropy[[1,3]]=-(2*.4*np.log(.4)+.2*np.log(.2))
    result=uncertainty_equivalence(categories,entropy,p)
    assert result['max_absolute_residual']<1e-10 and result['equivalent_given_category_intercepts']

def test_completed_authorized_round_cannot_fork_a_new_paid_ledger(tmp_path,monkeypatch):
    import experiments.information_seeking.round2.run as collector
    from experiments.information_seeking.common import freeze
    finished=tmp_path/'authorized';freeze(finished/'COLLECTION_COMPLETE.json',{'main_calls':0})
    monkeypatch.setattr(collector,'ROOT',finished)
    def forbidden(*args):raise AssertionError('New paid ledger preparation was reached')
    monkeypatch.setattr(collector,'prepare',forbidden)
    with pytest.raises(PermissionError):collector.run(tmp_path/'another_paid_archive')

def test_validation_chronology_checks_actual_prefixed_stage():
    from experiments.information_seeking.round2.audit import assert_validation_after_selection
    job={'stage':'r2_comprehension_validation','original':{'split':'validation'}}
    with pytest.raises(AssertionError):
        assert_validation_after_selection(job,{'started_at':'2026-12-02T20:00:00+00:00'},{'selected_at':'2026-12-02T21:00:00+00:00'})

def test_legacy_zero_neutral_calibration_cannot_silently_become_primary(tmp_path):
    from experiments.information_seeking.predictions import freeze_primary
    from experiments.information_seeking.common import freeze
    path=tmp_path/'legacy.json';freeze(path,{'status':'independent_calibration_frozen_no_main_authorization','decline_validated':True,'decline':0})
    review={k:True for k in ['semantic_reviewed','stakes_reviewed','design_approved','measurement_acceptance_approved']}
    with pytest.raises(PermissionError,match='measured neutral'):freeze_primary(tmp_path/'seal',path,path,review)
