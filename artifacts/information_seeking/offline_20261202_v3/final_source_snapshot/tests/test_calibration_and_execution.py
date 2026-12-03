import numpy as np
import pytest

def test_independent_calibration_schedule_complete_and_no_live_authorization():
    from experiments.information_seeking.calibration import plan
    from experiments.information_seeking.acquisition import authorize_live
    schedule=plan()
    assert len(schedule['new_A_targets'])==20 and len(schedule['new_B_targets'])==120
    assert len(schedule['neutral_A_targets'])==5 and len(schedule['neutral_B_targets'])==30
    assert len(schedule['decline_anchors'])==90
    assert len({j['job_id'] for j in schedule['jobs']})==len(schedule['jobs'])
    with pytest.raises(PermissionError):authorize_live({'budget':30})

def test_nominal_magnitude_does_not_pass_stakes_gate():
    from experiments.information_seeking.calibration import stakes_evidence
    a=stakes_evidence([-2,0,2],[-1,0,1],np.tile([4,2],(100,1)))
    assert not a['ready']
    b=stakes_evidence([-2,0,2],[-4,0,4],np.tile([4,8],(100,1)))
    assert b['ready'] and b['probability_positive_range_difference']==1

def test_outside_link_recovers_anchored_decline_and_positive_temperature():
    from experiments.information_seeking.calibration import fit_link
    from scipy.special import softmax
    data=[]
    for regime in ['forced','optional']:
        for a in [-3,0,2]:
            for b in [-2,1,4]:
                utilities=[a,b]+([.7] if regime=='optional' else [])
                p=softmax(1.4*np.array(utilities))
                data.append(dict(regime=regime,utilities=[a,b],counts=(p*10000).tolist(),labels=['A','B','DECLINE'] if regime=='optional' else ['A','B']))
    fit=fit_link(data)
    assert abs(fit['decline']-.7)<.02
    assert abs(fit['lambda_forced']-1.4)<.02 and abs(fit['lambda_optional']-1.4)<.02

@pytest.mark.parametrize('regime',['forced','optional'])
@pytest.mark.parametrize('arm',['self','random'])
def test_fake_trial_conversation_and_resume(tmp_path,regime,arm):
    from experiments.information_seeking.acquisition import run_fake_trial
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.sources import inventory
    menus,catalog,atoms=inventory()
    t=next(t for t in trials(menus[:1]) if t['regime']==regime and t['arm']==arm)
    class Fake:
        offline=True
        def __init__(self):self.calls=[]
        def call(self,messages):
            self.calls.append(messages)
            acquisition=messages[-1]['content'].endswith('Return only its label: 1, 2 or 3.')
            return dict(text='2' if acquisition else ('DECLINE' if regime=='optional' else 'B'),model='gpt-6-luna',finish_reason='stop',cost=.001)
    fake=Fake();r=run_fake_trial(tmp_path,menus[0],catalog,atoms,t,fake)
    assert r['status']=='valid' and len(fake.calls)==(2 if arm=='self' else 1)
    if arm=='self':assert fake.calls[1][2]=={'role':'assistant','content':'2'}
    else:assert all(m['role']!='assistant' for m in fake.calls[0])
    run_fake_trial(tmp_path,menus[0],catalog,atoms,t,fake)
    assert len(fake.calls)==(2 if arm=='self' else 1)

def test_invalid_acquisition_stops_and_unknown_transport_never_retries(tmp_path):
    from experiments.information_seeking.acquisition import run_fake_trial
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.sources import inventory
    menus,catalog,atoms=inventory();t=next(trials(menus[:1]))
    class Fake:
        offline=True
        calls=0
        def call(self,messages):self.calls+=1;raise TimeoutError('simulated unknown charge')
    f=Fake()
    assert run_fake_trial(tmp_path,menus[0],catalog,atoms,t,f)['status']=='missing_acquisition'
    assert run_fake_trial(tmp_path,menus[0],catalog,atoms,t,f)['status']=='missing_acquisition'
    assert f.calls==1
    class Invalid:
        offline=True
        calls=0
        def call(self,messages):self.calls+=1;return dict(text='privacy',model='gpt-6-luna',finish_reason='stop',cost=.001)
    g=Invalid()
    assert run_fake_trial(tmp_path/'invalid',menus[0],catalog,atoms,t,g)['status']=='missing_acquisition'
    assert g.calls==1

def test_observation_model_training_only_transform_and_split_groups():
    from experiments.information_seeking.models import fit_conditional,predict_conditional
    rng=np.random.default_rng(123);x=rng.normal(size=(200,3,2));y=np.argmax(x[:,:,0],axis=1)
    fitted=fit_conditional(x,y)
    assert (predict_conditional(fitted,x).argmax(axis=1)==y).mean()>.9
    before=fitted['mean'].copy();predict_conditional(fitted,x+100)
    assert fitted['mean']==before

def test_category_recovery_uses_identified_activity_reference():
    from experiments.information_seeking.recovery import model_columns
    assert 0 not in model_columns('category')
    assert 0 not in model_columns('category_voi')
