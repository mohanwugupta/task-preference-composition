import copy
import pytest


def case():
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.main_live.protocol import make_job
    from experiments.information_seeking.common import digest
    from experiments.task_preferences.consequence_composition.live_v2.transport import quote
    from utility_engineering_replication.budget import units
    t=next(trials(inventory()[0]));parent=dict(status='valid',answer='2',receipt_sha256='actual_receipt')
    parents={'study2_main_'+t['trial_id']+'_acquisition_0':parent};j=make_job(t,'final','2','actual_receipt')
    r=dict(job_id=j['job_id'],trial_id=t['trial_id'],menu_id=t['menu_id'],regime=t['regime'],arm=t['arm'],stage='final',
        actual_acquisition_response='2',parent_receipt_sha256='actual_receipt',selected_category=j['selected_category'],
        prediction_key=j['prediction_key'],request_sha256=digest(j['payload']),reservation_units=units(quote(j)),
        cost_units=50500000,status='valid',answer='A',raw_answer='A',returned_model_id='gpt-6-luna',
        native_usage=dict(prompt_tokens=500,completion_tokens=1),native_finish_reason='stop',native_refusal=None)
    return r,t,parents


def test_public_replay_rejects_parent_branch_and_cost_tampering():
    from experiments.information_seeking.main_verify import replay_native_record
    r,t,parents=case();assert replay_native_record(r,t,parents)==(50500000,0)
    changed=copy.deepcopy(r);changed['actual_acquisition_response']='3'
    with pytest.raises(AssertionError):replay_native_record(changed,t,parents)
    changed=copy.deepcopy(r);changed['cost_units']+=1
    with pytest.raises(AssertionError):replay_native_record(changed,t,parents)


def test_public_replay_retains_the_full_unknown_reservation():
    from experiments.information_seeking.main_verify import replay_native_record
    r,t,parents=case();r.update(cost_units=None,status='unknown',answer=None)
    assert replay_native_record(r,t,parents)==(0,r['reservation_units'])
