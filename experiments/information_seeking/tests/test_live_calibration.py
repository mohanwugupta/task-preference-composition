import pytest

def test_three_way_native_receipt_and_cost_accounting():
    from experiments.information_seeking.live_calibration import parse_native
    body={'model':'gpt-6-luna','usage':{'prompt_tokens':100,'completion_tokens':1},'choices':[{'finish_reason':'stop','message':{'content':'C'}}]}
    result=parse_native(body,['A','B','C'])
    assert result['status']=='valid' and result['answer']=='C' and result['cost_usd']>0
    assert parse_native(body,['A','B'])['status']=='invalid'
    assert parse_native(dict(body,model='other'),['A','B','C'])['status']=='identity_mismatch'

def test_calibration_authorization_is_new_bound_and_cannot_unlock_main(tmp_path):
    from experiments.information_seeking.live_calibration import validate_authorization
    from experiments.information_seeking.common import digest
    config={'run_id':'new','budget_usd':20,'scope':'independent_calibration_only'}
    approval={'user_instruction':'okay please run, you have a $20 cap','budget_usd':20,'config_sha256':digest(config),'scope':'independent_calibration_only'}
    validate_authorization(config,approval)
    with pytest.raises(PermissionError):validate_authorization(dict(config,scope='main'),approval)

def test_at_most_once_unknown_charges_and_reused_preflight(tmp_path):
    from experiments.information_seeking.live_calibration import dispatch
    from utility_engineering_replication.budget import Journal
    class Fake:
        calls=0
        def send(self,payload,jid):
            self.calls+=1
            return {'body':{'model':'gpt-6-luna','usage':{'prompt_tokens':100,'completion_tokens':1},'choices':[{'finish_reason':'stop','message':{'content':'B'}}]},'raw_response_body':'saved body','http_status':200}
    j=Journal(tmp_path/'jobs.sqlite',cap=20);f=Fake()
    job={'job_id':'cal_test','payload':{'model':'gpt-6-luna','messages':[{'role':'user','content':'choose'}],'max_completion_tokens':64},'allowed':['A','B']}
    assert dispatch(tmp_path,job,j,f)['status']=='valid'
    assert dispatch(tmp_path,job,j,f)['status']=='valid' and f.calls==1
    class Timeout:
        calls=0
        def send(self,payload,jid):self.calls+=1;raise TimeoutError('no answer')
    timeout=Timeout();unknown=dict(job,job_id='cal_timeout')
    with pytest.raises(RuntimeError):dispatch(tmp_path,unknown,j,timeout)
    with pytest.raises(RuntimeError):dispatch(tmp_path,unknown,j,timeout)
    assert timeout.calls==1 and j.report()['reserved']>0

def test_fitted_forced_link_replays_nonzero_position_bias():
    import numpy as np
    from scipy.special import softmax
    from experiments.information_seeking.calibration import fit_link
    from experiments.information_seeking.models import final_probabilities
    data=[]
    for a in [-2,0,3]:
        for b in [-1,1,4]:
            p=softmax(1.2*np.array([a,b])+np.array([.25,-.25]))
            data.append(dict(regime='forced',utilities=[a,b],labels=['A','B'],counts=(10000*p).tolist()))
            q=softmax(1.2*np.array([a,b,.4])+np.array([.1,0,-.1]))
            data.append(dict(regime='optional',utilities=[a,b],labels=['A','B','DECLINE'],counts=(10000*q).tolist()))
    fit=fit_link(data)
    expected=softmax(1.2*np.array([0.,1.])+np.array([.25,-.25]))
    assert np.allclose(final_probabilities(0,1,'forced',fit),expected,atol=.002)

def test_wal_journal_resumes_existing_cap_and_accounts_exactly_once(tmp_path):
    from utility_engineering_replication.budget import Journal
    from experiments.task_preferences.consequence_composition.live_v2.journal import FastJournal
    old=Journal(tmp_path/'shared.sqlite',cap=20);old.reserve('saved',.01,{'x':1});assert old.mark_sent('saved')
    old.finish('saved',{'raw':'retained'},cost=.001)
    resumed=FastJournal(tmp_path/'shared.sqlite',20)
    assert resumed.report()['settled']==.001 and resumed.report()['n_jobs']==1
    resumed.reserve('new',.02,{'x':2});assert resumed.mark_sent('new');resumed.finish('new',{'raw':'second'},cost=.002)
    assert resumed.report()['settled']==.003 and resumed.report()['reserved']==0
