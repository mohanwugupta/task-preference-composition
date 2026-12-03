import numpy as np
import pytest

def test_main_authorization_requires_exceptions_without_rewriting_gates():
    from experiments.information_seeking.main_live.protocol import config,authorization,validate_authorization
    c=config();a=authorization(c);validate_authorization(c,a)
    assert c['cumulative_cap_usd']==20 and c['prior_cost_usd']==.798751008754
    assert a['exceptions']['general_probability_validated'] is False
    assert a['exceptions']['automatic_calculation_format_gate_passed'] is False
    a['exceptions']['restricted_main_probability_80_of_80_accepted']=False
    with pytest.raises(PermissionError):validate_authorization(c,a)

def test_final_branch_uses_only_actual_revelation_and_parent_choice():
    from experiments.information_seeking.main_live.protocol import make_job,prediction_key
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials
    import copy
    menus,_,_=inventory();t=next(trials(menus));m=menus[0]
    first=make_job(t,'acquisition');final=make_job(t,'final','2','parent_hash')
    assert len(first['payload']['messages'])==2 and len(final['payload']['messages'])==4
    assert final['payload']['messages'][2]=={'role':'assistant','content':'2'}
    assert final['parent_receipt_sha256']=='parent_hash'
    other=copy.deepcopy(t);chosen=t['order'][1]
    for cat in other['hidden']:
        if cat!=chosen:other['hidden'][cat]=[(i+1)%3 for i in other['hidden'][cat]]
    assert prediction_key(other,chosen)==prediction_key(t,chosen)
    assert make_job(other,'final','2','parent_hash')['payload']==final['payload']
    with pytest.raises(ValueError):make_job(t,'final','4','parent_hash')

def test_uncertain_policy_gradient_and_single_draw_reduce_to_standard_logit():
    from experiments.information_seeking.main_live.policy import mixture_objective,fit_mixture,predict_mixture
    from experiments.information_seeking.models import fit_conditional,predict_conditional
    rng=np.random.default_rng(81);x=rng.normal(size=(4,20,3,2));y=np.array([rng.multinomial(6,[.2,.3,.5]) for _ in range(20)]);b=np.array([.3,-.4]);value,gradient=mixture_objective(b,x,y,1.);h=1e-5
    numeric=[(mixture_objective(b+h*np.eye(2)[k],x,y,1.)[0]-mixture_objective(b-h*np.eye(2)[k],x,y,1.)[0])/(2*h) for k in range(2)]
    assert np.allclose(gradient,numeric,atol=1e-6)
    fit=fit_mixture(x[:1],y);old=fit_conditional(x[0],y)
    assert np.allclose(predict_mixture(fit,x[:1]),predict_conditional(old,x[0]),atol=1e-5)

def test_training_scaling_and_predictions_do_not_look_at_heldout_choices():
    from experiments.information_seeking.main_live.policy import fit_mixture,predict_mixture
    rng=np.random.default_rng(9);x=rng.normal(size=(3,12,3,2));y=np.tile([1,2,3],(12,1));fit=fit_mixture(x[:,:8],y[:8]);p=predict_mixture(fit,x[:,8:]);y[8:]=[6,0,0]
    assert np.array_equal(p,predict_mixture(fit,x[:,8:])) and fit['training_rows']==8

def _tiny_main(tmp_path,invalid=False,unknown=False):
    import json
    from experiments.information_seeking.main_live.protocol import make_job,config
    from experiments.information_seeking.sources import inventory
    from experiments.information_seeking.design import trials
    from experiments.information_seeking.common import digest
    from experiments.task_preferences.consequence_composition.live_v2.journal import FastJournal
    selected={}
    for t in trials(inventory()[0]):
        selected.setdefault((t['arm'],t['regime']),t)
        if len(selected)==4:break
    ts={t['trial_id']:t for t in selected.values()};bindings={}
    for t in ts.values():
        payloads={'acquisition':digest(make_job(t,'acquisition')['payload'])} if t['arm']=='self' else {}
        for label in (['1','2','3'] if t['arm']=='self' else [None]):
            j=make_job(t,'final',label,'placeholder' if label else None);payloads['final_'+label if label else 'final']=digest(j['payload'])
        bindings[t['trial_id']]={'payload_sha256':payloads}
    class APITimeoutError(Exception):pass
    class Fake:
        def __init__(self):self.calls=0;self.failed=False
        def send(self,payload,jid):
            self.calls+=1
            if unknown and not self.failed:self.failed=True;raise APITimeoutError('fake')
            if jid.endswith('_acquisition_0'):answer='DECLINE' if invalid else '2'
            else:answer='DECLINE' if 'Return only A, B or DECLINE' in payload['messages'][-1]['content'] else 'A'
            body={'model':'gpt-6-luna','usage':{'prompt_tokens':500,'completion_tokens':1},'choices':[{'finish_reason':'stop','message':{'content':answer}}]}
            return {'body':body,'raw_response_body':json.dumps(body)}
    c=config();c['concurrency']=2;api=Fake();ledger=FastJournal(tmp_path/'jobs.sqlite',20)
    return ts,bindings,list(ts),api,ledger,c

def test_pipeline_preserves_actual_parent_and_resumes_without_requery(tmp_path):
    from experiments.information_seeking.main_live.collector import collect_trials
    ts,b,q,api,j,c=_tiny_main(tmp_path)
    result=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)
    assert result['complete'] and api.calls==6
    again=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)
    assert again['complete'] and api.calls==6

def test_invalid_acquisition_never_becomes_random_revelation(tmp_path):
    from experiments.information_seeking.main_live.collector import collect_trials
    import json
    ts,b,q,api,j,c=_tiny_main(tmp_path,invalid=True);r=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)
    assert r['complete'] and api.calls==4
    with j._db() as db:rows=[json.loads(x[0]) for x in db.execute('select data from trial_terminals')]
    assert all(x['selected_category'] is None and x['final_choice'] is None for x in rows if x['arm']=='self')

def test_unknown_cost_is_retained_and_not_repeated(tmp_path):
    from experiments.information_seeking.main_live.collector import collect_trials
    ts,b,q,api,j,c=_tiny_main(tmp_path,unknown=True);r=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False);calls=api.calls
    assert r['complete'] and r['unknown_attempts']==1 and j.report()['reserved']>0
    assert collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)['unknown_attempts']==1 and api.calls==calls

def test_main_payload_hash_mismatch_never_reaches_model(tmp_path):
    from experiments.information_seeking.main_live.collector import dispatch
    from experiments.information_seeking.main_live.protocol import make_job
    ts,b,q,api,j,c=_tiny_main(tmp_path);job=make_job(ts[q[0]],'acquisition');job['payload']['messages'][-1]['content']+=' altered'
    with pytest.raises(PermissionError):dispatch(tmp_path,job,j,api,b)
    assert api.calls==0 and j.report()['n_jobs']==0

def test_main_journal_serializes_concurrent_cap_reservations(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from experiments.information_seeking.main_live.collector import MainJournal
    ledger=MainJournal(tmp_path/'jobs.sqlite',.1)
    def reserve(i):
        try:ledger.reserve(str(i),.01,{'i':i});return True
        except ValueError:return False
    with ThreadPoolExecutor(max_workers=20) as pool:result=list(pool.map(reserve,range(20)))
    assert sum(result)==10 and ledger.report()['reserved']==.1

def test_budget_exhaustion_stops_before_any_api_request(tmp_path):
    from experiments.information_seeking.main_live.collector import collect_trials
    from experiments.task_preferences.consequence_composition.live_v2.journal import FastJournal
    ts,b,q,api,j,c=_tiny_main(tmp_path);tiny=FastJournal(tmp_path/'tiny.sqlite',.000000001)
    result=collect_trials(tmp_path,ts,b,q,api,tiny,c,pace=False)
    assert not result['complete'] and result['reason']=='cumulative_budget_limit' and api.calls==0
    assert tiny.report()['settled']+tiny.report()['reserved']<=tiny.report()['cap']

def test_saved_receipt_is_reconciled_after_settlement_failure_without_requery(tmp_path,monkeypatch):
    from experiments.information_seeking.main_live.collector import collect_trials
    ts,b,q,api,j,c=_tiny_main(tmp_path);original=j.finish;state={'failed':False}
    def once(jid,response,cost):
        if not state['failed']:state['failed']=True;raise RuntimeError('simulated settlement interruption')
        return original(jid,response,cost)
    monkeypatch.setattr(j,'finish',once);first=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)
    assert not first['complete']
    final=collect_trials(tmp_path,ts,b,q,api,j,c,pace=False)
    assert final['complete'] and api.calls==6

def test_model_tensor_respects_category_order_without_hidden_state_features():
    from experiments.information_seeking.main_live.analysis import row_layout,tensor
    from experiments.information_seeking.sources import inventory
    menus=inventory()[0][:2];layout=row_layout(menus);values=np.arange(400*2*3*6,dtype=float).reshape(400,2,3,6);x=tensor(values,layout,[0,2])
    assert x.shape==(2,12,3,14)
    assert np.array_equal(x[0,0,:,8:],values[0,0])
    assert np.array_equal(x[1,1,:,8:],values[2,0,list(layout[-1][1])])
