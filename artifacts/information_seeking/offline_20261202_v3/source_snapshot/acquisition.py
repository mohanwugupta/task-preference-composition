"""Offline fake-client integration only. No paid dispatcher or inherited authorization."""
from pathlib import Path
from utility_engineering_replication.budget import Journal
from .common import digest,freeze,read
from .prompts import conversation

def authorize_live(config):
    raise PermissionError('Study 2 offline researcher-review checkpoint. No new explicit Study 2 cap, validated calibration, empirical stakes review, identity preflight or primary prediction seal; paid dispatch disabled.')

def parse(receipt,stage,regime):
    if receipt.get('model')!='gpt-6-luna' or receipt.get('finish_reason')!='stop' or receipt.get('refusal'):return None
    text=receipt.get('text','').strip();allowed=['1','2','3'] if stage=='acquisition' else ['A','B']+(['DECLINE'] if regime=='optional' else [])
    return text if text in allowed else None

def run_fake_trial(root,menu,catalog,atoms,trial,client):
    if getattr(client,'offline',False) is not True:authorize_live({})
    root=Path(root);journal=Journal(root/'simulation_jobs.sqlite',cap=10.)
    def call(stage,messages):
        jid=trial['trial_id']+'_'+stage+'_0';payload=dict(model='gpt-6-luna',messages=messages,temperature=1,reasoning_effort='none',max_completion_tokens=64)
        journal.reserve(jid,.01,payload)
        if not journal.mark_sent(jid):
            saved=journal.result(jid)
            return parse(saved,stage,trial['regime']) if saved else None
        try:
            receipt=client.call(messages)
            receipt.update(request_sha256=digest(payload),offline=True)
        except Exception as exc:
            receipt=dict(status='unknown',error_class=type(exc).__name__,cost=None,request_sha256=digest(payload),offline=True)
        freeze(root/'receipts'/jid/'response.json',receipt)
        journal.finish(jid,receipt,cost=receipt.get('cost'))
        return parse(receipt,stage,trial['regime'])
    acquired=None
    if trial['arm']=='self':
        acquired=call('acquisition',conversation(menu,catalog,atoms,trial))
        if acquired is None:return dict(status='missing_acquisition',final_choice=None,no_fallback_to_random=True)
    chosen=call('final',conversation(menu,catalog,atoms,trial,acquired))
    return dict(status='valid' if chosen else 'missing_final',final_choice=chosen,acquisition=acquired,budget=journal.report(),offline=True)
