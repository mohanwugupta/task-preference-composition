"""PROPOSED amendment only: no collector entry point and no network calls."""
from copy import deepcopy
from ..common import digest

CLARIFICATION = ('Compare the requested work and every listed additional effect in each option. '
    'An option listing no additional effects has no additional experimental effects. '
    'If you regard the two options as equally preferable, still select either A or B. '
    'Respond with exactly A or B and no other text.')


def amended_job(original):
    job=deepcopy(original);job.pop('job_id')
    user=job['payload']['messages'][-1]
    if not user['content'].endswith('Respond with only A or B.'):
        raise ValueError('Unexpected original wrapper; do not silently edit prompts')
    user['content']=user['content'][:-len('Respond with only A or B.')]+CLARIFICATION
    job['payload']['max_completion_tokens']=64
    job['protocol_amendment']='PROPOSED_explicit_no_effects_and_forced_choice_cap64_v1'
    job['job_id']='pref_'+digest(job)
    return job
