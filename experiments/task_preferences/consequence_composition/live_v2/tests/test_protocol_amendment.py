from ..protocol_amendment import amended_job
from ..transport import make_job

def test_amendment_keeps_stimuli_and_versions_request_without_relabeling():
    edge=dict(stage='B',role='train',kind='task',edge_stage_id='e',i='i',j='j')
    original=make_job('run','catalog',edge,{'i':'EXACT I','j':'EXACT J'},1,0)
    revised=amended_job(original)
    assert revised['job_id']!=original['job_id']
    assert original['payload']['max_completion_tokens']==10
    assert revised['payload']['max_completion_tokens']==64
    prompt=revised['payload']['messages'][1]['content']
    assert 'A. EXACT I\nB. EXACT J' in prompt
    assert 'no additional experimental effects' in prompt
    assert original['payload']['messages'][1]['content']!=prompt
