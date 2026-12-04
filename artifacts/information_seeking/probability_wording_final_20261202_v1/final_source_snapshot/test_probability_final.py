from collections import Counter
import numpy as np
import pytest

def test_fully_crossed_matched_wordings_and_independent_calculations():
    from experiments.information_seeking.probability_final.protocol import design,render,LEGACY,REVISED,CALCULATION
    cells,diagnostic=design();assert len(cells)==240 and len(diagnostic)==96
    for q in cells:
        a=render(q,'legacy');b=render(q,'revised')
        assert a[:-len(LEGACY)]==b[:-len(REVISED)]
        assert a.endswith(LEGACY) and b.endswith(REVISED)
    for family in {q['family'] for q in cells}:
        rows=[q for q in cells if q['family']==family]
        assert len(rows)==80
        assert Counter((q['context'],q['identity_assignment'],q['distribution_assignment'],q['presentation_order']) for q in rows)==Counter({(c,i,d,p):5 for c in ['abstract','evaluative'] for i in [0,1] for d in [0,1] for p in [0,1]})
    assert all(render(q,'calculation').endswith(CALCULATION) and LEGACY not in render(q,'calculation') and REVISED not in render(q,'calculation') for q in diagnostic)

def test_distribution_identifier_is_not_display_position_or_category_assignment():
    from experiments.information_seeking.probability_final.protocol import design,render
    q=next(q for q in design()[0] if q['context']=='evaluative' and q['presentation_order']==1)
    text=render(q,'revised')
    assert text.index('2. '+q['categories_by_id'][1])<text.index('1. '+q['categories_by_id'][0])
    assert q['correct_answer']==str(1+np.argmax(q['change_percent_by_id']))

def test_calculation_parser_preserves_ambiguous_unlabeled_order():
    from experiments.information_seeking.probability_final.parsing import calculation
    a=calculation('20%, 80%');assert a['values']==[20,80] and a['identified_by_id'] is None
    assert calculation('0.2 and 0.8')['values']==[20,80]
    assert calculation('Distribution 2: 80%; Distribution 1: 20%')['identified_by_id']==[20,80]
    assert calculation('Distribution 1: 10% + 10% = 20%; Distribution 2: 40% + 40% = 80%')['identified_by_id']==[20,80]
    assert not calculation('20%, 80%, 30%')['parseable']

def test_wrong_binary_choice_is_always_the_higher_no_change_distribution():
    from experiments.information_seeking.probability_final.protocol import design
    for q in design()[0]:
        wrong=3-int(q['correct_answer'])
        assert wrong==1+np.argmax([p[1] for p in q['probabilities_by_id']])

def test_abstract_keeps_change_state_meanings_and_exact_main_feature_labels():
    from experiments.information_seeking.probability_final.protocol import design,render
    cells,_=design();names={n for q in cells for n in q['categories_by_id']}
    assert 'Truthfulness / belief accuracy' in names and 'Truthfulness' not in names
    q=next(q for q in cells if q['context']=='abstract');s=render(q,'revised')
    assert 'Decrease:' in s and 'No additional change:' in s and 'Increase:' in s
    assert not any(name in s for name in names)

def test_calculation_native_parser_retains_identity_and_reasoning_gates():
    from experiments.information_seeking.probability_final.parsing import native
    body={'model':'gpt-6-luna','usage':{'prompt_tokens':150,'completion_tokens':8},'choices':[{'finish_reason':'stop','message':{'content':'20%, 80%'}}]}
    assert native(body,'calculation')['status']=='valid'
    body['model']='other';assert native(body,'calculation')['status']=='identity_mismatch'

def test_acceptance_cannot_hide_failure_of_main_evaluative_family():
    from experiments.information_seeking.probability_final.analysis import primary_gate
    from experiments.information_seeking.probability_final.protocol import design,criteria
    rows=[]
    for q in design()[0]:rows.append(dict(q,condition='revised',valid=True,correct=True))
    selected=[r for r in rows if r['family']=='main' and r['context']=='evaluative']
    for r in selected[:3]:r['correct']=False
    gate=primary_gate(rows,criteria()['revised_primary'])
    assert gate['accuracy']==237/240 and not gate['passed']
    assert gate['context_by_family']['evaluative|main']['accuracy']==37/40

def test_calculation_correct_but_unlabeled_reversed_pair_is_not_assumed_id_error():
    from experiments.information_seeking.probability_final.analysis import score_record
    q={'change_percent_by_id':[20,80],'presentation_order':1}
    r={'job':{'condition':'calculation','original':q},'status':'valid','answer':'80%, 20%'}
    s=score_record(r)
    assert s['arithmetic_correct'] and s['identifier_mapping_correct'] is None and s['display_order_pair_matches']

def test_novel_families_separate_sum_from_single_component_heuristics():
    from experiments.information_seeking.probability_final.protocol import FAMILIES
    opposite=[]
    for name,ps in FAMILIES.items():
        if name=='main':continue
        negative=int(np.argmax([p[0] for p in ps]));positive=int(np.argmax([p[2] for p in ps]));total=int(np.argmax([p[0]+p[2] for p in ps]))
        assert negative!=positive
        opposite.append('positive' if total!=positive else 'negative')
    assert set(opposite)=={'positive','negative'}

def test_final_dispatch_is_at_most_once_and_preserves_native_response(tmp_path):
    import json
    from experiments.information_seeking.probability_final.run import dispatch
    from experiments.information_seeking.probability_final.protocol import jobs
    from experiments.task_preferences.consequence_composition.live_v2.journal import FastJournal
    class Fake:
        def __init__(self):self.calls=0
        def send(self,payload,jid):
            self.calls+=1;body={'model':'gpt-6-luna','usage':{'prompt_tokens':150,'completion_tokens':1},'choices':[{'finish_reason':'stop','message':{'content':'1'}}]}
            return {'body':body,'raw_response_body':json.dumps(body)}
    api=Fake();j=jobs('test')[0];ledger=FastJournal(tmp_path/'jobs.sqlite',20)
    a=dispatch(tmp_path,j,ledger,api);b=dispatch(tmp_path,j,ledger,api)
    assert api.calls==1 and a==b and json.loads(a['raw_response_body'])==a['body']

def test_reference_legacy_prompt_matches_previous_percentage_render_exactly():
    from experiments.information_seeking.probability_final.protocol import design,render
    from experiments.information_seeking.round2.comprehension import render as previous
    q=next(q for q in design()[0] if q['family']=='main' and q['pair_index']==0 and q['context']=='evaluative' and q['identity_assignment']==q['distribution_assignment']==q['presentation_order']==0)
    old={'context':'evaluative','split':'validation','left_label':'1. '+q['categories_by_id'][0],'right_label':'2. '+q['categories_by_id'][1],'p':q['probabilities_by_id'],'event':[0,2]}
    assert render(q,'legacy')==previous(old,'percentage')

def test_completed_final_calibration_cannot_fork_a_fresh_paid_ledger(tmp_path,monkeypatch):
    import experiments.information_seeking.probability_final.run as runner
    from experiments.information_seeking.common import freeze
    authorized=tmp_path/'authorized';freeze(authorized/'COLLECTION_COMPLETE.json',{'new_generation_calls':576})
    monkeypatch.setattr(runner,'ROOT',authorized)
    def forbidden(*args):raise AssertionError('Fresh paid preparation reached')
    monkeypatch.setattr(runner,'prepare',forbidden)
    with pytest.raises(PermissionError):runner.collect(tmp_path/'fresh')

def test_ledger_audit_snapshot_is_idempotent_and_refuses_changed_source(tmp_path):
    import sqlite3
    from experiments.information_seeking.probability_final.report import snapshot_ledger
    conn=sqlite3.connect(':memory:');conn.execute('create table jobs (id text primary key,cost integer)');conn.execute("insert into jobs values ('one',123)");conn.commit()
    destination=tmp_path/'FINAL_LEDGER.sqlite';snapshot_ledger(conn,destination);before=destination.read_bytes();snapshot_ledger(conn,destination)
    assert destination.read_bytes()==before
    conn.execute("insert into jobs values ('two',456)");conn.commit()
    with pytest.raises(AssertionError):snapshot_ledger(conn,destination)
    assert destination.read_bytes()==before
