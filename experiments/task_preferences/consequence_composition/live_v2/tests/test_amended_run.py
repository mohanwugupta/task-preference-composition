import json, sqlite3
from pathlib import Path
from ..journal import FastJournal
from ..collector import aggregate
from ..amended_run import representative_preflight

def test_shared_journal_resolves_symlink_and_enforces_one_cap(tmp_path):
    a=tmp_path/'a.sqlite';j=FastJournal(a,30);b=tmp_path/'b.sqlite';b.symlink_to(a)
    k=FastJournal(b,30)
    assert k.path==a.resolve()
    j.reserve('one',20,{});k.reserve('two',9,{})
    import pytest
    with pytest.raises(Exception):k.reserve('three',2,{})

def test_aggregate_filters_old_attempts_with_same_stage_and_edge(tmp_path):
    j=FastJournal(tmp_path/'jobs.sqlite',30)
    (tmp_path/'config.json').write_text(json.dumps({'measurement_run_id_filter':'new'}))
    for run,choice in [('old','b'),('new','a')]:
        job=dict(run_id=run,stage='B',role='train',i='a',j='b',orientation=1,edge_stage_id='e')
        j.reserve(run,.01,job);j.mark_sent(run);j.finish(run,dict(status='valid',choice=choice),cost=.001)
    rows=aggregate(tmp_path,'B','train')
    assert len(rows)==1 and rows[0]['wins']==rows[0]['n']==rows[0]['attempts']==1

def test_preflight_uses_whole_planned_edges_and_all_bases():
    edges=[dict(stage='B',role='train',edge_stage_id=str(i),i='b'+str(i%6),j='s'+str(i),edge_class=typ,base='B'+str(i%6)) for i,typ in enumerate(['baseline_bridge']*15+['singleton_anchor']*432+['singleton_cycle']*432)]
    selected=representative_preflight(edges)
    assert len(selected)>=10 and len(selected)==len(set(selected))
    chosen=[e for e in edges if e['edge_stage_id'] in selected]
    assert {'baseline_bridge','singleton_anchor','singleton_cycle'} <= {e['edge_class'] for e in chosen}
