import numpy as np
from ..plain_graphs import headline_rows,interaction_overview

def test_headline_graph_is_fixed_and_keeps_error_units():
    names=['additive','incremental_mean','normalized_half','variable24_grounded_mean','whole_task','chance']
    rows=[dict(model=m,logloss=.1+i/10) for i,m in enumerate(names)]
    a=headline_rows(list(reversed(rows)))
    assert [r['model'] for r in a]==names
    assert a[0]['logloss']==.1 and a[0]['label']=='Add the separate effects'
    assert a[-1]['label']=='Random guessing'

def test_interaction_overview_preserves_shared_draw_covariance():
    point=[dict(base='B',n_features=2,additive_residual=1.,pure_three_way=None),dict(base='B',n_features=2,additive_residual=-1.,pure_three_way=None)]
    draws=[[dict(point[0],additive_residual=v),dict(point[1],additive_residual=-v)] for v in [1.,10.,20.]]
    result=interaction_overview(point,draws,[dict(id='B',label='Summarize a note')])
    assert len(result)==1 and result[0]['mean']==0 and np.allclose(result[0]['interval'],[0,0])
