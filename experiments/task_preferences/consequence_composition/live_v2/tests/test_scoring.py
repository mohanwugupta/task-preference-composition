import numpy as np
from ..scoring import metrics,calibration,interaction_rows

def test_metrics_weight_responses_not_edges_and_use_actual_valid_counts():
    rows=[dict(n=100,wins=100),dict(n=1,wins=0)]
    result=metrics(rows,[.9,.9]);expected=(-100*np.log(.9)-np.log(.1))/101
    assert abs(result['logloss']-expected)<1e-12
    assert result['valid_responses']==101
    assert sum(r['n'] for r in calibration(rows,[.9,.9]))==101

def test_pure_three_way_is_separate_from_additive_residual():
    import itertools
    tasks=[];u={}
    for n in range(4):
        for sub in itertools.combinations(['a','b','c'],n):
            k=''.join(sub) or 'empty';tasks.append(dict(id=k,base='b',active=[[f,1] for f in sub],n_features=n,triplets=['S']))
            u[k]=n+(.5 if {'a','b'}<=set(sub) else 0)+(2 if n==3 else 0)
    row=next(r for r in interaction_rows(tasks,u) if r['task_id']=='abc')
    assert row['additive_residual']==2.5 and row['pure_three_way']==2

def test_majority_edge_accuracy_is_distinct_from_response_accuracy():
    rows=[dict(i='a',j='b',z=1,n=100,wins=60),dict(i='a',j='c',z=1,n=1,wins=0)]
    result=metrics(rows,[.6,.1])
    assert abs(result['accuracy']-61/101)<1e-12
    assert result['majority_edge_accuracy']==1 and result['logical_edges']==2
