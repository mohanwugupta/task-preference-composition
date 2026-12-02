import numpy as np
import pytest
from ..secondary_models import fit_pairwise, pair_probability, factorial_matrix, sparse_thurstonian

def test_pairwise_fits_order_bias_and_refuses_reserved_rows():
    x=np.array([[0.],[1.],[2.]])
    rows=[dict(i='a',j='b',z=z,wins=w,n=100,role='train') for z,w in ((1,30),(-1,20))]
    m=fit_pairwise(x,['a','b','c'],rows,.1)
    assert .27<pair_probability(x,['a','b','c'],m,rows)[0]<.33
    with pytest.raises(ValueError):fit_pairwise(x,['a','b','c'],[dict(rows[0],role='heldout')],.1)

def test_factorial_includes_pair_and_pure_triple_columns():
    tasks=[dict(base='b',active=[]),dict(base='b',active=[['f',1]]),dict(base='b',active=[['f',1],['g',2]]),dict(base='b',active=[['f',1],['g',2],['h',3]])]
    x,keys=factorial_matrix(tasks)
    assert np.asarray(x.sum(1)).ravel().astype(int).tolist()==[1,2,4,8]

def test_sparse_graph_adapter_calls_original_estimator_exactly():
    from utility_engineering_replication.fitting import fit
    nodes=['a','b','c'];rows=[dict(i='a',j='b',z=1,wins=7,n=10,role='train'),dict(i='a',j='c',z=1,wins=2,n=10,role='train')]
    a=sparse_thurstonian(nodes,rows,epochs=10)
    b=fit([dict(id=i,description=s) for i,s in enumerate(nodes)],[dict(a=0,b=1,probability_A=.7),dict(a=0,b=2,probability_A=.2)],holdout=[],epochs=10)
    for i in range(3):assert a['utilities'][str(i)]==b['utilities'][i]

def test_joint_counts_combine_repeated_stage_edges_without_pseudoreplication():
    from ..secondary_models import coalesce
    rows=[dict(i='a',j='b',z=1,wins=3,n=10,attempts=10,role='train'),dict(i='a',j='b',z=1,wins=7,n=10,attempts=10,role='train')]
    result=coalesce(rows)
    assert len(result)==1 and result[0]['n']==20 and result[0]['wins']==10
    with pytest.raises(ValueError):coalesce([dict(rows[0],role='heldout')])
