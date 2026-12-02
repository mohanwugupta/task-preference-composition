import numpy as np
from ..feature_cache import feature_rows

def test_raw_features_keep_duplicates_and_grounded_only_uses_valid_evidence():
    tasks=[{'id':'a','text':'Exact full task A.'},{'id':'b','text':'Exact full task B.'}]
    records=[{'job':{'task_id':'a','arm':'C8x2'},'features':[dict(feature_id='f1',proposition='One property.'),dict(feature_id='f2',proposition='One property.')]}]
    annotations={'f1':dict(support='entailed',conservative_cluster='same',validation_flags=[],evidence='Exact full task A.'),'f2':dict(support='entailed',conservative_cluster='same',validation_flags=['nonverbatim_review_evidence'])}
    raw=feature_rows(tasks,records,annotations,'C8x2',False)
    assert len(raw[0]['rows'])==2 and raw[0]['duplicate_count']==1
    assert raw[1]['fallback'] and raw[1]['rows'][0]['proposition']==tasks[1]['text']
    grounded=feature_rows(tasks,records,annotations,'C8x2',True)
    assert len(grounded[0]['rows'])==1 and grounded[0]['raw_count']==2

def test_grounded_requires_nonempty_verbatim_review_evidence():
    tasks=[{'id':'a','text':'Exact task.'}]
    records=[{'job':{'task_id':'a','arm':'C8x2'},'features':[dict(feature_id='f',proposition='Property.')]}]
    annotations={'f':dict(support='entailed',conservative_cluster='one',validation_flags=[],evidence='')}
    row=feature_rows(tasks,records,annotations,'C8x2',True)[0]
    assert row['fallback'] and row['rows'][0]['proposition']=='Exact task.'
