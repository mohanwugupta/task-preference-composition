from experiments.information_seeking.round2.independence_audit import mathematical_key,independent_question_ids

def test_mathematical_independence_ignores_split_names_labels_and_distribution_order():
    dev={'p':[[10,80,10],[40,20,40]],'event':[0,2],'family':'development_0','context':'abstract'}
    held={'p':[[40,20,40],[10,80,10]],'event':[2,0],'family':'validation_0','context':'evaluative'}
    assert mathematical_key(dev)==mathematical_key(held)
    held['event']=[0]
    assert mathematical_key(dev)!=mathematical_key(held)

def test_fresh_family_identifier_cannot_hide_reused_numeric_question():
    dev=[{'p':[[10,80,10],[40,20,40]],'event':[0,2]}]
    held=[{'question_id':'reused','p':[[40,20,40],[10,80,10]],'event':[0,2]}, {'question_id':'novel','p':[[9,82,9],[39,22,39]],'event':[0,2]}]
    assert independent_question_ids(dev,held)=={'novel'}
