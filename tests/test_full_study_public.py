from collections import Counter
from publication.full_consequence import build,verify,public_graphs

def test_full_inventory_is_preserved_without_feature_screening():
    data=build()
    assert len(data['tasks'])==4164 and len(data['outcomes'])==72 and len(data['memberships'])==4608
    assert Counter(t['n_features'] for t in data['tasks'])=={0:6,1:432,2:1782,3:1944}
    assert len({t['id'] for t in data['tasks']})==4164

def test_public_stimuli_graphs_and_completed_results_reproduce():
    result=verify()
    assert result['status']=='pass' and result['new_API_calls']==0
    assert result['primary_models']==39 and result['outcome_validation_logloss']<.2

def test_explorer_contains_exact_full_inventory_without_private_ancestry():
    import re,json
    from publication.full_consequence import explorer
    html=explorer(build())
    payload=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.S).group(1))
    assert len(payload['tasks'])==4164 and len(payload['outcomes'])==72
    assert payload['tasks'][0]['text']==build()['tasks'][0]['text']
    assert all('original_text' not in t and 'source_ids' not in t for t in payload['tasks'])

def test_completed_composition_scores_reproduce_from_public_aggregates():
    from publication.full_consequence import verify_composition
    result=verify_composition()
    assert result['primary_scores_reproduced']==40
    assert result['valid_responses']==74511
    assert result['logical_pairs']==3726
    assert result['new_API_calls']==0
