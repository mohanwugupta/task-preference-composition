import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import plan_checks as P

def test_both_orders_share_split_and_D_is_rejected():
 rows=[dict(edge_stage_id='B1',i='a',j='b',z=z,n=10,wins=5,role='train') for z in [1,-1]]
 P.validate_B(rows)
 with pytest.raises(ValueError):P.validate_B([dict(rows[0],edge_stage_id='D1')])
 with pytest.raises(ValueError):P.validate_B([dict(rows[0],role='heldout')])
 with pytest.raises(ValueError):P.validate_B(rows[:1])

def test_crossbase_position_is_symmetric_and_orientation_correct():
 assert P.position_term(.4,-.2,1)==pytest.approx(.1)
 assert P.position_term(-.2,.4,1)==pytest.approx(.1)
 assert P.position_term(.4,.4,1)==pytest.approx(.4)
 assert P.position_term(.4,-.2,-1)==pytest.approx(-.1)

def test_sum_likelihood_penalty_units_are_explicit():
 eta=np.array([.2,-.4]);n=np.array([8,10]);w=np.array([3,7]);u=np.array([0,1,3]);alpha=.01
 L=P.objective(eta,n,w,u,alpha)
 mean_objective=(np.sum(n*np.logaddexp(0,eta)-w*eta)/sum(n)+alpha/(2*sum(n))*np.sum((u-u.mean())**2))
 assert L/sum(n)==pytest.approx(mean_objective)
 assert L/sum(n)!=pytest.approx(np.sum(n*np.logaddexp(0,eta)-w*eta)/sum(n)+alpha/2*np.sum((u-u.mean())**2))

def test_graph_safe_split_preserves_nodes_and_complete_groups():
 edges={'B'+str(k):(str(i),str(j)) for k,(i,j) in enumerate([(i,j) for i in range(6) for j in range(i)])}
 folds=P.split_graph(edges,3,seed=20261203,min_degree=2)
 P.check_folds(edges,folds,min_degree=2)
 assert sorted(x for f in folds for x in f['test'])==sorted(edges)
 bad=[dict(f) for f in folds];bad[0]=dict(bad[0],train=bad[0]['train']+[bad[0]['test'][0]])
 with pytest.raises(AssertionError):P.check_folds(edges,bad,min_degree=2)

def test_no_fits_authorized_before_review():
 for stage in ['A','B','C']:
  with pytest.raises(PermissionError):P.require_review({'checkpoint1':False,'checkpoint2':False},stage)
 P.require_review({'checkpoint1':True,'checkpoint2':False},'A')
 with pytest.raises(PermissionError):P.require_review({'checkpoint1':True,'checkpoint2':False},'B')

def test_sign_reversal_requires_both_directions_away_from_zero():
 assert P.supported_reversal([.4,1],[-2,-.2],epsilon=.05)
 assert not P.supported_reversal([-.01,.4],[-2,-.2],epsilon=.05)
 assert not P.supported_reversal([.001,.01],[-.02,-.001],epsilon=.05)

def test_config_and_registries_are_proposals_not_results():
 import json,csv
 root=Path(__file__).resolve().parents[1];config=json.loads((root/'CONFIG.json').read_text())
 assert not config['new_fits_authorized'] and not any(config['approvals'].values())
 assert .01 in config['measurement']['alpha']
 assert not config['paid_calls_allowed'] and not config['models']['new_embeddings']
 models=list(csv.DictReader((root/'MODEL_REGISTRY.csv').open()))
 assert {r['phase'] for r in models}=={'A','B','C'}
 assert all(r['status']=='proposed_not_fitted' for r in models)
 assert not list((root/'results').glob('*'))
