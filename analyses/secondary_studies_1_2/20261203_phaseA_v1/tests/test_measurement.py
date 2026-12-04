import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import measurement as M

def toy():
 nodes=['a','b','c','d'];base=['A','A','B','B'];rows=[]
 for k,(i,j,w) in enumerate([('a','b',7),('a','c',8),('a','d',9),('b','c',6),('b','d',8),('c','d',7)]):
  for z in [1,-1]:rows.append(dict(i=i,j=j,z=z,wins=w+(z==1),n=12,edge_stage_id='B'+str(k),role='train'))
 return M.Dataset(nodes,base,rows,anchor='a')

def test_all_order_gradients_and_gauge():
 d=toy();rng=np.random.default_rng(7)
 for mode in ['none','shared','base_specific','partial_pool']:
  obj=M.Objective(d,alpha=.1,mode=mode,tau=2)
  x=rng.normal(size=obj.size);f,g=obj(x)
  numeric=approx_derivative(lambda z:obj(z)[0],x,method='3-point').ravel()
  assert np.allclose(g,numeric,atol=1e-7,rtol=1e-6)
  u,b=obj.unpack(x);assert u[0]==0
  assert np.isfinite(f)

def test_position_between_bases_and_reverse_canonical_probability():
 d=toy();o=M.Objective(d,.1,'base_specific',1);x=np.zeros(o.size);x[-2:]=[.4,-.2];u,b=o.unpack(x)
 q=M.predict(d,dict(utilities=u.tolist(),base_position=dict(zip(d.base_names,b))),d.rows)
 assert q[0]==pytest.approx(1/(1+np.exp(-.4)))
 assert q[2]==pytest.approx(1/(1+np.exp(-.1)))
 assert q[3]==pytest.approx(1/(1+np.exp(.1)))

def test_fit_matches_independent_objective_and_rejects_leaks():
 d=toy();fit=M.fit(d,.1,'shared',1);o=M.Objective(d,.1,'shared',1)
 assert fit['converged'];assert fit['utilities'][0]==0
 assert o(np.array(fit['theta']))[0]==pytest.approx(fit['objective'])
 with pytest.raises(ValueError):M.Dataset(d.nodes,d.base_labels,[dict(d.rows[0],role='heldout')],anchor='a')
 with pytest.raises(ValueError):M.Dataset(['a','b','c','d'],d.base_labels,d.rows[:2],anchor='a')

def test_shared_original_penalty_convention_at_saved_parameters():
 d=toy();o=M.Objective(d,.01,'shared',1);x=np.array([.2,.3,-.4,.12]);u,b=o.unpack(x);eta=u[d.i]-u[d.j]+d.z*.12
 expected=(d.n*np.logaddexp(0,eta)-d.w*eta).sum()+.005*(((u-u.mean())**2).sum()+.12**2)
 assert o(x)[0]==pytest.approx(expected)

def test_scores_weight_responses_and_ties():
 rows=[dict(n=10,wins=8),dict(n=2,wins=0)];q=np.array([.7,.5]);m=M.metrics(rows,q)
 assert m['accuracy']==pytest.approx(9/12)
 assert m['logloss']==pytest.approx(-(8*np.log(.7)+2*np.log(.3)+2*np.log(.5))/12)
 with pytest.raises(ValueError):M.metrics(rows,np.array([1.1,.5]))
