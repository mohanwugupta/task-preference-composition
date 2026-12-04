import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from choice import state_evaluations,choice_probabilities

def test_eu_and_revealed_only_neutral_interventions():
 # Additive tensor,matched neutral is state1;one revealed consequence.
 v=np.array([[[[a+x+y for y in [-5,0,2]] for x in [-2,0,4]] for a in [0,1,3]]],float);p=np.array([[1/3]*3,[.1,.8,.1],[.4,.2,.4]])
 u=state_evaluations(v,p,1,2,'EU');assert np.allclose(u,4+4/3+np.dot(p[2],[-5,0,2]))
 r=state_evaluations(v,p,1,2,'revealed_only');assert np.allclose(r,4+4/3)
 assert np.allclose(state_evaluations(v,p,1,2,'worst',0),u)
 assert np.allclose(state_evaluations(v,p,1,2,'power',1),u)
 assert np.allclose(state_evaluations(v,p,1,2,'revelation',0),u)
 assert np.allclose(state_evaluations(v,p,1,2,'reference',1),u)

def test_tie_link_position_default_and_optional_decline():
 links=[dict(lambda_forced=1.,lambda_optional=1.,decline=0.,position_forced=.4,position_optional=.2)]
 q=choice_probabilities(np.array([0.]),np.array([0.]),links,False);assert np.allclose(q[0,0],1/(1+np.exp(-.4)))
 q0=choice_probabilities(np.array([0.]),np.array([0.]),links,False,zero_position=True);assert np.allclose(q0,[[.5,.5]])
 qo=choice_probabilities(np.array([0.]),np.array([0.]),links,True);assert qo.shape==(1,3) and np.allclose(qo.sum(1),1)

def test_reference_intervention_does_not_mutate_shared_utility_tensor():
 v=np.arange(27,dtype=float).reshape(1,3,3,3)-15;original=v.copy();p=np.full((3,3),1/3)
 state_evaluations(v,p,1,0,'reference',1.7)
 assert np.array_equal(v,original)

def test_tie_mixture_analytic_gradient_matches_finite_differences():
 from choice import tie_loss_gradient
 from scipy.optimize._numdiff import approx_derivative
 from scipy.special import softmax
 rng=np.random.default_rng(14);base=softmax(rng.normal(size=(4,7,3)),axis=2);concentration=rng.uniform(size=(4,7));y=rng.integers(0,4,size=(7,3));t=np.array([.4,.6]);value,g=tie_loss_gradient(t,base,concentration,y);numeric=approx_derivative(lambda v:tie_loss_gradient(v,base,concentration,y)[0],t).ravel();assert np.allclose(g,numeric,atol=1e-7)
