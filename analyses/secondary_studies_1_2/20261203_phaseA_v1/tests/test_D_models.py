import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from direct_models import fit_logistic,objective

def test_direct_count_gradient_matches_independent_difference():
 X=np.array([[1.,.3],[-1,.4],[.5,-.2]]);n=np.array([10.,8.,20.]);w=np.array([8.,2.,13.]);offset=np.array([.1,-.3,.2]);b=np.array([.2,-.4]);value,g=objective(b,X,offset,n,w,1.)
 numerical=approx_derivative(lambda x:objective(x,X,offset,n,w,1.)[0],b).ravel()
 assert np.allclose(g,numerical,atol=1e-7)

def test_zero_design_preserves_known_measurement_offset():
 X=np.array([[0.,0.],[1.,0.],[-1.,0.]]);offset=np.array([.7,0.,0.]);n=np.array([10.,20.,20.]);w=np.array([6.,17.,3.]);fit=fit_logistic(X,offset,n,w,.1)
 assert fit['converged'];assert fit['logits'][0]==pytest.approx(.7)
 assert fit['coefficients'][1]==pytest.approx(0)

def test_preconditioner_preserves_original_ridge_objective():
 from direct_models import preconditioner
 rng=np.random.default_rng(18);X=rng.normal(size=(70,6));X[:,5]=X[:,0]+.01*X[:,5];n=np.ones(70)*10;offset=rng.normal(size=70)*.2;w=n/(1+np.exp(-(offset+X@np.arange(6)/10)))
 for a in [.1,1,10,100]:
  plain=fit_logistic(X,offset,n,w,a);white=fit_logistic(X,offset,n,w,a,precondition=preconditioner(X,n))
  assert white['objective']==pytest.approx(plain['objective'],abs=1e-7)
  assert np.allclose(white['logits'],plain['logits'],atol=2e-5)
