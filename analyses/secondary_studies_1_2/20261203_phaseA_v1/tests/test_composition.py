import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import composition as C

def test_pooled_increments_are_not_absolute_task_utilities():
 delta=np.array([[1.,-2.],[3.,-4.]]);cov=np.eye(4);a=np.array([1.,-1.])
 result=C.gls(delta,cov,a,'pooled',1,1)
 assert np.allclose(result['increments'],[[2,-3],[2,-3]])

def test_gls_transfer_is_exact_for_known_affine_map():
 a=np.array([-2.,-1.,1.,2.]);delta=np.tile(.2+.7*a,(3,1));cov=np.eye(12)
 result=C.gls(delta,cov,a,'transfer',1,1)
 assert np.allclose(result['increments'],delta,atol=1e-10)
 assert result['coefficients'][:2]==pytest.approx([.2,.7])

def test_partial_pooling_limits_and_zero_sum_context():
 delta=np.array([[1.,-2.],[3.,-4.],[2.,-1.]]);cov=np.eye(6)
 small=C.gls(delta,cov,np.array([1.,-1.]),'partial',1,1e-5)
 large=C.gls(delta,cov,np.array([1.,-1.]),'partial',1,1e8)
 assert np.max(abs(np.array(small['increments'])-delta))<1e-4
 assert np.max(abs(np.array(large['increments'])-delta.mean(0)))<1e-6

def test_context_marginal_and_extra_triple_contrasts():
 values={():0.,('a',):1.,('b',):2.,('c',):3.,('a','b'):2.,('a','c'):5.,('b','c'):4.,('a','b','c'):7.}
 x=C.contrasts(values,['a','b','c'])
 assert x['pairs']==pytest.approx([-1,1,-1]);assert x['extra_triple']==pytest.approx(2)
