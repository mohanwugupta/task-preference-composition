import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.special import softmax
from policy import mixture_objective,model_columns,make_tensor

def test_mixture_objective_against_independent_enumeration_and_gradient():
 rng=np.random.default_rng(91);x=rng.normal(size=(4,5,3,3));b=rng.normal(size=3);counts=rng.integers(1,4,size=(5,3));loss,g=mixture_objective(b,x,counts,1.)
 q=np.array([[np.mean([softmax([x[d,i,k]@b for k in range(3)])[j] for d in range(4)]) for j in range(3)] for i in range(5)]);ref=-np.sum(counts*np.log(q))+.5*b@b
 assert np.isclose(loss,ref);numeric=approx_derivative(lambda v:mixture_objective(v,x,counts,1.)[0],b).ravel();assert np.allclose(g,numeric,atol=1e-7)

def test_category_reference_and_display_order_are_separate():
 menus=[dict(menu_id='m',categories=[dict(category=c,likelihood='rare') for c in ['activity','U','P']])];f=np.zeros((2,1,3,12));f[:,:,1,0]=8;x,layout=make_tensor(f,menus)
 assert x.shape==(2,6,3,20)
 for row,order in enumerate(layout['perms']):
  for position,j in enumerate(order):
   assert x[0,row,position,0]==(j==1)
   assert x[0,row,position,5]==(position==0)
   assert x[0,row,position,7]==(8 if j==1 else 0)
 assert model_columns()['category']==list(range(7))
