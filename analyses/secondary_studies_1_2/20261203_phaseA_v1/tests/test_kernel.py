import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import kernel_predictions

def test_normalized_kernel_is_bounded_and_log_stable():
 distance=np.array([[1000.,1001.,1002.],[0.,1.,2.]])
 q,diag=kernel_predictions(distance,np.array([-3.,2.,8.]),h=.025,k='all')
 assert np.isfinite(q).all();assert ((q>=-3)&(q<=8)).all()
 assert q[0]==pytest.approx(-3.)
 assert diag['effective_neighbors'][0]==pytest.approx(1.)

def test_nearest_neighbor_tie_order_and_no_outcome_input():
 q,_=kernel_predictions(np.array([[.2,.2,.4]]),np.array([1.,2.,5.]),h=.1,k=1)
 assert q==pytest.approx([1.])
