import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import selection as S

def test_one_se_prefers_simpler_inside_band():
 configs=[dict(alpha=.01,mode='base_specific',tau=1),dict(alpha=10,mode='shared',tau=1),dict(alpha=100,mode='none',tau=1)]
 # Large complex fold variability permits shared, but none is outside the band.
 loss=np.array([[.1,.3,.2],[.25,.25,.25],[.5,.5,.5]])
 selected=S.select(configs,loss,np.ones_like(loss))
 assert selected['configuration']['mode']=='shared'

def test_positive_crossfit_sensitivity_recovers_known_calibration():
 x=np.tile(np.array([-2,-1,0,1,2]),2);offset=np.zeros(10);n=np.ones(10)*10000;w=n/(1+np.exp(-.4*x))
 fit=S.calibrate(x,offset,n,w)
 assert fit['lambda']==pytest.approx(.4,abs=1e-5)
 assert fit['lambda']>0
