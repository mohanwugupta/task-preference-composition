import numpy as np
import pytest
from ..predictions import transfer_fit

def test_outcome_transfer_calibration_uses_only_singleton_increments():
    x=np.array([-2.,-1.,1.,2.]); y=3+2*x
    model=transfer_fit(x,y)
    assert np.allclose(model['intercept']+model['slope']*x,y)
    with pytest.raises(ValueError):transfer_fit(x,np.r_[y,0.])
