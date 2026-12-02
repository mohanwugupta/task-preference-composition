import numpy as np
from ..tables import bootstrap_interval

def test_bootstrap_increment_uses_named_joint_draws_not_independent_intervals():
    b=dict(parameters=['base','task','position'],draws=[[0.,1.,0.],[10.,11.,0.],[20.,21.,0.]])
    assert np.allclose(bootstrap_interval(b,'task','base'),[1.,1.])
    reordered=dict(parameters=['task','position','base'],draws=[[1.,0.,0.],[11.,0.,10.],[21.,0.,20.]])
    assert np.allclose(bootstrap_interval(reordered,'task','base'),[1.,1.])
