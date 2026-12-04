import sys,itertools
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pure_pair import pure_features

def test_pair_only_contract_has_exactly_zero_extra_triple():
 states=list(itertools.product([0,1],repeat=3));pair=np.array([[a*b,a*c,b*c] for a,b,c in states]);s=np.array([a-2*b+3*c for a,b,c in states]);rep=dict(pair=pair,s=s,base=np.ones(8)*5,known=np.array([sum(x)<=1 for x in states]))
 X,offset,meta,_,_=pure_features(rep,list(range(8)),'pair_pure');u=offset+X@np.array([.5,-.7,.2]);lookup={x:k for k,x in enumerate(states)}
 v=lambda x:u[lookup[x]]
 extra=v((1,1,1))-v((1,1,0))-v((1,0,1))-v((0,1,1))+v((1,0,0))+v((0,1,0))+v((0,0,1))-v((0,0,0))
 assert extra==pytest.approx(0.,abs=1e-12)
 assert meta['numeric_controls']==False
