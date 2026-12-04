import sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.special import softmax
from predictions import exact,predictors,behavior_value

def scalar(v,p,D=None):
 mu=sum(v[x]*np.prod([p[j][x[j]] for j in range(3)]) for x in itertools.product(range(3),repeat=3));cond=np.empty((3,3))
 for j in range(3):
  for r in range(3):cond[j,r]=sum(v[x]*np.prod([p[k][x[k]] for k in range(3) if k!=j]) for x in itertools.product(range(3),repeat=3) if x[j]==r)
 voi=[sum(p[j][a]*p[j][b]*max([cond[j,a],cond[j,b]]+([] if D is None else [D])) for a,b in itertools.product(range(3),repeat=2))-max([mu]+([] if D is None else [D])) for j in range(3)]
 return mu,cond,np.array(voi)

def test_actual_and_novel_distribution_exact_enumeration():
 rng=np.random.default_rng(8);v=rng.normal(size=(2,3,3,3));p=np.array([[1/3]*3,[.1,.8,.1],[.15,.25,.6]])
 for D in [None,np.array([-1.,2.])]:
  e=exact(v,p,D)
  for d in range(2):
   mu,c,q=scalar(v[d],p,None if D is None else D[d]);assert np.allclose(e['prior'][d],mu);assert np.allclose(e['conditional'][d],c);assert np.allclose(e['voi'][d],q);assert np.min(q)>-1e-12

def test_measured_neutral_and_range_magnitude_equivalence_are_checked():
 c=np.array([[[1.,3.,6.],[2.,4.,7.],[-8.,-1.,-4.]]]);p=np.array([[1/3]*3,[.1,.8,.1],[.4,.2,.4]]);x=predictors(dict(conditional=c,prior=np.array([0.]),voi=np.zeros((1,3))),p)
 # Activity uses MAD,not fabricated positive/negative neutral endpoints.
 assert np.isclose(x['magnitude'][0,0],np.mean(abs(c[0,0]-c[0,0].mean())))
 assert x['magnitude'][0,1]==2.5 and x['range'][0,1]==5 and np.isclose(x['harm'][0,1],.2)
 assert x['range'][0,2]!=2*x['magnitude'][0,2] # neutral outside endpoints

def test_noisy_value_matches_independent_softmax_and_can_be_negative():
 c=np.array([[[0.,1.,3.],[0.,1.,3.],[0.,1.,3.]]]);prior=np.array([1.]);p=np.array([[.3,.4,.3]]*3);link=dict(lambda_forced=.6,lambda_optional=.9,position_forced=.7,position_optional=-.4,decline=.5)
 for optional in [False,True]:
  out=behavior_value(dict(conditional=c,prior=prior),p,[link],optional)[0]
  lam=link['lambda_optional' if optional else 'lambda_forced'];bias=link['position_optional'] if optional else link['position_forced']/2
  def chosen(a,b):
   values=np.array([a,b,.5] if optional else [a,b]);return softmax(lam*values+bias*np.linspace(1,-1,len(values)))@values
  base=chosen(1,1);q=sum(p[0,a]*p[0,b]*chosen(c[0,0,a],c[0,0,b]) for a,b in itertools.product(range(3),repeat=2))-base
  assert np.allclose(out,q)
