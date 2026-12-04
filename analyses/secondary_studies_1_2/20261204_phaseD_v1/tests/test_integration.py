import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import math
import numpy as np
import pytest
from integration import one,matched_gap_closure,weighted_accuracy,voi_two_iid,contrast_covariance_rank_bound

def test_matched_gap_is_not_fixed_old_reference_improvement():
 assert matched_gap_closure(.7,.53,.45,.4)==pytest.approx(1-.05/.17)
 assert matched_gap_closure(.7,.53,.45,.4)!=(.7-.45)/(.7-.53)
 with pytest.raises(ValueError):matched_gap_closure(.5,.5,.4,.3)

def test_scores_require_explicit_scope_and_unique_row():
 rows=[dict(model='x',scheme='pair',regime='forced',logloss=.4),dict(model='x',scheme='bundle',regime='forced',logloss=.6)]
 assert one(rows,model='x',scheme='pair',regime='forced')['logloss']==.4
 with pytest.raises(ValueError):one(rows,model='x')

def test_accuracy_uses_valid_response_weights_and_same_split_scheme():
 rows=[dict(scheme='pair',n=10,first_argmax_accuracy=.9,half_credit_accuracy=.5),dict(scheme='pair',n=30,first_argmax_accuracy=.7,half_credit_accuracy=.6)]
 assert weighted_accuracy(rows,'pair','half_credit_accuracy')==pytest.approx(.575)
 rows.append(dict(scheme='bundle',n=9999,first_argmax_accuracy=1.,half_credit_accuracy=1.))
 assert weighted_accuracy(rows,'pair','half_credit_accuracy')==pytest.approx(.575)

def test_actual_distribution_overlap_is_exact_not_just_correlation():
 values=np.array([-3.,.8,5.]);R=8.;M=4.
 for t in [.1,.4]:
  V=voi_two_iid(values,[t,1-2*t,t]);assert V==pytest.approx(t*(1-t)*R)
  assert V==pytest.approx(.18*M+.30*M*int(t==.4))
 assert voi_two_iid(values,[1/3]*3)==pytest.approx(2*R/9)
 assert voi_two_iid([4,0,2],[.1,.8,.1])!=pytest.approx(.09*4)

def test_covariance_has_sample_and_structural_rank_limits():
 assert contrast_covariance_rank_bound(200,9396,4164)==199
 assert contrast_covariance_rank_bound(10000,9396,4164)==4163
 rng=np.random.default_rng(8);T=rng.normal(size=(30,7));T-=T.mean(1,keepdims=True);u=rng.normal(size=(100,7));C=np.cov((u@T.T),rowvar=False);assert np.linalg.matrix_rank(C)<=6
