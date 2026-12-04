import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from scipy.special import expit
from calibration import count_rows,anchored_folds,reanchor_links,reference_objective

def rec(choices,answer,scale='A',status='valid'):
 return dict(status=status,answer=answer,job=dict(scale=scale,original=dict(choices=choices),answer_to_node=dict(zip(['A','B'],choices))))
def test_raw_mapping_order_invalid_retained():
 r=count_rows([rec(['x','a'],'A'),rec(['a','x'],'A'),rec(['a','x'],'oops',status='invalid')],'A',initial=False)
 assert len(r)==2 and sum(x['n'] for x in r)==2 and sum(x['attempts'] for x in r)==3
 assert {x['z']:x['wins'] for x in r}=={-1:0,1:1}

def test_folds_group_orders_and_preserve_anchor_paths():
 rows=[dict(i=a,j=b,z=z,n=10,wins=7,role='train',edge_id='|'.join(sorted([a,b]))) for a,b in [('a','x'),('b','x'),('x','y'),('b','y')] for z in [-1,1]]
 folds=anchored_folds(rows,['a','b','x','y'],{'a':0.,'b':1.},k=3)
 for f in folds:
  assert not set(f['train'])&set(f['test'])
  edges={r['edge_id']:(r['i'],r['j']) for r in rows};seen={'a','b'}
  for _ in range(4):
   for e in f['train']:
    a,b=edges[e]
    if a in seen or b in seen:seen.update([a,b])
  assert seen=={'a','b','x','y'}

def test_link_reanchor_never_changes_counts_or_labels_and_rejects_missing():
 row=dict(choices=['t2','DECLINE','t1'],utilities=[100,200],labels=['B','DECLINE','A'],counts=[2,3,4],regime='optional',split='train')
 out=reanchor_links([row],{'t1':-2,'t2':3})[0]
 assert out['utilities']==[-2,3] and out['counts']==row['counts'] and out['labels']==row['labels'] and row['utilities']==[100,200]
 with pytest.raises(KeyError):reanchor_links([row],{'t1':0})

def test_independent_fixed_position_centered_sum_objective():
 from context import M
 rows=[dict(i='a',j='x',z=z,n=20,wins=12,role='train') for z in [-1,1]]
 ds=M.Dataset(['a','x'],['A','A'],rows,fixed={'a':2.},position_fixed={'A':.3});fit=M.fit(ds,.1,'none',1.)
 u=fit['utilities'];manual=sum(20*np.logaddexp(0,u[0]-u[1]+r['z']*.3)-12*(u[0]-u[1]+r['z']*.3) for r in rows)+.1/2*np.sum((u-np.mean(u))**2)
 assert abs(manual-reference_objective(fit,rows))<1e-9 and abs(manual-fit['objective'])<1e-9
