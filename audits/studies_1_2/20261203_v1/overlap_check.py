"""Allowed small predictor-column-space checks; no response labels, policy fits or correlation plots."""
import json
import numpy as np
from audit_study1 import HERE,REPO,read,save
import reference as R

def run():
 menus=[json.loads(s) for s in (REPO/'experiments/information_seeking/source/study2_stimuli/menu_manifest.jsonl').read_text().splitlines()];names=['activity','U','P','H','T','R'];cats=np.array([[np.eye(6)[names.index(c['category'])] for c in m['categories']] for m in menus]).reshape(-1,6);output={}
 for scope in ['forced','optional_separate']:
  with np.load(REPO/'artifacts/information_seeking/main_20261202_v1/predictions'/('transfer__measured__'+scope+'.npz')) as f:bank=f['point']
  x=bank.reshape(-1,6);v=x[:,5];checks=[]
  for columns in [[0],[4],[1,4],[0,1,2,3,4]]:
   a=np.column_stack([cats,x[:,columns]]);coef=np.linalg.lstsq(a,v,rcond=None)[0];checks.append(dict(predictor_columns=columns,rank_without_VOI=int(np.linalg.matrix_rank(a,tol=1e-9)),rank_with_VOI=int(np.linalg.matrix_rank(np.column_stack([a,v]),tol=1e-9)),max_VOI_columnspace_residual=float(max(abs(a@coef-v)))))
  output[scope]=dict(full_design_rank=int(np.linalg.matrix_rank(np.column_stack([cats,x]),tol=1e-9)),column_checks=checks,activity_VOI_minus_2ninths_range_max=float(max(abs(bank[:,0,5]-2/9*bank[:,0,0]))))
 assert output['forced']['activity_VOI_minus_2ninths_range_max']<1e-9
 output['interpretation']='Label-free structural arithmetic only. Conditional-mean IID forced identity does not require additive utility; reducing to a raw constituent contribution does. Full-rank predictors do not establish psychological separability, and ridge coordinates still matter.'
 save('study2/additional_structural_overlap.json',output);return output

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
