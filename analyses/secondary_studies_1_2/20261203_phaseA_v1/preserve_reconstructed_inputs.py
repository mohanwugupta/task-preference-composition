"""Materialize deterministic simulated inputs/candidate coefficients without changing selections."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib
import numpy as np
from scipy.special import expit
import data as D
from run_measurement import save,load,getpath
from run_ladder import fit_pool
HERE=D.HERE

def main():
 data=D.load();B=load(HERE/'study1/B_selected.json');u=dict(zip(B['nodes'],B['utilities']));p=expit(np.array([u[r['i']]-u[r['j']] for r in data['B_rows']]));checked=0
 for d in range(50):
  recorded=load(HERE/f'study1/selection_refits/draw{d:03}.json.gz');rng=np.random.default_rng(20261204+100000+d);rr=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(data['B_rows'],p)];digest=hashlib.sha256(json.dumps(rr,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert digest==recorded['full_fit']['training_sha256'];np.savez_compressed(HERE/f'study1/selection_refits/simulated_counts{d:03}.npz',B_wins=np.array([r['wins'] for r in rr],dtype=np.int16));checked+=1
 source=[]
 for held in data['bases']:
  directory=HERE/'study1/base_transfer'/held;split=load(directory/'SPLITS.json');choose=load(directory/'SELECTION.json');bb=[b for b in data['bases'] if b!=held];nodes=set(split['allowed_nodes']);allrows=[r for r in data['B_rows'] if {r['i'],r['j']}<=nodes]
  cases=[('full',load(directory/'B.json'),allrows)]
  for f in split['folds']:
   fit=load(directory/f'fits/fold{f["fold"]}_{choose["index"]:02}.json.gz');tr=[r for r in allrows if r['edge_stage_id'] in set(f['train'])];cases.append(('fold'+str(f['fold']),fit,tr))
  for label,fit,rr in cases:
   path=directory/f'pooling_candidate_parameters_{label}.json.gz'
   if path.exists():continue
   bank,_,_=fit_pool(data,fit,rr,bb);save(path,dict(held_base=held,training_bases=bb,source_rows_sha256=hashlib.sha256(json.dumps(rr,sort_keys=True,separators=(',',':')).encode()).hexdigest(),candidate_parameters=[r[0] for r in bank],selection_unchanged=True))
  source.append(dict(held_base=held,candidate_banks=6))
 save(HERE/'results/DETERMINISTIC_INPUT_PRESERVATION.json',dict(selection_simulation_wins_regenerated_and_hash_verified=checked,R2_candidate_parameter_archives=source,source='Exact saved seed/input/solver definitions;no new selection or additional scientific comparison'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
