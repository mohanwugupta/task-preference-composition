"""Separate measurement-penalty/order changes; preserve GLS candidate parameters."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import data as D
import measurement as M
import selection as S
from run_measurement import save,load,getpath,contrast_arrays
from run_ladder import fit_pool,candidates
HERE=D.HERE

def main():
 data=D.load();grid=D.read(HERE/'study1/B_GRID_SCORES.json');splits=D.read(D.PLAN/'study1/B_SPLITS.json');records=[];ds0=M.Dataset(data['B']['training_node_ids'],[data['by'][n]['base'] for n in data['B']['training_node_ids']],data['B_rows'],fixed=data['B']['fixed_utilities']);variants=[]
 for mode in ['none','shared','base_specific','partial_pool']:
  rows=[r for r in grid if r['mode']==mode];minimum=min(rows,key=lambda r:r['mean_loss']);eligible=[r for r in rows if r['mean_loss']<=minimum['mean_loss']+minimum['SE']];winner=min(eligible,key=lambda r:(-r['alpha'],-r['tau']));variants.append(dict(alpha=winner['alpha'],mode=mode,tau=winner['tau']))
 variants+=list(dict(alpha=a,mode=m,tau=1.) for a in [.01,1] for m in ['none','shared'])
 unique={str(c):c for c in variants}
 for c in unique.values():
  B=load(getpath('full',c));u=dict(zip(B['nodes'],B['utilities']));inc={(b,f):u[data['single'][b,f]]-u[data['baseline'][b]] for b in data['bases'] for f in data['atoms']};pred=D.predictions(data,B,inc);d=[];o=[];nn=[];ww=[]
  for f in splits['outer']:
   fit=load(getpath('outer'+str(f['fold']),c));val=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['test'])];a,b,n,w=contrast_arrays(ds0,fit,val);d.extend(a);o.extend(b);nn.extend(n);ww.extend(w)
  cal=S.calibrate(d,o,nn,ww)
  for lambda_ in [1.,cal['lambda']]:records.append(dict(configuration=c,lambda_=lambda_,**M.metrics(data['DH'],D.probabilities(data,pred,B['base_position'],data['DH'],lambda_))))
 save(HERE/'results/MEASUREMENT_ORDER_FACTORIAL_SENSITIVITY.json',dict(rows=records,measurement_selection='B-only order-specific one-SE choices;explicit .01/1 shared/none crossing retained',scope='Retrospective fixed procedure sensitivity;do not select the preferred order or alpha by these D scores',calibration_warning='OOF lambda is learned on thinner edge graphs then transported to full-B estimates. It is not guaranteed to calibrate full-data/composed-task predictions.'))
 # Reconstruct and preserve all analytically fitted pooling candidate coefficients from immutable cached inputs.
 cases=[];outer=D.read(HERE/'study1/B_OUTER_SELECTIONS.json')
 for f in splits['outer']:
  k=f['fold'];c=outer[k]['selection']['configuration'];cases.append((f'outer{k}',c,set(f['train'])))
  for inner in splits['inner'][str(k)]:cases.append((f'outer{k}_inner{inner["fold"]}',c,set(inner['train'])))
 for label,c,allowed in cases:
  path=HERE/f'study1/pooling_candidates/{label}.json.gz'
  if path.exists():continue
  fit=load(getpath(label,c));rr=[r for r in data['B_rows'] if r['edge_stage_id'] in allowed];bank,_,_=fit_pool(data,fit,rr);save(path,dict(source_B_configuration=c,candidate_parameters=[r[0] for r in bank],reconstruction='Exact deterministic GLS candidate reconstruction;input fits,grid,covariance formula unchanged. No new selection.'))
 save(HERE/'results/POOLING_PARAMETER_PRESERVATION.json',dict(candidate_banks=len(cases),candidates_per_bank=len(candidates()),all_selected_full_parameters='study1/POOLING_FULL_PARAMETERS.json',source='Retained or deterministically reconstructible from full parameter+counts+fixed grid;no hidden hyperparameter search'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
