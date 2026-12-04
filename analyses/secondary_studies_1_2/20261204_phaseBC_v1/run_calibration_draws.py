"""400 paired existing-response refits,with200preserved independent source draws."""
import os,sys,copy,time
import numpy as np
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor,as_completed
from context import *
from calibration import fit_one,reanchor_links
sys.path.insert(0,str(A));from composition import covariance_at,increments,gls
from experiments.information_seeking.calibration import fit_link
from experiments.information_seeking.calibration_results import link_probabilities

def bridge(sourceA,sourceB):
 import csv
 old=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()));atoms=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/atomic_outcome_values_72.csv').open()));bases=sorted({r['base'] for r in old});keys=sorted((r['feature'],int(r['realization'])) for r in atoms);ai={(r['feature'],int(r['realization'])):r['outcome_id'] for r in atoms};base={r['base']:r['task_id'] for r in old if not json.loads(r['active'])};single={(r['base'],tuple(json.loads(r['active'])[0])):r['task_id'] for r in old if json.loads(r['active'])};by={r['task_id']:r['base'] for r in old};rows=read(REPO/'results/full_consequence_v2/B_counts.json');ds=M.Dataset(sourceB['nodes'],[by[n] for n in sourceB['nodes']],rows,fixed=sourceB['fixed'],position_fixed=sourceB['base_position']);delta,T,_=increments(ds,sourceB,base,single,bases,keys);av=np.array([sourceA[ai[f]] for f in keys]);C=T@covariance_at(ds,sourceB)@T.T;g=gls(delta,C,av,'transfer');o=np.linalg.lstsq(np.column_stack([np.ones(delta.size),np.tile(av,6)]),delta.ravel(),rcond=None)[0]
 return dict(GLS=g['coefficients'],OLS=o.tolist(),covariance_floor=g['covariance_floor'])

def prepare_bridges():
 d=read(A/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json');B=read(A/'study1/B_selected.json');p=HERE/'calibration/BRIDGE_POINT.json';save(p,bridge(d['point_anchors']['A'],B))
 for k in range(200):
  p=HERE/f'calibration/source_bridges/draw{k:03}.json'
  if p.exists():continue
  aa=read(A/f'study1/proposed_source_A/draw{k:03}.json.gz');bb=read(A/f'study1/graph_refits/draw{k:03}.json.gz')['B'];save(p,bridge(dict(zip(aa['nodes'],aa['utilities'])),bb))
 print('SOURCE_BRIDGES_COMPLETE',flush=True)

def one(k):
 path=HERE/f'calibration/draws/draw{k:03}.json.gz'
 if path.exists():return k
 rng=np.random.default_rng(20261204+300000+k);source=k%200;src=np.load(A/'study1/PROPOSED_SOURCE_BANK_DRAWS.npz');sA=dict(zip(src['A_node_ids'].tolist(),src['A'][source]));sB=dict(zip(src['B_D_node_ids'].tolist(),src['B_D'][source]));safit=read(A/f'study1/proposed_source_A/draw{source:03}.json.gz');out=dict(draw=k,source_draw=source,source_bridge=read(HERE/f'calibration/source_bridges/draw{source:03}.json'));raw={}
 for scale,fixed in [('A',sA),('B',sB)]:
  d=read(HERE/f'calibration/{scale}_INPUTS.json');point=read(HERE/f'calibration/{scale}_SELECTED.json');u=dict(zip(point['nodes'],point['utilities']));b=point['base_position'];labels=point['verification_base_labels'];rows=d['rows'];p=expit([u[r['i']]-u[r['j']]+r['z']*(b[labels[r['i']]]+b[labels[r['j']]])/2 for r in rows]);sim=[dict(r,wins=int(rng.binomial(r['n'],q))) for r,q in zip(rows,p)];pos=safit['base_position'] if scale=='A' else d['position'];out[scale]=fit_one(d,sim,point['alpha'],point['theta'],fixed=fixed,position=pos);raw[scale+'_wins']=np.array([r['wins'] for r in sim],dtype=np.int32)
 original=read(HERE/'calibration/LINK_COUNTS_ORIGINAL.json')['train'];sourcepoint=read(A/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json')['point_anchors']['B_D'];real=reanchor_links(original,sourcepoint);out['links']={}
 for name in ['common','separate']:
  point=read(HERE/f'calibration/LINK_{name.upper()}.json');sim=copy.deepcopy(real)
  for row in sim:row['counts']=rng.multinomial(sum(row['counts']),link_probabilities(row,point)).tolist()
  raw['link_'+name+'_counts']=np.array([r['counts']+[0]*(3-len(r['counts'])) for r in sim],dtype=np.int32);out['links'][name]=fit_link(reanchor_links(sim,sB),common_sensitivity=name=='common')
 np.savez_compressed(path.with_name(path.name.replace('.json.gz','.npz')),**raw);save(path,out);return k

def main():
 prepare_bridges();(HERE/'calibration/draws').mkdir(exist_ok=True);start=time.monotonic()
 with ProcessPoolExecutor(max_workers=4) as ex:
  futures=[ex.submit(one,k) for k in range(400)]
  for n,f in enumerate(as_completed(futures),1):
   f.result()
   if n%25==0:print(json.dumps(dict(completed=n,total=400,seconds=time.monotonic()-start)),flush=True)
 bank={};links={n:[] for n in ['common','separate']};maps={n:[] for n in ['GLS','OLS']}
 for k in range(400):
  r=read(HERE/f'calibration/draws/draw{k:03}.json.gz')
  for scale in ['A','B']:
   if scale not in bank:bank[scale+'_nodes']=r[scale]['nodes'];bank[scale]=[]
   bank[scale].append(r[scale]['utilities'])
  for name in links:links[name].append(r['links'][name])
  for name in maps:maps[name].append(r['source_bridge'][name])
 np.savez_compressed(HERE/'calibration/UTILITY_DRAWS.npz',**{k:np.array(v) for k,v in bank.items()},**{k:np.array(v) for k,v in maps.items()},source_draw=np.arange(400)%200);save(HERE/'calibration/LINK_DRAWS.json',links);save(HERE/'calibration/DRAW_COMPLETION.json',dict(draws=400,unique_source_draws=200,raw_new_count_and_link_simulations_saved=True,selected_hyperparameters_fixed=True,new_main_labels_used=False,source_map_refit=True,conditional_uncertainty_not_validated_coverage=True))
 print('INDEPENDENT_CALIBRATION_DRAWS_COMPLETE',flush=True)
if __name__=='__main__':main()
