"""Independent utility revision,neutral and stakes sensitivity ledgers."""
import csv
from collections import defaultdict
import numpy as np
from context import *

def run():
 old=read(MAIN/'INDEPENDENT_UTILITY_ESTIMATES.json');z=np.load(HERE/'calibration/UTILITY_DRAWS.npz');plan=read(FIRST/'calibration_plan.json');out=[]
 for scale in ['A','B']:
  d=read(HERE/f'calibration/{scale}_INPUTS.json');point=read(HERE/f'calibration/{scale}_SELECTED.json');values=dict(zip(point['nodes'],point['utilities']));ix={n:k for k,n in enumerate(z[scale+'_nodes'].tolist())};draws=z[scale];priors={a:read(HERE/f'calibration/{scale}/full_alpha{a}.json.gz') for a in [.001,.01,.1,1.]};byalpha={a:dict(zip(f['nodes'],f['utilities'])) for a,f in priors.items()};rows=d['rows'];adj=defaultdict(set);reverse=defaultdict(set);anchors=set(d['fixed'])
  for r in rows:
   if r['wins']>0:adj[r['i']].add(r['j']);reverse[r['j']].add(r['i'])
   if r['wins']<r['n']:adj[r['j']].add(r['i']);reverse[r['i']].add(r['j'])
  def reachable(graph):
   stack=list(anchors);seen=set(anchors)
   while stack:
    for n in graph[stack.pop()]:
     if n not in seen:seen.add(n);stack.append(n)
   return seen
  ff=reachable(adj);tt=reachable(reverse)
  for n in d['targets']:
   rr=[r for r in rows if n in (r['i'],r['j'])];out.append(dict(scale=scale,node=n,original=old[scale]['utilities'][n],revised=values[n],difference=values[n]-old[scale]['utilities'][n],simulation_percentiles=np.percentile(draws[:,ix[n]],[2.5,97.5]).tolist(),prior_envelope=[min(v[n] for v in byalpha.values()),max(v[n] for v in byalpha.values())],valid=sum(r['n'] for r in rr),attempts=sum(r['attempts'] for r in rr),unanimous_oriented_rows=sum(r['wins'] in [0,r['n']] for r in rr),rows=len(rr),upper_likelihood_unbounded=n not in ff,lower_likelihood_unbounded=n not in tt,interval_scope='Conditional parametric simulation range;no validated95%coverage claim'))
 save(HERE/'results/UTILITY_REVISION_LEDGER.json',out);neutral=[]
 base={r['base']:r['task_id'] for r in csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()) if json.loads(r['active'])==[]}
 for scale in ['A','B']:
  fit=read(HERE/f'calibration/{scale}_SELECTED.json');value=dict(zip(fit['nodes'],fit['utilities']));ix={n:i for i,n in enumerate(z[scale+'_nodes'].tolist())};draw=z[scale]
  for r in plan['neutral_'+scale+'_targets']:
   n=r['outcome_id'] if scale=='A' else r['calibration_id'];ref=None if scale=='A' else base[r['base']];v=value[n]-(0 if ref is None else value[ref]);dd=draw[:,ix[n]]-(0 if ref is None else draw[:,ix[ref]]);neutral.append(dict(scale=scale,node=n,reference='A zero reference' if ref is None else ref,point=v,simulation_percentiles=np.percentile(dd,[2.5,97.5]).tolist(),assumed_zero=False))
 save(HERE/'results/MEASURED_NEUTRALS.json',neutral)
 from predictions import Bank,exact
 bank=Bank();drawbank=Bank(True);atoms=bank.atoms;stakes=[]
 for cat,bundle in __import__('itertools').product(['U','P','H','T','R'],[1,2]):
  oid=[[f'{cat}{bundle}_{stakes}_{direction}' for direction in ['decrease','increase']] for stakes in ['low','high']]
  for b in [None]+sorted(bank.base):
   vv=[];dd=[]
   for level in oid:
    if b is None:
     vals=np.array([bank.values['A'][atoms[o]['archived_outcome_id'] or o][0] for o in level]);ds=np.stack([drawbank.values['A'][atoms[o]['archived_outcome_id'] or o] for o in level],-1)
    else:vals=np.array([bank.increment(b,o,'singleton','measured')[0] for o in level]);ds=np.stack([drawbank.increment(b,o,'singleton','measured') for o in level],-1)
    # Range of adverse/favorable endpoints;measured neutral is included separately below.
    neutral=next(o for o,r in atoms.items() if r['category']==cat and r['direction']=='no_change');nv=bank.values['A'][neutral][0] if b is None else bank.increment(b,neutral,'singleton','measured')[0];ns=drawbank.values['A'][neutral] if b is None else drawbank.increment(b,neutral,'singleton','measured');vals=np.r_[vals,nv];ds=np.column_stack([ds,ns]);vv.append(float(np.ptp(vals)));dd.append(np.ptp(ds,1))
   stakes.append(dict(category=cat,bundle=bundle,base=b,scale='standalone_A' if b is None else 'task_B_increment',low_range=vv[0],high_range=vv[1],probability_high_gt_low=float(np.mean(dd[1]>dd[0])),high_minus_low_percentiles=np.percentile(dd[1]-dd[0],[2.5,97.5]).tolist(),old_failures_retained=bool((cat,bundle,b) in [('U',1,'B03'),('R',2,'B01')]),interpretation='Continuous measured ranges;no condition removed and no historical failed gate overwritten'))
 save(HERE/'results/STAKES_REMEASUREMENT.json',stakes)
 # Historical acceptance criteria/exceptions stay byte-identical copies.
 import shutil
 for root,n in [(MAIN,'RESEARCHER_EXCEPTIONS.md'),(REPO/'artifacts/information_seeking/round2_20261202_v1','ACCEPTANCE_CRITERIA.json'),(REPO/'artifacts/information_seeking/round2_20261202_v1','COMPREHENSION_VALIDATION.json')]:shutil.copy2(root/n,HERE/'source'/n)
 print('CALIBRATION_REVIEW_COMPLETE',flush=True)
if __name__=='__main__':run()
