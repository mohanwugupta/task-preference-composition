"""Immutable public/archived scientific inputs; no receipt bodies or credentials."""
import csv,json,gzip
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];PLAN=HERE.parent/'20261203_plan_v1'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def load():
 tt=rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv');tasks=[dict(id=r['task_id'],base=r['base'],active=tuple(sorted((str(f),int(l)) for f,l in json.loads(r['active']))),q=len(json.loads(r['active'])),text=r['text'],archived_D=float(r['measured_BT_logit_utility'])) for r in tt];by={t['id']:t for t in tasks};atoms=rows(REPO/'docs/researcher_handoff/evidence/atomic_outcome_values_72.csv');atomkeys=sorted((r['feature'],int(r['realization'])) for r in atoms);atomA={(r['feature'],int(r['realization'])):float(r['A_logit_utility']) for r in atoms};atomids={(r['feature'],int(r['realization'])):r['outcome_id'] for r in atoms};bases=sorted({t['base'] for t in tasks});baseline={t['base']:t['id'] for t in tasks if t['q']==0};single={(t['base'],t['active'][0]):t['id'] for t in tasks if t['q']==1};lookup={(t['base'],t['active']):t['id'] for t in tasks};B=read(REPO/'results/full_consequence_v2/B_BT.json');B_rows=read(REPO/'results/full_consequence_v2/B_counts.json');DH=read(REPO/'results/full_consequence_v2/D_heldout_counts.json');external=read(REPO/'audits/studies_1_2/20261203_v1/EXTERNAL_SOURCE_MANIFEST.json');private=Path(external['private_scientific_root']);DT=read(private/'secondary/D_counts.json')
 return dict(tasks=tasks,by=by,atoms=atomkeys,A=atomA,atomids=atomids,bases=bases,baseline=baseline,single=single,lookup=lookup,B=B,B_rows=B_rows,DH=DH,DT=DT,external=external,private=private,ids=[t['id'] for t in tasks])

def predictions(data,fit,increment,rule='sum',known_override=True):
 u=dict(zip(fit['nodes'],fit['utilities']));out={}
 for t in data['tasks']:
  if known_override and t['id'] in u:out[t['id']]=u[t['id']];continue
  baseline=u[data['baseline'][t['base']]];s=sum(increment[t['base'],f] for f in t['active']);div=np.sqrt(t['q']) if rule=='weakened' else t['q'] if rule=='mean' else 1
  out[t['id']]=float(baseline+s/(div or 1))
 return out

def probabilities(data,pred,position,rr,lam=1.):
 from scipy.special import expit
 return expit(np.array([lam*(pred[r['i']]-pred[r['j']])+r['z']*(position[data['by'][r['i']]['base']]+position[data['by'][r['j']]['base']])/2 for r in rr]))
