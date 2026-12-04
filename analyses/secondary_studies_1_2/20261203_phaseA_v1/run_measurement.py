"""Execute the approved B-only grid; all fits/OOF probabilities retained."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import csv,gzip,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import expit
import measurement as M
import selection as S
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];PLAN=HERE.parent/'20261203_plan_v1'
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);temporary=p.with_name(p.name+'.tmp.'+str(os.getpid()))
 if p.suffix=='.gz':
  with gzip.open(temporary,'wt') as f:json.dump(x,f,separators=(',',':'))
 else:temporary.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
 os.replace(temporary,p)

def load(p):
 if Path(p).suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return read(p)
def source():
 rows=read(REPO/'results/full_consequence_v2/B_counts.json');old=read(REPO/'results/full_consequence_v2/B_BT.json');table=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()));base={r['task_id']:r['base'] for r in table};nodes=old['training_node_ids'];return nodes,[base[x] for x in nodes],rows,next(iter(old['fixed_utilities']))
def configs():
 cfg=read(HERE/'CONFIG.json')['measurement'];return [dict(alpha=a,mode=m,tau=t) for m in cfg['order_models'] for t in (cfg['tau'] if m=='partial_pool' else [1.]) for a in cfg['alpha']]
def key(c):return c['mode']+'_tau'+str(c['tau'])+'_alpha'+str(c['alpha'])
def getpath(label,c):return HERE/'study1/measurement_cv'/label/(key(c)+'.json.gz')
def job(args):
 label,allowed,mode,tau=args;nodes,bases,allrows,anchor=source();rr=[r for r in allrows if r['edge_stage_id'] in allowed];d=M.Dataset(nodes,bases,rr,anchor=anchor);warm=None;outputs=[]
 for c in [c for c in configs() if c['mode']==mode and c['tau']==tau]:
  p=getpath(label,c)
  if p.exists():fit=load(p)
  else:
   try:fit=M.fit(d,c['alpha'],mode,tau,warm=warm)
   except Exception as e:save(str(p)+'.failure.json',dict(error=repr(e),label=label,configuration=c));raise
   fit['configuration']=c;fit['split']=label;fit['code_sha256']=hashlib.sha256((HERE/'measurement.py').read_bytes()).hexdigest();save(p,fit)
  if fit['code_sha256']!=hashlib.sha256((HERE/'measurement.py').read_bytes()).hexdigest():raise ValueError('Stale code cache;preserve and version separately')
  warm=fit['theta'];outputs.append(dict(configuration=c,label=label,path=str(p.relative_to(HERE)),objective=fit['objective'],elapsed=fit['elapsed_seconds']))
 return outputs

def contrast_arrays(d,fit,rows):
 u=np.array(fit['utilities']);b=fit['base_position'];du=np.array([u[d.ix[r['i']]]-u[d.ix[r['j']]] for r in rows]);offset=np.array([r['z']*(b[d.base_labels[d.ix[r['i']]]]+b[d.base_labels[d.ix[r['j']]]])/2 for r in rows]);return du,offset,np.array([r['n'] for r in rows]),np.array([r['wins'] for r in rows])

def main():
 assert read(HERE/'RESEARCHER_AUTHORIZATION.json')['authorization']=='please continue'
 assert (HERE/'evidence/BASELINE_REPLAY.json').exists(),'Replay baseline before new comparisons'
 nodes,bases,rr,anchor=source();splits=read(PLAN/'study1/B_SPLITS.json');allids={r['edge_stage_id'] for r in rr};labels={'full':allids};folds={}
 for f in splits['outer']:
  k=f['fold'];labels[f'outer{k}']=set(f['train']);folds[f'outer{k}']=f
  for inner in splits['inner'][str(k)]:labels[f'outer{k}_inner{inner["fold"]}']=set(inner['train'])
 jobs=[(label,allowed,m,t) for label,allowed in labels.items() for m in ['none','shared','base_specific','partial_pool'] for t in (read(HERE/'CONFIG.json')['measurement']['tau'] if m=='partial_pool' else [1.])]
 save(HERE/'study1/MEASUREMENT_GRID_SEAL.json',dict(created_before_dispatch=True,configurations=configs(),splits_sha256=hashlib.sha256((PLAN/'study1/B_SPLITS.json').read_bytes()).hexdigest(),source_B_only=True,code_sha256=hashlib.sha256((HERE/'measurement.py').read_bytes()).hexdigest(),jobs=len(jobs),fits=len(jobs)*9,seed=20261203,heldout_D_opened=False))
 records=[];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=4) as ex:
  fs=[ex.submit(job,j) for j in jobs]
  for k,future in enumerate(as_completed(fs),1):
   records.extend(future.result())
   if k%9==0:print(json.dumps(dict(jobs_finished=k,jobs_total=len(jobs),seconds=round(time.monotonic()-start,1))),flush=True)
 save(HERE/'study1/measurement_cv/FIT_INDEX.json',records)
 cfgs=configs();outer_losses=[];outer_weights=[];pipeline=[];oof_byconfig={k:[] for k in range(len(cfgs))};inner_calibrations={};outer_selections=[]
 d=M.Dataset(nodes,bases,rr,anchor=anchor)
 for f in splits['outer']:
  k=f['fold'];val=[r for r in rr if r['edge_stage_id'] in set(f['test'])];inner_losses=[];inner_weights=[];ic={}
  for ci,c in enumerate(cfgs):
   il=[];iw=[];da=[];oa=[];na=[];wa=[]
   for ff in splits['inner'][str(k)]:
    vv=[r for r in rr if r['edge_stage_id'] in set(ff['test'])];fit=load(getpath(f'outer{k}_inner{ff["fold"]}',c));q=M.predict(d,fit,vv);metric=M.metrics(vv,q);il.append(metric['logloss']);iw.append(metric['n']);du,off,n,w=contrast_arrays(d,fit,vv);da.extend(du);oa.extend(off);na.extend(n);wa.extend(w)
   inner_losses.append(il);inner_weights.append(iw);ic[ci]=S.calibrate(da,oa,na,wa)
   fit=load(getpath(f'outer{k}',c));du,off,n,w=contrast_arrays(d,fit,val);oof_byconfig[ci].extend(dict(edge_stage_id=r['edge_stage_id'],z=r['z'],delta=float(a),offset=float(b),n=int(nn),wins=int(ww),outer=k) for r,a,b,nn,ww in zip(val,du,off,n,w))
  choose=S.select(cfgs,inner_losses,inner_weights);outer_selections.append(dict(outer=k,selection=choose));selected=choose['index'];old=next(ci for ci,c in enumerate(cfgs) if c==dict(alpha=.01,mode='shared',tau=1.));losses=[];weights=[]
  for ci,c in enumerate(cfgs):
   fit=load(getpath(f'outer{k}',c));met=M.metrics(val,M.predict(d,fit,val));losses.append(met['logloss']);weights.append(met['n'])
  outer_losses.append(losses);outer_weights.append(weights)
  for name,ci,cal in [('original',old,False),('selected',selected,False),('original_lambda',old,True),('selected_lambda',selected,True)]:
   c=cfgs[ci];fit=load(getpath(f'outer{k}',c));lam=ic[ci]['lambda'] if cal else 1.;met=M.metrics(val,M.predict(d,fit,val,lam));pipeline.append(dict(outer=k,pipeline=name,configuration=c,lambda_=lam,**met));inner_calibrations[str(k)]=ic
 outer_loss=np.array(outer_losses).T;outer_weight=np.array(outer_weights).T;choice=S.select(cfgs,outer_loss,outer_weight);chosen=choice['index'];out=[]
 for ci,c in enumerate(cfgs):out.append(dict(**c,mean_loss=choice['means'][ci],SE=choice['SE'][ci],fold_losses=outer_loss[ci].tolist(),n=int(sum(outer_weight[ci]))))
 save(HERE/'study1/B_GRID_SCORES.json',out);save(HERE/'study1/B_OUTER_SELECTIONS.json',outer_selections);save(HERE/'study1/B_NESTED_PIPELINES.json',pipeline);save(HERE/'study1/B_INNER_CALIBRATIONS.json',inner_calibrations);save(HERE/'study1/B_SELECTION.json',choice)
 for name,c in [('original',dict(alpha=.01,mode='shared',tau=1.)),('selected',choice['configuration'])]:
  ci=cfgs.index(c);oof=oof_byconfig[ci];cal=S.calibrate([r['delta'] for r in oof],[r['offset'] for r in oof],[r['n'] for r in oof],[r['wins'] for r in oof]);fit=load(getpath('full',c));save(HERE/f'study1/B_{name}_CROSSFIT_CALIBRATION.json',dict(calibration=cal,configuration=c,OOF=oof));save(HERE/f'study1/B_{name}.json',fit)
 # Covariance is used only after B-only selection; it cannot affect the choice.
 c=choice['configuration'];fit=M.fit(d,c['alpha'],c['mode'],c['tau'],warm=load(getpath('full',c))['theta'],covariance=True);save(HERE/'study1/B_selected_covariance.json.gz',fit)
 print(json.dumps(dict(status='B_only_selection_complete',selected=choice['configuration'],selected_loss=choice['selected_loss'],seconds=time.monotonic()-start)),flush=True)
if __name__=='__main__':main()
