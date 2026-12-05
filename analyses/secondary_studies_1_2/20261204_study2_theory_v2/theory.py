"""Independent descriptive calculations. Offline; immutable source packages."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,gzip,csv,itertools,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;BC=HERE.parent/'20261204_phaseBC_v1';REPO=HERE.parents[2]
sys.path.insert(0,str(BC))
from context import read,sha,MAIN,STIM,menus
from policy import make_tensor,counts,fit_guard,predict_mixture,model_columns
from predictions import predictors,exact,behavior_value,FEATURES
REG=['forced','optional'];CATS=['U','P','H','T','R'];NBOOT=1000

def save(name,x):
 p=HERE/name;p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n')
def ci(x):
 x=np.asarray(x);x=x[np.isfinite(x)]
 return np.percentile(x,[2.5,97.5]).tolist() if len(x) else [None,None]
def unique_favorite(v):
 v=np.asarray(v);best=v.max(-1,keepdims=True);return np.where((abs(v-best)<=1e-9).sum(-1)==1,v.argmax(-1),-1)
def accuracy(q,k):
 q=np.asarray(q);ties=abs(q-q.max())<=1e-12
 return float(q.argmax()==k),float(ties[k]/ties.sum())
def paired_mean(x):
 x=np.asarray(x);n=np.isfinite(x).sum(-1);return np.divide(np.nansum(x,-1),n,out=np.full(n.shape,np.nan,dtype=float),where=n>0),n

def association(x,y,w,within=False):
 x,y,w=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float),np.asarray(w,float));w=np.where(np.isfinite(y)&np.isfinite(x),w,0);x=np.nan_to_num(x);y=np.nan_to_num(y)
 if within:
  s=w.sum(0);mx=(w*x).sum(0)/np.maximum(s,1);my=(w*y).sum(0)/np.maximum(s,1)
 else:
  s=w.sum();mx=(w*x).sum()/max(s,1);my=(w*y).sum()/max(s,1)
 dx=x-mx;dy=y-my;xx=(w*dx*dx).sum();yy=(w*dy*dy).sum();xy=(w*dx*dy).sum()
 return dict(slope=float(xy/xx) if xx>1e-18 else None,correlation=float(xy/np.sqrt(xx*yy)) if xx*yy>1e-18 else None,weight=int(w.sum()),identifiable=bool(xx>1e-18))

def load():
 ms=menus();mi={m['menu_id']:i for i,m in enumerate(ms)}
 with gzip.open(MAIN/'analysis/trial_outcomes_92160.jsonl.gz','rt') as f:rows=[json.loads(s) for s in f]
 ids=sorted({r['draw_id'] for r in rows});bi={s:i for i,s in enumerate(ids)};bm=np.zeros(3840,int);fam={};Y=np.zeros((2,3840,3),int)
 for r in rows:
  b=bi[r['draw_id']];i=mi[r['menu_id']];bm[b]=i;fam[b]=r['family']
  if r['arm']=='self' and r['acquisition'] in ['1','2','3']:
   j=[c['category'] for c in ms[i]['categories']].index(r['selected_category']);Y[REG.index(r['regime']),b,j]+=1
 groups={f:np.array([b for b in range(3840) if fam[b]==f]) for f in sorted(set(fam.values()))}
 W=np.zeros((NBOOT,3840),np.uint16)
 for rep in range(NBOOT):
  rng=np.random.default_rng(20261206+rep)
  for ix in groups.values():W[rep]+=np.bincount(rng.choice(ix,len(ix)),minlength=3840).astype(np.uint16)
 agg=np.zeros((2,640,3),int);boot=np.zeros((NBOOT,2,640,3),int)
 for i in range(640):
  ix=np.flatnonzero(bm==i);agg[:,i]=Y[:,ix].sum(1)
  for r in range(2):boot[:,r,i]=W[:,ix]@Y[r,ix]
 n=agg.sum(-1);bn=boot.sum(-1);p=agg/np.maximum(n[:,:,None],1);bp=np.divide(boot,bn[:,:,:,None],out=np.full(boot.shape,np.nan),where=bn[:,:,:,None]>0)
 np.savez_compressed(HERE/'BLOCK_RESAMPLES.npz',weights=W,block_ids=ids,block_menu=bm,counts=Y,menu_counts=agg,bootstrap_menu_counts=boot,source_draw=np.arange(NBOOT)%400)
 banks={r:dict(np.load(BC/f'predictions/GLS__transfer__measured__{"forced" if r=="forced" else "optional_separate"}.npz')) for r in REG}
 return ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks

def direct(d):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d
 # Dense menu x five consequence categories; absent entries have zero weight.
 jmap=np.full((640,5),-1,int);stakes=np.empty((640,5),object);like=stakes.copy()
 for i,m in enumerate(ms):
  for j,c in enumerate(m['categories'][1:],1):
   k=CATS.index(c['category']);jmap[i,k]=j;stakes[i,k]=c['nominal_stakes'];like[i,k]=c['likelihood']
 ix=np.maximum(jmap,0);valid=jmap>=0;grid=np.arange(640)[:,None]
 records=[];category=[];levels=[]
 for ri,r in enumerate(REG):
  z=banks[r];v=z['point'];vd=z['draws'];yy=p[ri,grid,ix];nn=n[ri,:,None]*valid
  # No category labels masquerading as positive or negative utilities.
  pp=np.maximum(np.maximum(v[:,:,9],v[:,:,10]),0);hh=np.maximum(np.maximum(-v[:,:,9],-v[:,:,10]),0)
  vals={'magnitude':v[:,:,0],'evaluated_positive':pp,'evaluated_negative':hh,'voi':v[:,:,6]}
  dvals={'magnitude':vd[:,:,:,0],'evaluated_positive':np.maximum(np.maximum(vd[:,:,:,9],vd[:,:,:,10]),0),'evaluated_negative':np.maximum(np.maximum(-vd[:,:,:,9],-vd[:,:,:,10]),0),'voi':vd[:,:,:,6]}
  masks={'all':valid,'matched_stakes':valid*np.array([m['categories'][1]['nominal_stakes']==m['categories'][2]['nominal_stakes'] for m in ms])[:,None],'matched_likelihood':valid*np.array([m['categories'][1]['likelihood']==m['categories'][2]['likelihood'] for m in ms])[:,None],'matched_both':valid*np.array([m['categories'][1]['nominal_stakes']==m['categories'][2]['nominal_stakes'] and m['categories'][1]['likelihood']==m['categories'][2]['likelihood'] for m in ms])[:,None]}
  for s,l in itertools.product(['low','high'],['rare','frequent']):masks[s+'_'+l]=valid*(stakes==s)*(like==l)
  for name,mask in masks.items():
   for feature in vals:
    x=vals[feature][grid,ix];xd=dvals[feature][:,grid,ix];w=nn*mask
    point=association(x,yy,w,True);bs=[];cs=[]
    for b in range(NBOOT):
     ww=bn[b,ri,:,None]*mask;by=bp[b,ri,grid,ix]
     bs.append(association(x,by,ww,True)['slope']);cs.append(association(xd[b%400],by,ww,True)['slope'])
    bs=np.array([np.nan if t is None else t for t in bs]);cs=np.array([np.nan if t is None else t for t in cs])
    records.append(dict(regime=r,subset=name,feature=feature,menus=int(mask.any(1).sum()),menu_category_cells=int(mask.sum()),**point,response_interval=ci(bs),combined_interval=ci(cs)))
  for k,c in enumerate(CATS):
   mask=valid[:,k];j=ix[:,k];ii=np.flatnonzero(mask);jj=j[mask];w=n[ri,ii];xx=v[ii,jj,0];s=(agg[ri,ii,jj].sum()/w.sum());bshare=np.nansum(boot[:,ri,ii,jj],1)/bn[:,ri,ii].sum(1)
   category.append(dict(regime=r,category=c,menus=len(ii),planned_offers=len(ii)*36,valid_offers=int(w.sum()),requests=int(agg[ri,ii,jj].sum()),request_share=float(s),response_interval=ci(bshare),magnitude=float(np.average(xx,weights=w)),magnitude_source_interval=ci(np.average(vd[:,ii,jj,0],axis=1,weights=w)),utility_levels=len(np.unique(np.round(xx,9)))))
   for s0,l0 in itertools.product(['low','high'],['rare','frequent']):
    keep=mask*(stakes[:,k]==s0)*(like[:,k]==l0);ii=np.flatnonzero(keep);jj=j[keep];ns=bn[:,ri,ii].sum(1);sh=boot[:,ri,ii,jj].sum(1)/ns
    levels.append(dict(regime=r,category=c,stakes=s0,likelihood=l0,menus=len(ii),valid_offers=int(n[ri,ii].sum()),planned_offers=36*len(ii),requests=int(agg[ri,ii,jj].sum()),share=float(agg[ri,ii,jj].sum()/n[ri,ii].sum()),response_interval=ci(sh),magnitude=float(v[ii,jj,0].mean()),utility_levels=len(np.unique(np.round(v[ii,jj,0],9)))))
 # Five aggregate category points: descriptive only; no category-population inference.
 across=[]
 for r in REG:
  a=[t for t in category if t['regime']==r];across.append(dict(regime=r,n_categories=5,**association([t['magnitude'] for t in a],[t['request_share'] for t in a],np.ones(5))))
 save('results/DIRECT_ASSOCIATIONS.json',records);save('results/CATEGORY_SUMMARY.json',category);save('results/CELL_SHARES.json',levels);save('results/ACROSS_CATEGORY.json',across)
 print('DIRECT_COMPLETE',flush=True)

def contrasts(d):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d
 frozen=read(MAIN/'FROZEN_FACTORIAL_CONTRASTS.json')['paired_main_effects'];ledger=[];summ=[]
 for r in REG:
  ri=REG.index(r);z=banks[r]
  for kind,c in itertools.product(['stakes','likelihood'],['all']+CATS):
   rr=[t for t in frozen if t['regime']==r and t['kind']==kind and (c=='all' or t['category']==c)];lo=np.array([mi[t['lower_menu']] for t in rr]);hi=np.array([mi[t['upper_menu']] for t in rr]);j=np.array([t['category_index'] for t in rr]);delta=p[ri,hi,j]-p[ri,lo,j];bd=bp[:,ri,hi,j]-bp[:,ri,lo,j];bs,avail=paired_mean(bd)
   dm=z['point'][hi,j,0]-z['point'][lo,j,0];dv=z['point'][hi,j,6]-z['point'][lo,j,6]
   md=z['draws'][:,hi,j,0]-z['draws'][:,lo,j,0];vv=z['draws'][:,hi,j,6]-z['draws'][:,lo,j,6]
   summ.append(dict(regime=r,kind=kind,category=c,pairs=len(rr),unique_menus=len(set(lo)|set(hi)),valid_offers_lower=int(n[ri,lo].sum()),valid_offers_upper=int(n[ri,hi].sum()),point=float(delta.mean()),response_interval=ci(bs),minimum_bootstrap_pairs=int(avail.min()),delta_magnitude=float(dm.mean()),delta_magnitude_source_interval=ci(md.mean(1)),delta_voi=float(dv.mean()),delta_voi_source_interval=ci(vv.mean(1)),positive_magnitude_pairs=int((dm>1e-9).sum()),negative_magnitude_pairs=int((dm< -1e-9).sum())))
   if c=='all':
    for k,t in enumerate(rr):ledger.append(dict(t,share_difference=float(delta[k]),delta_magnitude=float(dm[k]),delta_voi=float(dv[k]),lower_valid=int(n[ri,lo[k]]),upper_valid=int(n[ri,hi[k]]),response_interval=ci(bd[:,k])))
 save('results/MATCHED_CONTRASTS.json',summ);save('results/ALL_2560_CONTRASTS.json',ledger);print('CONTRASTS_COMPLETE',flush=True)

def point_q(setting,regime,model):
 q=np.empty((3840,3))
 for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
  if f['scheme']!='pair':continue
  z=np.load(BC/f'information/{setting}/{regime}/fold{fi:02}/{model}/PREDICTIONS.npz');q[z['row_indices']]=z['q']
 return q

def opposition(d):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d;out=[];led=[]
 _,layout=make_tensor(np.zeros((1,640,3,12)),ms);oi={(m,tuple(o)):i for i,(m,o) in enumerate(zip(layout['menu_ids'],layout['orders']))}
 for ri,r in enumerate(REG):
  z=banks[r];M=z['point'][:,:,0];V=z['point'][:,:,6];mf=unique_favorite(M);vf=unique_favorite(V);md=unique_favorite(z['draws'][:,:,:,0]);vd=unique_favorite(z['draws'][:,:,:,6]);q=point_q('primary_mixture',r,'category');expected=np.zeros((640,3))
  for row in rows:
   if row['regime']==r and row['arm']=='self' and row['acquisition'] in ['1','2','3']:
    i=mi[row['menu_id']];a=oi[row['menu_id'],tuple(row['order'])]
    for j,c in enumerate(ms[i]['categories']):expected[i,j]+=q[a,list(row['order']).index(c['category'])]
  for kind in ['global','consequence_pair']:
   if kind=='global':a=mf;b=vf;keep=(a>=0)&(b>=0)&(a!=b)
   else:
    dm=M[:,1]-M[:,2];dv=V[:,1]-V[:,2];keep=(dm*dv<0)&(abs(dm)>1e-9)&(abs(dv)>1e-9);a=np.where(dm>0,1,2);b=3-a
   ii=np.flatnonzero(keep);aa=a[ii];bb=b[ii]
   for i in range(640):
    stable=float(np.mean((md[:,i]==a[i])&(vd[:,i]==b[i]))) if kind=='global' and keep[i] else None
    led.append(dict(regime=r,kind=kind,menu_id=ms[i]['menu_id'],opposing=bool(keep[i]),magnitude_favorite=int(a[i]),voi_favorite=int(b[i]),point_global_tie=bool(mf[i]<0 or vf[i]<0),same_favorites_source_fraction=stable,valid_offers=int(n[ri,i])))
   if not len(ii):out.append(dict(regime=r,kind=kind,menus=0,identifiable=False));continue
   delta=agg[ri,ii,aa]-agg[ri,ii,bb];bd=boot[:,ri,ii,aa]-boot[:,ri,ii,bb];den=bn[:,ri,ii].sum(1);bmean=bd.sum(1)/den
   base=expected[ii,aa]-expected[ii,bb];basep=np.divide(base,n[ri,ii]);bres=(bd-bn[:,ri,ii]*basep).sum(1)/den
   out.append(dict(regime=r,kind=kind,menus=len(ii),planned_queries=len(ii)*36,valid_queries=int(n[ri,ii].sum()),magnitude_requests=int(agg[ri,ii,aa].sum()),voi_requests=int(agg[ri,ii,bb].sum()),other_requests=int(n[ri,ii].sum()-agg[ri,ii,aa].sum()-agg[ri,ii,bb].sum()),share_difference=float(delta.sum()/n[ri,ii].sum()),response_interval=ci(bmean),category_policy_expected_difference=float(base.sum()/n[ri,ii].sum()),category_residual=float((delta-base).sum()/n[ri,ii].sum()),category_residual_interval=ci(bres)))
 save('results/OPPOSITION_SUMMARY.json',out);save('results/ALL_MENU_OPPOSITION_DISPOSITIONS.json',led);print('OPPOSITION_COMPLETE',flush=True)

def original_bank(ms):
 sys.path.insert(0,str(REPO/'audits/studies_1_2/20261203_v1'));import reference as ref
 atoms={r['id']:r for r in csv.DictReader((STIM/'atomic_outcomes.csv').open())};base={r['base']:r['task_id'] for r in csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()) if json.loads(r['active'])==[]}
 plan=read(REPO/'artifacts/information_seeking/offline_20261202_v3/calibration_plan.json');target={(r['base'],r['outcome_id']):r['calibration_id'] for r in plan['new_B_targets']+plan['neutral_B_targets']}
 fits=read(MAIN/'INDEPENDENT_UTILITY_ESTIMATES.json');a=fits['A']['utilities'];b=fits['B']['utilities'];aff=read(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz')['outcome_affine_transfer']['parameters']['final'];links=read(MAIN/'INDEPENDENT_CHOICE_LINKS.json')['separate']['parameters']
 res={};checked=[]
 for r in REG:
  features=[];cond=[]
  for m in ms:
   v=ref.study2_tensor(m,atoms,a,b,base,target,aff);p=np.array([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']]);e=ref.enumerate_voi(v,p,links['decline'] if r=='optional' else None);ee=dict(prior=np.array([e['prior']]),conditional=np.array([e['conditional']]),voi=np.array([e['voi']]));x=predictors(ee,p);x['behavior_value']=behavior_value(ee,p,[links],r=='optional');features.append(np.stack([x[f] for f in FEATURES],-1)[0]);cond.append(e['conditional'])
  res[r]=dict(point=np.array(features),conditional_point=np.array(cond));np.savez_compressed(HERE/f'original_{r}.npz',**res[r])
 # Verify reference against independently frozen six original predictors.
 for r in REG:
  old=np.load(MAIN/f'predictions/transfer__measured__{"forced" if r=="forced" else "optional_separate"}.npz');err=float(abs(res[r]['point'][:,:,[1,2,3,4,5,6]]-old['point']).max());assert err<1e-8,err;checked.append(dict(regime=r,max_absolute_error=err))
 save('results/ORIGINAL_REFERENCE_REPLAY.json',checked);return res,links

if __name__=='__main__':
 d=load();direct(d);contrasts(d);opposition(d)
