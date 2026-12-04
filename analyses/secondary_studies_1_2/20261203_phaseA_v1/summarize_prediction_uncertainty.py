"""Shared-endpoint/mixed graph prediction intervals and transparent complexity summaries."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip,json
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax
import data as D
import measurement as M
from run_measurement import save,load
HERE=D.HERE

def holm(p):
 p=np.asarray(p);order=np.argsort(p);v=np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))));out=np.empty_like(v);out[order]=np.minimum(v,1);return out

def main():
 data=D.load();point=load(HERE/'study1/R1_TASK_PREDICTIONS.json.gz');pred=point['predictions'];positions=point['positions'];lambdas=point['lambda_'];sim=D.read(HERE/'results/R1_CALIBRATED_SIMILARITY.json');pred['calibrated_similarity']=sim['predictions'];positions['calibrated_similarity']=sim['positions'];lambdas['calibrated_similarity']=1.
 with gzip.open(D.REPO/'results/full_consequence_v2/task_predictions.json.gz','rt') as f:arch=json.load(f)['predictions']
 pred['archived_similarity']={n:p['whole_task_kernel'] for n,p in arch.items()};positions['archived_similarity']={b:data['B']['position'] for b in data['bases']};lambdas['archived_similarity']=1.
 names=list(pred);ids=data['ids'];ix={n:k for k,n in enumerate(ids)};i=np.array([ix[r['i']] for r in data['DH']]);j=np.array([ix[r['j']] for r in data['DH']]);n=np.array([r['n'] for r in data['DH']]);w=np.array([r['wins'] for r in data['DH']]);pointq=np.array([D.probabilities(data,p,positions[name],data['DH'],lambdas[name]) for name,p in pred.items()]);pointLL=-w*np.log(np.clip(pointq,1e-12,1-1e-12))-(n-w)*np.log1p(-np.clip(pointq,1e-12,1-1e-12));pointscore=pointLL.sum(1)/n.sum();alltask=np.array([[p[tid] for tid in ids] for p in pred.values()]);taskdraw=np.tile(alltask,(200,1,1));sourcepos=[];linkdraw=[]
 for d in range(200):
  with np.load(HERE/f'study1/graph_refits/draw{d:03}.npz') as z:
   for name,arr in zip(z['model_names'].tolist(),z['task_predictions']):taskdraw[d,names.index(name)]=arr
  r=load(HERE/f'study1/graph_refits/draw{d:03}.json.gz');sourcepos.append(r['B']['base_position']);linkdraw.append(r['calibration']['lambda'])
 # Calibrated similarity uncertainty conditional on B-only chosen h/k,not a new kernel search.
 B=load(HERE/'study1/B_selected.json');bix=np.array([ix[k] for k in B['nodes']]);v=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),float);dist=np.maximum((v*v).sum(1)[:,None]+(v[bix]*v[bix]).sum(1)[None]-2*v@v[bix].T,0);h=sim['selected']['h'];k=sim['selected']['k'];W=softmax(-(dist-dist.min(1,keepdims=True))/(2*h*h),axis=1)
 if k!='all':
  order=np.argsort(dist,axis=1,kind='stable');keep=np.zeros_like(W,dtype=bool);np.put_along_axis(keep,order[:,:int(k)],True,axis=1);W=np.where(keep,W,0);W/=W.sum(1,keepdims=True)
 bu=np.array([np.load(HERE/f'study1/graph_refits/draw{d:03}.npz')['B_utilities'] for d in range(200)]);u=(W@bu.T).T;u[:,bix]=bu;taskdraw[:,names.index('calibrated_similarity')]=u
 drawLL=np.empty((200,len(names),len(n)));measurement_scores=np.empty((200,len(names)))
 for d in range(200):
  for m,name in enumerate(names):
   if name.startswith('archived'):
    drawLL[d,m]=pointLL[m];continue
   lam=linkdraw[d] if name=='revised_addition_lambda' else 1.;off=np.array([r['z']*(sourcepos[d][data['by'][r['i']]['base']]+sourcepos[d][data['by'][r['j']]['base']])/2 for r in data['DH']]);eta=lam*(taskdraw[d,m,i]-taskdraw[d,m,j])+off;p=np.clip(expit(eta),1e-12,1-1e-12);drawLL[d,m]=-w*np.log(p)-(n-w)*np.log1p(-p)
  measurement_scores[d]=drawLL[d].sum(1)/n.sum()
 rng=np.random.default_rng(20261205);endpoint=np.empty((1000,len(names)));cross=np.empty_like(endpoint)
 for r in range(1000):
  weights=rng.exponential(size=len(ids));ww=weights[i]*weights[j];den=ww@n;endpoint[r]=pointLL@ww/den;cross[r]=drawLL[r%200]@ww/den
 output=[dict(model=name,point_logloss=float(pointscore[m]),endpoint_only_interval=np.percentile(endpoint[:,m],[2.5,97.5]).tolist(),measurement_only_interval=np.percentile(measurement_scores[:,m],[2.5,97.5]).tolist(),crossed_interval=np.percentile(cross[:,m],[2.5,97.5]).tolist(),scope='Frozen archived reference parameters;endpoint uncertainty only' if name.startswith('archived') else 'Selected B/A/bridge/pool uncertainty plus shared endpoints;conditional model/penalty selection') for m,name in enumerate(names)];save(HERE/'results/R1_PREDICTION_INTERVALS.json',output);np.savez_compressed(HERE/'study1/R1_UNCERTAINTY_ARRAYS.npz',names=np.array(names),endpoint_only=endpoint,measurement_only=measurement_scores,crossed=cross)
 comparisons=[('revised_addition','archived_addition'),('archived_addition_lambda','archived_addition'),('pooled','revised_addition'),('A_pool','pooled')];contrasts=[]
 for model,ref in comparisons:
  a,b=names.index(model),names.index(ref);diff=pointscore[a]-pointscore[b];dd=cross[:,a]-cross[:,b];p=(1+int(np.sum(abs(dd-diff)>=abs(diff))))/1001;contrasts.append(dict(model=model,reference=ref,loss_difference=float(diff),crossed_interval=np.percentile(dd,[2.5,97.5]).tolist(),centered_bootstrap_p=p,scope='Frozen-original reference conditional;grouped endpoint multiplier sensitivity is not exact population inference'))
 hp=holm([c['centered_bootstrap_p'] for c in contrasts])
 for c,p in zip(contrasts,hp):c['Holm4_p']=float(p)
 save(HERE/'results/FOUR_PRIMARY_SCORE_CONTRASTS.json',contrasts)
 denominator=cross[:,names.index('archived_addition')]-cross[:,names.index('archived_transfer')];closure=[]
 for m,name in enumerate(names):
  ratio=(cross[:,names.index('archived_addition')]-cross[:,m])/denominator;closure.append(dict(model=name,point=(pointscore[names.index('archived_addition')]-pointscore[m])/(pointscore[names.index('archived_addition')]-pointscore[names.index('archived_transfer')]),interval=np.percentile(ratio,[2.5,97.5]).tolist(),nonpositive_denominator_replicates=int(sum(denominator<=0)),clipped=False))
 save(HERE/'results/GAP_CLOSURE_INTERVALS.json',closure)
 # Same-source utility residual summaries;archived banks use archived measurement,not mismatched revised units.
 U=load(HERE/'study1/D_selected.json');obsnew=np.array(U['utilities']);obsold=np.array([t['archived_D'] for t in data['tasks']]);obsdraw=np.array([np.load(HERE/f'study1/graph_refits/draw{d:03}.npz')['D_utilities'] for d in range(200)]);Bmap=dict(zip(B['nodes'],B['utilities']));summed=np.array([sum(Bmap[data['single'][t['base'],f]]-Bmap[data['baseline'][t['base']]] for f in t['active']) for t in data['tasks']]);oldB=data['B']['utilities'];oldsum=np.array([sum(oldB[data['single'][t['base'],f]]-oldB[data['baseline'][t['base']]] for f in t['active']) for t in data['tasks']]);positive=np.array([sum(Bmap[data['single'][t['base'],f]]-Bmap[data['baseline'][t['base']]]>.05 for f in t['active']) for t in data['tasks']]);negative=np.array([sum(Bmap[data['single'][t['base'],f]]-Bmap[data['baseline'][t['base']]]<-.05 for f in t['active']) for t in data['tasks']]);train=np.array([t['q']<=1 for t in data['tasks']]);cuts=np.unique(np.quantile(summed[train],[.2,.4,.6,.8]));abs_cuts=np.unique(np.quantile(abs(summed[train]),[.2,.4,.6,.8]));bin_=np.digitize(summed,cuts);abin=np.digitize(abs(summed),abs_cuts);summaries=[];ledger=[]
 for m,name in enumerate(names):
  archived=name.startswith('archived');observed=obsold if archived else obsnew;res=observed-alltask[m];groups=[]
  for q in range(4):groups.append(('consequence_count',str(q),np.array([t['q']==q for t in data['tasks']])))
  for b in data['bases']:groups.append(('base',b,np.array([t['base']==b and t['q']>=2 for t in data['tasks']])))
  for key in sorted({(int(a),int(b)) for a,b in zip(positive,negative)}):groups.append(('empirical_valence_counts',str(key),(positive==key[0])&(negative==key[1])&~train))
  for k in range(len(cuts)+1):groups.append(('independent_sum_bin',str(k),(bin_==k)&~train))
  for k in range(len(abs_cuts)+1):groups.append(('absolute_independent_sum_bin',str(k),(abin==k)&~train))
  for f in data['atoms']:groups.append(('atomic_realization',str(f),np.array([f in t['active'] and t['q']>=2 for t in data['tasks']])))
  for kind,key,mask in groups:
   if not mask.any():continue
   summary=dict(model=name,group=kind,key=key,n_unique_tasks=int(mask.sum()),mean_residual=float(res[mask].mean()),MAE=float(abs(res[mask]).mean()),RMSE=float(np.sqrt(np.mean(res[mask]**2))),measurement_bank='archived' if archived else 'revised',scope='Descriptive conditional D_train targets;known q0/q1 reconstruction is not generalization')
   if not archived:summary['graph_interval_mean_residual']=np.percentile((obsdraw[:,mask]-taskdraw[:,m,mask]).mean(1),[2.5,97.5]).tolist()
   summaries.append(summary)
  for t,k in zip(data['tasks'],range(len(ids))):ledger.append(dict(model=name,task_id=t['id'],base=t['base'],q=t['q'],active=t['active'],observed=float(observed[k]),predicted=float(alltask[m,k]),residual=float(res[k]),summed_increment=float(oldsum[k] if archived else summed[k]),abs_summed_increment=float(abs(oldsum[k] if archived else summed[k])),positive_count=int(positive[k]),negative_count=int(negative[k]),measurement_bank='archived' if archived else 'revised',known_node=t['q']<=1))
 save(HERE/'results/RESIDUAL_STRATA.json',dict(rows=summaries,training_input_sum_cuts=cuts.tolist(),training_absolute_sum_cuts=abs_cuts.tolist(),cut_scope='B baseline/singleton inputs only;not fitted on D residuals;overlapping atomic groups are not independent'))
 save(HERE/'study1/ALL_TASK_RESIDUAL_LEDGER.json.gz',ledger);print('COMPLETE',flush=True)
if __name__=='__main__':main()
