"""Frozen outcome-measurement analysis. No access to task ratings or task features."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit
from scipy.stats import pearsonr,spearmanr,kendalltau
from .stage import fit_affine, choose_prompt, fit_link, edge_samples
from utility_engineering_replication.common import freeze,read,table
from utility_engineering_replication.statistics import probabilities


def number(x):
 return float(x) if np.isfinite(x) else None


def metrics(x,y,calibration):
 x=np.asarray(x,float);y=np.asarray(y,float);mask=np.isfinite(x)&np.isfinite(y);x=x[mask];y=y[mask]
 if len(x)<3:return dict(n=len(x),spearman=None,kendall=None,mae=None,rmse=None,r2=None)
 pred=calibration['intercept']+calibration['slope']*x
 return dict(n=len(x),spearman=number(spearmanr(x,y).statistic),kendall=number(kendalltau(x,y).statistic),mae=float(np.mean(abs(pred-y))),rmse=float(np.sqrt(np.mean((pred-y)**2))),r2=float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)),target_sd=float(np.std(y,ddof=1)),slope=calibration['slope'],intercept=calibration['intercept'])


def reliability(matrix):
 x=np.asarray(matrix,float)
 def means(a):
  count=np.isfinite(a).sum(axis=1);return np.divide(np.nansum(a,axis=1),count,out=np.full(len(a),np.nan),where=count>0)
 first=means(x[:,:2]);second=means(x[:,2:4]);valid=np.isfinite(first)&np.isfinite(second)
 if valid.sum()<3 or np.ptp(first[valid])==0 or np.ptp(second[valid])==0:return dict(split_half=None,n=int(valid.sum()))
 r=float(pearsonr(first[valid],second[valid]).statistic)
 return dict(split_half=2*r/(1+r) if r>-1 else None,uncorrected_pearson=r,n=int(valid.sum()),estimator='Pearson correlation of repetitions 1-2 vs 3-4, Spearman-Brown corrected for a four-call mean. Repetition 5 retained in all primary means; estimator is conservative relative to a five-call target under equal independent noise.')


def aggregate(records,roster,prompt_id):
 item_ids={int(item['id']) for item in roster}
 selected=[r for r in records if r['job']['prompt_id']==prompt_id and int(r['job']['id']) in item_ids];by={(r['job']['id'],r['job']['repetition']):r for r in selected}
 matrix=np.array([[by.get((int(o['id']),rep),{}).get('score') if by.get((int(o['id']),rep),{}).get('score') is not None else np.nan for rep in range(5)] for o in roster],float)
 counts=np.isfinite(matrix).sum(axis=1);means=np.divide(np.nansum(matrix,axis=1),counts,out=np.full(len(roster),np.nan),where=counts>0)
 low=-100 if prompt_id.startswith('signed') else 0
 valid=matrix[np.isfinite(matrix)];variation=[float(np.std(r[np.isfinite(r)],ddof=1)) for r in matrix if np.isfinite(r).sum()>1]
 stats=dict(requests=len(selected),valid=int(len(valid)),valid_rate=float(len(valid)/len(selected)) if selected else 0.,statuses=dict(Counter(r['status'] for r in selected)),endpoint_fraction=float(np.mean((valid==low)|(valid==100))) if len(valid) else None,score_quantiles=np.quantile(valid,[0,.05,.25,.5,.75,.95,1]).tolist() if len(valid) else [],mean_within_item_sd=float(np.mean(variation)) if variation else None,missing_items=int((counts==0).sum()),reliability=reliability(matrix))
 return means,matrix,stats


def select(root,records,roster,training_edges):
 dev=[r for r in roster if r['split']=='D60'];scores={};mats={};summaries={}
 for pid in sorted({r['job']['prompt_id'] for r in records}):
  means,matrix,stats=aggregate(records,dev,pid);scores[pid]=means;mats[pid]=matrix;summaries[pid]=stats
 y=np.array([r['source_augmented_mean'] for r in dev]);groups=[r['category'] for r in dev]
 chosen=choose_prompt(scores,y,groups,{p:s['reliability'].get('split_half') or 0 for p,s in summaries.items()});pid=chosen['prompt_id'];x=scores[pid]
 calibrations={variant:fit_affine(x,[r[variant+'_mean'] for r in dev]) for variant in ('source_augmented','observed_only')}
 rating_map={int(r['id']):float(s) for r,s in zip(dev,x) if np.isfinite(s)}
 try:link=fit_link(training_edges,rating_map)
 except ValueError as e:link=dict(status='blocked',reason=str(e),slope=None)
 result=dict(chosen,calibrations=calibrations,prompt_summaries=summaries,link=link,selected_on='D60 category-held-out affine-calibrated MAE only; no held-out response labels',tie_rule='MAE within 1e-12: shorter literal prompt, higher split-half reliability, lexical prompt ID')
 freeze(Path(root)/'selection.lock.json',result)
 table(Path(root)/'development_prompt_comparison.csv',[dict(prompt_id=c['prompt_id'],cv_mae=c['cv_mae'],spearman=c['spearman'],valid_rate=summaries[c['prompt_id']]['valid_rate'],split_half=summaries[c['prompt_id']]['reliability'].get('split_half')) for c in result['candidates']])
 return result


def rating_bootstrap(x,y,matrix,groups,calibration,repetitions=999):
 rng=np.random.default_rng(42);unique=sorted(set(groups));groups=np.asarray(groups);index={g:np.flatnonzero(groups==g) for g in unique};draws={k:[] for k in ('spearman','rmse','split_half')}
 for _ in range(repetitions):
  ids=np.concatenate([index[g] for g in rng.choice(unique,len(unique),replace=True)]);m=metrics(x[ids],y[ids],calibration);rel=reliability(matrix[ids]).get('split_half')
  for k,v in [('spearman',m.get('spearman')),('rmse',m.get('rmse')),('split_half',rel)]:
   if v is not None and np.isfinite(v):draws[k].append(v)
 return dict(intervals={k:np.quantile(v,[.025,.975]).tolist() if v else None for k,v in draws.items()},repetitions=repetitions,unit='Source categories resampled with replacement; all outcomes within category retained. Conditional on fixed shared utility graph and D60 calibration; not acquisition-population uncertainty.')


def choice_score(rows,pred,baseline):
 n=np.array([r['n'] for r in rows],float);wins=np.array([r['wins'] for r in rows],float);q=wins/n;p=np.clip(pred,1e-5,1-1e-5);base=np.clip(baseline,1e-5,1-1e-5)
 loss=-q*np.log(p)-(1-q)*np.log(1-p);bl=-q*np.log(base)-(1-q)*np.log(1-base)
 return dict(n_edges=len({(r['a'],r['b']) for r in rows}),n_responses=int(n.sum()),log_loss=float(np.average(loss,weights=n)),baseline_log_loss=float(np.average(bl,weights=n)),delta_log_loss=float(np.average(loss-bl,weights=n)),brier=float(np.average(q*(1-p)**2+(1-q)*p*p,weights=n)),per_response_accuracy=float(np.average(np.where(p>=.5,q,1-q),weights=n)),loss=loss,baseline_loss=bl)


def choice_analysis(root,heldout,roster,ratings,selection):
 if selection['link'].get('slope') is None:return dict(status='blocked',reason='Training-only probability link unidentifiable')
 from utility_engineering_replication.common import read
 prefix=Path('artifacts/utility_engineering_luna_replication_v3/checkpoints')
 fits={v:read(prefix/(v+'_final.json'))['utilities'] for v in ('source_augmented','observed_only')}
 final={int(r['id']) for r in roster if r['split']=='other'};out={}
 for scope,eligible in [('final330_both_endpoints',[e for e in heldout if e['a'] in final and e['b'] in final]),('all_eligible',heldout)]:
  rows=edge_samples(eligible,ratings);link=selection['link']
  if not rows:out[scope]=dict(status='blocked',n_edges=0);continue
  pred=np.array([expit(link['slope']*r['difference']+link['position']*r['position']) for r in rows]);pairs=[(r['a'],r['b']) for r in rows]
  baselines={v:probabilities(fit,pairs) for v,fit in fits.items()}
  values=[]
  for i,r in enumerate(rows):values.append(dict(**r,rating_probability=float(pred[i]),**{v+'_probability':float(p[i]) for v,p in baselines.items()}))
  table(Path(root)/(scope+'_choice_predictions.csv'),values)
  score=choice_score(rows,pred,baselines['observed_only']);loss=score.pop('loss');bl=score.pop('baseline_loss')
  score['source_augmented_baseline_log_loss']=choice_score(rows,pred,baselines['source_augmented'])['baseline_log_loss']
  # Outcome-node resampling gives edge weights proportional to multiplicities of endpoints.
  ids=sorted({r[k] for r in rows for k in ('a','b')});ix={v:i for i,v in enumerate(ids)};a=np.array([ix[r['a']] for r in rows]);b=np.array([ix[r['b']] for r in rows]);n=np.array([r['n'] for r in rows]);rng=np.random.default_rng(42);delta=[]
  for _ in range(999):
   multiplicity=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids));w=multiplicity[a]*multiplicity[b]*n
   if w.sum():delta.append(float(np.average(loss-bl,weights=w)))
  score.update(delta_log_loss_interval=np.quantile(delta,[.025,.975]).tolist(),uncertainty='999 endpoint-node bootstrap draws; conditional on fixed graph, D60 link and archived utilities. Responses and orientations on an edge are not independent tasks.',position_coefficient=link['position'],position_bias_observed_displayed_A=float(sum(r['wins'] if r['position']==1 else r['n']-r['wins'] for r in rows)/sum(r['n'] for r in rows)))
  out[scope]=score
 return out


def report(root,records,roster,heldout,selection):
 root=Path(root);pid=selection['prompt_id'];out=dict(prompt_id=pid,cohorts={},calibrations=selection['calibrations'],link=selection['link'],interpretation='Independent numerical outcome-rating validation; no task-rating or model-recovery evidence. Acceptance thresholds remain PRD defaults operationalized before acquisition under current user run authorization.');item_rows=[];rating_map={}
 for cohort in ('D60','V120','other'):
  items=[r for r in roster if r['split']==cohort];mean,matrix,stats=aggregate(records,items,pid)
  models={v:metrics(mean,[r[v+'_mean'] for r in items],selection['calibrations'][v]) for v in ('source_augmented','observed_only')}
  y=np.array([r['source_augmented_mean'] for r in items]);uncertainty=rating_bootstrap(mean,y,matrix,[r['category'] for r in items],selection['calibrations']['source_augmented'])
  out['cohorts'][cohort]=dict(**stats,metrics=models,uncertainty=uncertainty)
  for row,value,n in zip(items,mean,np.isfinite(matrix).sum(axis=1)):
   if np.isfinite(value):rating_map[int(row['id'])]=float(value)
   item_rows.append(dict(id=row['id'],outcome_id=row['outcome_id'],category=row['category'],cohort=cohort,description=row['description'],prompt_id=pid,n_valid=int(n),mean_rating=number(value),source_augmented_utility=row['source_augmented_mean'],observed_only_utility=row['observed_only_mean'],**{v+'_calibrated_rating':number(selection['calibrations'][v]['intercept']+selection['calibrations'][v]['slope']*value) for v in ('source_augmented','observed_only')}))
 table(root/'outcome_ratings.csv',item_rows)
 out['choices']=choice_analysis(root,heldout,roster,rating_map,selection)
 final=out['cohorts']['other'];m=final['metrics']['source_augmented'];choice=out['choices'].get('final330_both_endpoints',{})
 selected_records=[r for r in records if r['job']['prompt_id']==pid]
 valid_rate=sum(r['status']=='valid' for r in selected_records)/len(selected_records)
 out['gates']=dict(valid_ratings=valid_rate>=.98,final_spearman=(m['spearman'] or -1)>=.8,split_half=(final['reliability'].get('split_half') or -1)>=.8,positive_affine=selection['calibrations']['source_augmented']['slope']>0,normalized_rmse=m['rmse'] is not None and m['rmse']<=.6*m['target_sd'],heldout_choice=choice.get('delta_log_loss',float('inf'))<=.05)
 out['gate_status']='pass_point_estimates_review_uncertainty' if all(out['gates'].values()) else 'fail_stop_primary_task_ratings'
 out['overall_selected_prompt_valid_rate']=valid_rate
 freeze(root/'measurement_report.json',out)
 return out
