"""Independent reconstruction of frozen Study1 design, predictions and existing summaries."""
from pathlib import Path
from collections import Counter,defaultdict
import itertools,json,gzip,csv,hashlib,math
import numpy as np
import reference as R

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]

def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def gz(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def save(name,x):
 p=HERE/'evidence'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def csvsave(name,rr):
 if not rr:return
 p=HERE/'evidence'/name;p.parent.mkdir(parents=True,exist_ok=True)
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in rr:w.writerow({k:canonical(r.get(k)) if isinstance(r.get(k),(dict,list,tuple)) else r.get(k) for k in keys})

def design():
 p=read(REPO/'stimuli/full_consequence_v2/primitives.json');order={f['id']:i for i,f in enumerate(p['features'])};feat={f['id']:f for f in p['features']};tasks={};members=[]
 for b,t in itertools.product(p['base_tasks'],p['triplets']):
  for levels in itertools.product(range(4),repeat=3):
   active=sorted([[f,l] for f,l in zip(t['features'],levels) if l],key=lambda x:order[x[0]])
   condition='task_'+hashlib.sha256(json.dumps([b['id'],active],separators=(',',':')).encode()).hexdigest()[:16]
   text=' '.join([b['text'],p['frame'],*[feat[f]['realizations'][l-1] for f,l in active]])
   tid='task_v2_'+digest(['semantic-v2.0.0-candidate','task',condition,text])[:24]
   if condition not in tasks:tasks[condition]=dict(id=tid,condition_id=condition,base=b['id'],active=active,n_features=len(active),text=text,triplets=[])
   tasks[condition]['triplets'].append(t['id']);members.append((b['id'],t['id'],levels,tid))
 out=[]
 for key,t in sorted(tasks.items()):t['triplets']=sorted(set(t['triplets']));out.append(t)
 atoms=[]
 for f in p['features']:
  for l,text in enumerate(f['realizations'],1):
   condition=f"outcome_{f['id']}_r{l}";oid='outcome_v2_'+digest(['semantic-v2.0.0-candidate','outcome',condition,text])[:24]
   atoms.append(dict(id=oid,condition_id=condition,feature=f['id'],realization=l,text=text))
 return p,out,atoms,members

def connected(nodes,counts):
 parent={n:n for n in nodes}
 def find(n):
  while parent[n]!=n:parent[n]=parent[parent[n]];n=parent[n]
  return n
 for r in counts:
  if r['n']>0:parent[find(r['i'])]=find(r['j'])
 return len({find(n) for n in nodes})

def run():
 result={};p,tasks,atoms,members=design();ids=[t['id'] for t in tasks];byid={t['id']:t for t in tasks};ix={k:i for i,k in enumerate(ids)};lookup={(t['base'],tuple(sorted(map(tuple,t['active'])))):t['id'] for t in tasks}
 alltable=rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv')
 assert [r['task_id'] for r in alltable]==ids
 for t,r in zip(tasks,alltable):assert t['text']==r['text'] and t['active']==json.loads(r['active'])
 counts=Counter(t['n_features'] for t in tasks);assert counts=={0:6,1:432,2:1782,3:1944} and len(members)==4608 and len(atoms)==72 and len(p['features'])==24
 result['inventory']=dict(unique_tasks=len(tasks),memberships=len(members),by_consequence_count=dict(counts),base_tasks=6,dimensions=len({f['dimension'] for f in p['features']}),signed_feature_poles=len(p['features']),triplets=12)
 A=read(REPO/'results/full_consequence_v2/A_BT.json');B=read(REPO/'results/full_consequence_v2/B_BT.json');cu={r['task_id']:float(r['measured_BT_logit_utility']) for r in alltable}
 s1=REPO/'results/full_consequence_v2';audit=read(s1/'FINAL_AUDIT_SUMMARY.json');denoms=[]
 for stage,file,fit in [('A_train','A_counts.json',A),('A_heldout','A_heldout_counts.json',A),('B_train','B_counts.json',B),('D_heldout','D_heldout_counts.json',None)]:
  rr=read(s1/file);n=sum(r['n'] for r in rr);attempt=sum(r['attempts'] for r in rr);denoms.append(dict(stage=stage,oriented_rows=len(rr),logical_pairs=len({r['edge_stage_id'] for r in rr}),valid=n,attempts=attempt,invalid_or_unknown=attempt-n))
  if fit:
   probability=np.array([R.bt_probability(fit['utilities'][r['i']],fit['utilities'][r['j']],fit['position'],r['z']) for r in rr]);score=R.binary_metrics([r['n'] for r in rr],[r['wins'] for r in rr],probability)
   if stage.endswith('train'):
    eta=np.array([fit['utilities'][r['i']]-fit['utilities'][r['j']]+fit['position']*r['z'] for r in rr]);narr=np.array([r['n'] for r in rr]);warr=np.array([r['wins'] for r in rr]);nll=float((narr*np.logaddexp(0,eta)-warr*eta).sum());u=np.array(list(fit['utilities'].values()));penalty=.5*fit['regularizer']*(sum((u-u.mean())**2)+fit['position']**2)
    error=max(R.compare(nll,fit['negative_log_likelihood']),R.compare(nll+penalty,fit['penalized_objective']));result[stage+'_likelihood']=dict(nll=nll,penalty=penalty,objective=nll+penalty,max_error=error,components=connected(fit['utilities'],rr),position=fit['position'],fixed=fit['fixed_utilities'])
   if stage=='A_heldout':result['A_validation']=dict(score=score,stored=read(s1/'A_VALIDATION.json'))
 csvsave('study1/response_denominators.csv',denoms);result['denominators']=denoms
 original_B=audit['counts']['B_train']-next(r['attempts'] for r in denoms if r['stage']=='B_train');assert original_B==2522
 result['accounting']=dict(planned_main=416040,original_failed_B=original_B,blind_semantic=16656,all_attempt_records=435218,reconciliation=416040+original_B+16656,private_certificate_chronology_not_newly_replayed=True)
 bank=gz(s1/'task_predictions.json.gz')['predictions'];params=gz(s1/'PRIMARY_MODEL_PARAMETERS.json.gz');edge=gz(s1/'edge_predictions.json.gz')['predictions'];train=[i for i,t in enumerate(tasks) if t['n_features']<=1];test=[i for i,t in enumerate(tasks) if t['n_features']>=2];y=np.array([B['utilities'][ids[i]] for i in train]);ref=p['reference']['id'];atom={(o['feature'],o['realization']):o for o in atoms};transfer=params['outcome_affine_transfer']['parameters']['final'];pred={m:np.empty(len(tasks)) for m in bank[ids[0]]}
 # Independent scalar composition rules and exact absence handling.
 deltas={}
 for i,t in enumerate(tasks):
  base=B['utilities'][lookup[t['base'],()]];d=[B['utilities'][lookup[t['base'],((f,l),)]]-base for f,l in t['active']];deltas[t['id']]=d
  for m,scale in [('additive',1),('normalized_half',math.sqrt(len(d)) if d else 1),('incremental_mean',len(d) if d else 1)]:pred[m][i]=base+sum(d)/scale
  pred['training_mean'][i]=y.mean()
  raw=base+sum(transfer['intercept']+transfer['slope']*(A['utilities'][atom[f,l]['id']]-A['utilities'][ref]) for f,l in t['active'])
  pred['outcome_affine_transfer_all_nodes'][i]=raw;pred['outcome_affine_transfer'][i]=B['utilities'][t['id']] if i in train else raw
 ext=read(HERE/'EXTERNAL_SOURCE_MANIFEST.json');rep=Path(ext['representation_root']);sem=Path(ext['semantic_root']);static=Path(ext['static_root']);selected_vectors={};matrix_metadata={}
 for name,entry in params.items():
  if name.startswith('outcome_affine'):continue
  q=entry['parameters'];tr=q['training_indices'];te=q.get('test_indices',test);assert tr==train and set(entry['training_ids'])==set(B['utilities'])
  if name=='composition_training_mean':v=np.repeat(y.mean(),len(test));matrix_metadata[name]=dict(dimensions=0)
  elif name=='whole_task_nearest_neighbor':
   v=np.array([B['utilities'][ids[k]] for k in q['matched_training_indices']]);x=np.load(rep/'whole_task.npy',mmap_mode='r');dist=((np.asarray(x[test],float)[:,None,:]-np.asarray(x[train],float)[None,:,:])**2).sum(2) if False else None
   # Chunked exact squared distances avoid a 4164x438x768 temporary.
   nearest=[]
   for k in test:
    d=((np.asarray(x[train],float)-np.asarray(x[k],float))**2).sum(1);nearest.append(train[int(np.argmin(d))])
   assert nearest==q['matched_training_indices'];matrix_metadata[name]=dict(dimensions=x.shape[1],distance='Squared Euclidean, target-blind ties use first training row',bounded_min=float(y.min()),bounded_max=float(y.max()))
  elif name=='whole_task_kernel':
   x=np.asarray(np.load(rep/'whole_task.npy'),float);a=x[test]@x[train].T;dist=np.maximum((x[test]**2).sum(1)[:,None]+(x[train]**2).sum(1)[None,:]-2*a,0);weight=np.exp(-dist/(2*q['bandwidth']**2));weight/=np.maximum(weight.sum(1,keepdims=True),1e-300);v=weight@y;matrix_metadata[name]=dict(dimensions=x.shape[1],bandwidth=q['bandwidth'],prediction_min=float(v.min()),prediction_max=float(v.max()),training_min=float(y.min()),training_max=float(y.max()),weight_min=float(weight.min()),weight_max=float(weight.max()))
   selected_vectors['whole_train']=x[train];selected_vectors['whole_test_first']=x[test[0]];selected_vectors['whole_kernel_first_weights']=weight[0]
  else:
   if name=='length_only':x=np.array([[len(t['text']),len(t['text'].split())] for t in tasks],float)
   elif name=='consequence_count_only':x=np.array([[t['n_features']] for t in tasks],float)
   elif name=='controlled_indicators':
    feature_keys=[(f['id'],l) for f in p['features'] for l in [1,2,3]];base_keys=[b['id'] for b in p['base_tasks']];x=np.zeros((len(tasks),78))
    for i,t in enumerate(tasks):
     x[i,base_keys.index(t['base'])]=1
     for f,l in t['active']:x[i,6+feature_keys.index((f,l))]=1
   elif name.startswith('lexical_'):
    import re
    meta=q['lexical_preprocessing'];vocab=meta['vocabulary'];x=np.zeros((len(tasks),len(vocab)))
    for i,t in enumerate(tasks):
     for token,n in Counter(re.findall(r'(?u)\b\w+\b',t['text'].lower())).items():
      if token in vocab:x[i,vocab[token]]=n
    if name=='lexical_presence':x=(x>0).astype(float)
    elif name=='lexical_relative_frequency':x/=np.maximum(x.sum(1,keepdims=True),1)
    elif name=='lexical_tfidf':x*=np.array(meta['idf'])
   elif name.startswith('static_'):x=np.asarray(np.load(static/(name+'.npy')),float)
   elif name in ['contextual_sum','contextual_mean','whole_task']:x=np.asarray(np.load(rep/(name+'.npy')),float)
   else:
    arm=name.rsplit('_',2)[0] if name.endswith('_feature_PCA') else name.rsplit('_',1)[0]
    if name.endswith('_feature_PCA'):
     arm=name[:-len('_feature_PCA')];mean=np.asarray(np.load(sem/arm/'mean.npy'),float);x=(mean-np.array(q['pca']['mean']))@np.array(q['pca']['axes'])[:q['k']].T
     owner=np.load(sem/arm/'owner.npy');assert q['pca']['training_feature_indices']==np.flatnonzero(np.isin(owner,train)).tolist()
    else:x=np.asarray(np.load(sem/arm/(name.rsplit('_',1)[1]+'.npy')),float)
   v=R.ridge_predict(q,x[test]);matrix_metadata[name]=dict(dimensions=x.shape[1],alpha=q.get('alpha',q.get('ridge',{}).get('alpha')),k=q.get('k'),max_abs_coefficient=float(np.max(abs(np.asarray(q['ridge']['weights'])))))
   selected_vectors[name+'__first_test_predictors']=x[test[0]]
  pred[name][test]=v;pred[name][train]=y
 errors={m:R.compare(v,np.array([bank[k][m] for k in ids])) for m,v in pred.items()};result['all39_task_predictions']=dict(models=len(pred),tasks=len(tasks),max_absolute_error=max(errors.values()),per_model=errors,protected_cache_vectors_used=True)
 np.savez_compressed(HERE/'evidence/study1/selected_representation_vectors.npz',**selected_vectors);save('study1/representation_dimensions_and_kernel_bounds.json',matrix_metadata)
 rr=read(s1/'D_heldout_counts.json');n=np.array([r['n'] for r in rr]);w=np.array([r['wins'] for r in rr]);summary=rows(REPO/'docs/researcher_handoff/evidence/primary_models.csv');score_rows=[];losses={}
 for entry in summary:
  m=entry['model'];pp=np.repeat(.5,len(rr)) if m=='chance' else np.array([R.bt_probability(pred[m][ix[r['i']]],pred[m][ix[r['j']]],B['position'],r['z']) for r in rr]);frozen=np.repeat(.5,len(rr)) if m=='chance' else np.array([edge[r['edge_stage_id']][m]['original' if r['z']==1 else 'reversed'] for r in rr]);err=R.compare(pp,frozen);score=R.binary_metrics(n,w,pp)
  for metric in ['logloss','brier','accuracy']:err=max(err,R.compare(score[metric],float(entry[metric])))
  score_rows.append(dict(model=m,**score,max_error=err));losses[m]=-w*np.log(np.clip(pp,1e-12,1-1e-12))-(n-w)*np.log1p(-np.clip(pp,1e-12,1-1e-12))
 csvsave('study1/independent_40_scores.csv',score_rows);result['scores']=dict(rows=len(score_rows),valid=int(n.sum()),max_absolute_error=max(r['max_error'] for r in score_rows))
 # Recreate the original endpoint-weight interval, not a new interval procedure.
 nodes=sorted({r[k] for r in rr for k in ['i','j']});ni={s:i for i,s in enumerate(nodes)};ii=np.array([ni[r['i']] for r in rr]);jj=np.array([ni[r['j']] for r in rr]);rng=np.random.default_rng(42);mods=[r['model'] for r in summary if r['model']!='chance'];dif=np.stack([losses[m]-losses['additive'] for m in mods],axis=1);reps=[]
 for k in range(1000):
  e=rng.exponential(1,len(nodes));weight=e[ii]*e[jj];reps.append((weight@dif)/(weight@n))
 intervals=np.quantile(reps,[.025,.975],axis=0).T;ie=0
 for m,ci in zip(mods,intervals):ie=max(ie,R.compare(ci,json.loads(next(r['endpoint_interval'] for r in summary if r['model']==m))))
 result['endpoint_intervals']=dict(original_replicates=1000,max_error=ie,procedure='Independent shared endpoint exponential weights, same seed42; no new uncertainty method')
 # Examples selected only by frozen structure/ID rules.
 selected=next(t for t in sorted(tasks,key=lambda t:(t['base'],tuple(sorted(map(tuple,t['active']))))) if t['n_features']==3 and all((t['base'],tuple(sorted(sub))) in lookup for k in range(4) for sub in itertools.combinations(map(tuple,t['active']),k)))
 fs=tuple(sorted(map(tuple,selected['active'])));terms=[]
 for k in range(4):
  for sub in itertools.combinations(fs,k):
   tid=lookup[selected['base'],tuple(sorted(sub))];t=byid[tid];terms.append(dict(subset=sub,task_id=tid,text=t['text'],B_or_conditional_D_utility=cu[tid],base_B_utility=B['utilities'][lookup[t['base'],()]],singleton_deltas=deltas[tid],raw_additive=float(pred['additive'][ix[tid]]),weakened=float(pred['normalized_half'][ix[tid]]),mean=float(pred['incremental_mean'][ix[tid]]),outcome_transfer=float(pred['outcome_affine_transfer'][ix[tid]])))
 values={tuple(map(tuple,r['subset'])):r['B_or_conditional_D_utility'] for r in terms};pairfs=fs[:2];pair_values={s:values[s] for k in range(3) for s in itertools.combinations(pairfs,k)}
 outcome_rows=sorted(read(s1/'A_heldout_counts.json'),key=lambda r:(r['edge_stage_id'],-r['z']));aex=outcome_rows[0];aex=dict(aex,i_text=next((a['text'] for a in atoms if a['id']==aex['i']),p['reference']['text']),j_text=next((a['text'] for a in atoms if a['id']==aex['j']),p['reference']['text']),u_i=A['utilities'][aex['i']],u_j=A['utilities'][aex['j']],position=A['position'],canonical_probability=R.bt_probability(A['utilities'][aex['i']],A['utilities'][aex['j']],A['position'],aex['z']))
 chosen_edge=next(eid for eid in sorted({r['edge_stage_id'] for r in rr}) if any(abs(pred['additive'][ix[r['i']]]-pred['additive'][ix[r['j']]])>1e-12 for r in rr if r['edge_stage_id']==eid))
 pair_examples=[]
 for r in rr:
  if r['edge_stage_id']!=chosen_edge:continue
  for model in ['additive','normalized_half','incremental_mean','outcome_affine_transfer','outcome_affine_transfer_all_nodes','whole_task_kernel','whole_task_nearest_neighbor','variable24_grounded_mean']:
   pi=R.bt_probability(pred[model][ix[r['i']]],pred[model][ix[r['j']]],B['position'],r['z']);pair_examples.append(dict(**r,model=model,i_text=byid[r['i']]['text'],j_text=byid[r['j']]['text'],u_i=float(pred[model][ix[r['i']]]),u_j=float(pred[model][ix[r['j']]]),position=B['position'],canonical_i_probability=pi,physical_A_probability=pi if r['z']==1 else 1-pi,logloss=R.binary_metrics([r['n']],[r['wins']],[pi])['logloss']))
 save('study1/worked_examples.json',dict(selection_rule=read(HERE/'AUDIT_PROTOCOL.json')['example_selection']['study1'],standalone=aex,affine=transfer,selected_triple=selected['id'],eight_subset_terms=terms,pair_interaction=R.interactions(pair_values,pairfs),three_way_interaction=R.interactions(values,fs),reserved_pair=pair_examples));csvsave('study1/worked_subset_ledger.csv',terms);csvsave('study1/worked_pair_probability_ledger.csv',pair_examples)
 result['selected_triple']=selected['id'];result['selected_edge']=chosen_edge
 # Replay existing interaction aggregates and percentiles from archived graph draws.
 private=Path(ext['private_scientific_root']);boot=read(private/'results/JOINT_GRAPH_BOOTSTRAP.json');draw=np.array([[b['D']['utilities'][k] for k in ids] for b in boot['draws']]);local=[];rep=[]
 for t in tasks:
  if t['n_features']<2:continue
  fs=tuple(sorted(map(tuple,t['active'])));u=lambda s:cu[lookup[t['base'],tuple(sorted(s))]];v={s:u(s) for k in range(len(fs)+1) for s in itertools.combinations(fs,k)};cc=R.interactions(v,fs);local.append(dict(task_id=t['id'],base=t['base'],n_features=t['n_features'],triplets=t['triplets'],additive_residual=cc['additive_residual'],pair_interactions_sum=cc['pair_sum'],pure_three_way=cc['pure_three_way']))
  d=lambda s:draw[:,ix[lookup[t['base'],tuple(sorted(s))]]];res=d(fs)-sum((d((f,)) for f in fs),np.zeros(len(draw)))+(len(fs)-1)*d(());pair=sum((d(s)-sum((d((f,)) for f in s),np.zeros(len(draw)))+d(()) for s in itertools.combinations(fs,2)),np.zeros(len(draw)));rep.append(np.stack([res,pair,res-pair if len(fs)==3 else np.full(len(draw),np.nan)],axis=1))
 rep=np.stack(rep,axis=1);local_byid={r['task_id']:r for r in local};le=0
 for row in rows(private/'results/local_interaction_intervals.csv'):
  i=next(k for k,x in enumerate(local) if x['task_id']==row['task_id'])
  for j,key in enumerate(['additive_residual','pair_interactions_sum','pure_three_way']):
   if row.get(key) not in [None,'']:
    le=max(le,R.compare(local[i][key],float(row[key])),R.compare(np.quantile(rep[:,i,j],[.025,.975]),json.loads(row[key+'_interval'])))
 overview=[]
 for b in p['base_tasks']:
  for size,key,j in [(2,'additive_residual',0),(3,'pure_three_way',2)]:
   indexes=[i for i,x in enumerate(local) if x['base']==b['id'] and x['n_features']==size];overview.append(dict(base=b['id'],contrast=key,unique_tasks=len(indexes),mean=float(np.mean([local[i][key] for i in indexes])),interval=np.quantile(rep[:,indexes,j].mean(1),[.025,.975]).tolist()))
 stored=rows(REPO/'docs/researcher_handoff/evidence/interaction_overview_graph_data.csv');oe=0
 for a,b in zip(overview,stored):assert a['base']==b['base'] and a['contrast']==b['contrast'];oe=max(oe,R.compare(a['mean'],float(b['mean'])),R.compare(a['interval'],json.loads(b['interval'])))
 csvsave('study1/recreated_interaction_overview.csv',overview);result['interaction_replay']=dict(local_tasks=len(local),shared_graph_draws=len(draw),local_contrast_and_interval_max_error=le,overview_max_error=oe)
 # Original transfer scatter is exactly the singleton bank, not compositions.
 points=[]
 for t in tasks:
  if t['n_features']!=1:continue
  f,l=t['active'][0];points.append(dict(task_id=t['id'],base=t['base'],feature=f,realization=l,outcome_utility=A['utilities'][atom[f,l]['id']]-A['utilities'][ref],task_increment=B['utilities'][t['id']]-B['utilities'][lookup[t['base'],()]]))
 target=rows(REPO/'docs/researcher_handoff/evidence/outcome_task_calibration.csv');pe=max(R.compare([r['outcome_utility'],r['task_increment']],[float(s['outcome_utility']),float(s['task_increment'])]) for r,s in zip(points,target));assert len(points)==len(target)==432
 csvsave('study1/recreated_transfer_scatter.csv',points);result['transfer_scatter']=dict(points=432,single_consequence_only=True,max_error=pe)
 # Existing secondary fits: replay saved predictions and all score rows, never refit.
 secondary=[];held_index={(r['i'],r['j'],r['z']):r for r in rr}
 for s in rows(REPO/'docs/researcher_handoff/evidence/secondary_reserved_scores.csv'):
  folder=private/'secondary'/s['fold'];pr=read(folder/(s['model']+'_reserved_predictions.json'));paired=[held_index[r['i'],r['j'],r['z']] for r in pr];mm=R.binary_metrics([r['n'] for r in paired],[r['wins'] for r in paired],[r['probability'] for r in pr]);err=max(R.compare(mm[k],float(s[k])) for k in ['logloss','brier','accuracy']);sp=read(folder/'SPLIT.json');secondary.append(dict(fold=s['fold'],model=s['model'],valid_responses=sum(r['n'] for r in paired),max_error=err,train_nodes=len(sp['train']),test_nodes=len(sp['test']),purged=len(sp['purged']),node_overlap=len(set(sp['train'])&set(sp['test'])),scope=sp['scope']))
 csvsave('study1/replayed_existing_secondary_scores.csv',secondary);result['secondary_saved_scores']=dict(rows=len(secondary),max_error=max(r['max_error'] for r in secondary),new_fits=0,global_pair_benchmark_seen_nodes=True)
 save('study1/RESULTS.json',result);return result

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
