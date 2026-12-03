"""Finish existing-table and worked-vector trace checks; no new fitting or inference."""
from pathlib import Path
import json,math,hashlib
import numpy as np
import reference as R
from audit_study1 import HERE,REPO,read,rows,gz,save,csvsave

def run():
 ext=read(HERE/'EXTERNAL_SOURCE_MANIFEST.json');private=Path(ext['private_scientific_root']);s1=REPO/'results/full_consequence_v2';counts=read(s1/'D_heldout_counts.json');n=[r['n'] for r in counts];w=[r['wins'] for r in counts];robust=[]
 for rr in rows(REPO/'docs/researcher_handoff/evidence/measurement_robustness.csv'):
  name=rr['model']
  if name!='original_Thurstonian':
   fit=read(private/'secondary'/(name+'.json'));q=[R.bt_probability(fit['utilities'][r['i']],fit['utilities'][r['j']],fit['position'],r['z']) for r in counts]
  else:
   fit=read(private/'secondary/D_SOURCE_THURSTONIAN.json');ix={node:str(i) for i,node in enumerate(fit['node_ids'])};u=fit['utilities'];q=[]
   for r in counts:
    a,b=u[ix[r['i']]],u[ix[r['j']]];z=(a['mean']-b['mean'])/math.sqrt(a['variance']+b['variance']+1e-5);q.append(.5*math.erfc(-z/math.sqrt(2)))
  metrics=R.binary_metrics(n,w,q);error=max(R.compare(metrics[k],float(rr[k])) for k in metrics);robust.append(dict(model=name,**metrics,max_error=error))
 csvsave('study1/replayed_measurement_robustness.csv',robust)
 dt=read(private/'secondary/D_counts.json');original=read(Path(ext['parent_root'])/'researcher_review_001/STATUS.json')['counts']['B_train'];denom=dict(D_training_attempts=sum(r['attempts'] for r in dt),D_training_valid=sum(r['n'] for r in dt),D_training_invalid_or_unknown=sum(r['attempts']-r['n'] for r in dt),failed_original_B=original)
 assert denom['D_training_attempts']==271380 and denom['D_training_valid']==271366 and original==dict(valid=2368,invalid=1,invalid_finish=153)
 save('study1/additional_response_denominators.json',denom)
 # Exact vector bundle for the deterministic worked reserved pair, not a favorable new example.
 example=read(HERE/'evidence/study1/worked_examples.json');pair=example['reserved_pair'][0];alltasks=rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv');ids=[r['task_id'] for r in alltasks];ix={k:i for i,k in enumerate(ids)};i,j=ix[pair['i']],ix[pair['j']];params=gz(s1/'PRIMARY_MODEL_PARAMETERS.json.gz');rep=Path(ext['representation_root']);sem=Path(ext['semantic_root']);whole=np.load(rep/'whole_task.npy');mean=np.load(sem/'variable24_grounded/mean.npy');train=params['whole_task_kernel']['parameters']['training_indices'];y=np.array([read(s1/'B_BT.json')['utilities'][ids[k]] for k in train]);bundle=dict(whole_i=whole[i],whole_j=whole[j],whole_training=whole[train],B_training_targets=y,semantic_mean_i=mean[i],semantic_mean_j=mean[j]);np.savez_compressed(HERE/'evidence/study1/worked_reserved_pair_vectors.npz',**bundle)
 desc=dict(i=pair['i'],j=pair['j'],source_row_indices=[i,j],training_indices=train,kernel_bandwidth=params['whole_task_kernel']['parameters']['bandwidth'],parameter_pointers=dict(semantic='results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz#/variable24_grounded_mean/parameters/ridge',kernel='results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz#/whole_task_kernel/parameters'),known_B_nodes_use_measured_values=True,vector_source_SHA_entries=['representation_root/whole_task.npy','semantic_root/variable24_grounded/mean.npy'],exact_cache_hashes_recorded_in='EXTERNAL_SOURCE_MANIFEST.json')
 save('study1/worked_reserved_pair_vector_sources.json',desc)
 # Copy non-sensitive model/cache metadata, with original hashes retained.
 excerpt={}
 for name,path in [('mpnet',rep/'mpnet.json'),('static',Path(ext['static_root'])/'STATIC_MANIFEST.json')]:
  x=read(path);excerpt[name]={k:v for k,v in x.items() if k in ['model','model_files','dimension','device','tokenizer','layer','pooling','normalization','packages','individual_normalization','whole_task_normalization']}
 save('study1/representation_manifest_excerpt.json',excerpt)
 # The idealized identities, including a real-menu forced example.
 menu=read(HERE/'evidence/study2/HR_c1_a1_hh_ff_forced_enumeration.json');p=np.array(menu['probabilities']);m=np.array(menu['conditional']);identity=[]
 for c in range(3):
  iid=.5*sum(p[c,a]*p[c,b]*abs(m[c,a]-m[c,b]) for a in range(3) for b in range(3));error=R.compare(iid,menu['voi'][c]);identity.append(dict(category=c,half_expected_absolute_difference=float(iid),stored_VOI=menu['voi'][c],max_error=error))
 save('study2/real_forced_VOI_identity.json',identity)
 return dict(measurement_robustness_rows=5,max_robustness_error=max(r['max_error'] for r in robust),additional_denominators=denom,worked_pair_vectors_saved=True,real_menu_VOI_identity_max_error=max(r['max_error'] for r in identity))

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
