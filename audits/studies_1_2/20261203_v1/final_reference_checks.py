"""Independent closed-form transfer, selected point-policy and vector replay. No fitting."""
import numpy as np
import reference as R
from audit_study1 import HERE,REPO,read,rows,gz,save,design

def run():
 rr=rows(HERE/'evidence/study1/recreated_transfer_scatter.csv');x=np.array([float(r['outcome_utility']) for r in rr]);y=np.array([float(r['task_increment']) for r in rr]);gamma=float(((x-x.mean())*(y-y.mean())).sum()/((x-x.mean())**2).sum());eta=float(y.mean()-gamma*x.mean());p=read(HERE/'evidence/study1/worked_examples.json')['affine'];err=R.compare([eta,gamma],[p['intercept'],p['slope']]);save('study1/closed_form_transfer.json',dict(intercept=eta,slope=gamma,max_error=err,method='Covariance/variance OLS identity on the original432 calibration points; no new calibration or selection'))
 primitive,tasks,atoms,_=design();a=read(REPO/'results/full_consequence_v2/A_BT.json')['utilities'];terms=[]
 for feature in [('A+',1),('S-',1),('T+',1)]:
  o=next(o for o in atoms if (o['feature'],o['realization'])==feature);v=a[o['id']]-a[primitive['reference']['id']];terms.append(dict(**o,A_reference_centered=v,mapped_increment=eta+gamma*v))
 save('study1/worked_transfer_source_values.json',terms)
 main=REPO/'artifacts/information_seeking/main_20261202_v1';policy=read(main/'INFORMATION_MODELS.json');example=read(HERE/'evidence/study2/HR_c1_a1_hh_ff_forced_enumeration.json');point=np.array(example['predictors']);names=['activity','H','R'];raw=np.array([np.r_[np.eye(6)[['activity','U','P','H','T','R'].index(c)],np.eye(3)[i,:2],point[i]] for i,c in enumerate(names)]);columns=policy['columns']['combined'];fit=read(main/'analysis/information_fits_and_predictions/primary_point__forced__pair_HR__combined_fit.json');z=(raw[:,columns]-fit['mean'])/fit['scale'];logits=z@np.array(fit['beta']);q=R.softmax(logits);n=read(HERE/'evidence/study2/worked_uncertainty_policy_fit.json')['observed_counts'];loss=float(-np.dot(n,np.log(q))/sum(n));save('study2/worked_point_policy_fit.json',dict(columns=[policy['feature_names'][c] for c in columns],raw_features=raw[:,columns].tolist(),mean=fit['mean'],scale=fit['scale'],beta=fit['beta'],standardized=z.tolist(),logits=logits.tolist(),probabilities=q.tolist(),observed_counts=n,logloss=loss,source_fit='primary_point__forced__pair_HR__combined_fit.json',order=names))
 # Verify selected high-dimensional vectors against archived task values using independent math.
 v={k:np.asarray(a,dtype=np.float64) for k,a in np.load(HERE/'evidence/study1/worked_reserved_pair_vectors.npz').items()};par=gz(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz');sel=read(HERE/'evidence/study1/worked_reserved_pair_vector_sources.json');B=read(REPO/'results/full_consequence_v2/B_BT.json')['utilities'];h=sel['kernel_bandwidth'];errors=[]
 for model in ['whole_task_kernel','variable24_grounded_mean']:
  for endpoint in ['i','j']:
   node=sel[endpoint]
   if node in B:u=B[node]
   elif model=='whole_task_kernel':
    weights=np.exp(-np.sum((v['whole_training']-v['whole_'+endpoint])**2,axis=1)/(2*h*h));u=float(weights@v['B_training_targets']/weights.sum())
   else:u=float(R.ridge_predict(par[model]['parameters'],v['semantic_mean_'+endpoint]))
   target=next(r['u_'+endpoint] for r in read(HERE/'evidence/study1/worked_examples.json')['reserved_pair'] if r['model']==model);errors.append(R.compare(u,target))
 out=dict(transfer_closed_form_max_error=err,worked_highdim_vector_max_error=max(errors),point_policy_probabilities=q.tolist(),point_policy_logloss=loss);save('final_reference_checks.json',out);return out
if __name__=='__main__':import json;print(json.dumps(run()))
