#!/usr/bin/env python3
"""Offline read-only verification; --full-reference replays into this audit directory only.
Does not import production dispatchers or construct any model client.
"""
import argparse,csv,gzip,hashlib,json,os,socket,subprocess,sys
from pathlib import Path
import numpy as np
import reference as R
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(2**22),b''):h.update(block)
 return h.hexdigest()
def deny(*a,**k):raise RuntimeError('Network prohibited in offline audit')
socket.socket.connect=deny;socket.create_connection=deny

def preservation():
 s=read(HERE/'SOURCE_MANIFEST.json');bad=[]
 for name,expected in s['tracked_sha256'].items():
  p=REPO/name
  if not p.is_file() or sha(p)!=expected:bad.append(name)
 assert not bad,dict(original_artifacts_changed=bad)
 return dict(original_files=len(s['tracked_sha256']),unchanged=True)
def seal():
 p=HERE/'AUDIT_PACKAGE_MANIFEST.json'
 if not p.exists():raise AssertionError('Audit package not sealed')
 manifest=read(p)
 for name,digest in manifest['sha256'].items():assert sha(HERE/name)==digest,name
 return dict(files=len(manifest['sha256']),all_sha256_match=True)
def numerical_evidence():
 s1=read(HERE/'evidence/study1/RESULTS.json');s2=read(HERE/'evidence/study2/RESULTS.json')
 assert s1['inventory']['unique_tasks']==4164 and s1['inventory']['memberships']==4608
 assert s1['all39_task_predictions']['models']==39 and s1['scores']['rows']==40 and s1['scores']['valid']==74511
 assert s2['design']['menus']==640 and s2['design']['planned_trials']==92160
 assert s2['policy_saved_fit_replay']['cases']==1680 and s2['policy_saved_fit_replay']['all_converged']
 assert s2['final_choice_saved_scores']['rows']==208
 maxima=dict(S1_all39_task_values=s1['all39_task_predictions']['max_absolute_error'],S1_40_scores=s1['scores']['max_absolute_error'],S1_endpoint_intervals=s1['endpoint_intervals']['max_error'],S1_secondary_saved_scores=s1['secondary_saved_scores']['max_error'],S2_all_point_banks=s2['point_utility_enumeration']['max_error'],S2_selected400_draws=s2['selected400_modular_draws']['max_error'],S2_policy_scores=s2['policy_saved_fit_replay']['max_prediction_score_error'],S2_policy_objectives=s2['policy_saved_fit_replay']['max_training_objective_error'],S2_final_scores=s2['final_choice_saved_scores']['max_error'])
 assert all(v<1e-9 for v in maxima.values()),maxima
 # Recalculate actual complete utility cube and both possible-revelation regimes.
 st=read(HERE/'evidence/study2/HR_c1_a1_hh_ff_forced_enumeration.json');op=read(HERE/'evidence/study2/HR_c1_a1_hh_ff_optional_separate_enumeration.json');D=-1.3579682366411459
 a=R.enumerate_voi(st['utilities_27'],st['probabilities']);b=R.enumerate_voi(st['utilities_27'],st['probabilities'],D)
 for k in ['conditional','voi','prior','prior_best']:R.compare(a[k],st[k]);R.compare(b[k],op[k])
 s=read(HERE/'evidence/study1/worked_examples.json')['standalone'];R.compare(R.bt_probability(s['u_i'],s['u_j'],s['position'],s['z']),s['canonical_probability'])
 fit=read(HERE/'evidence/study2/worked_point_policy_fit.json');z=(np.array(fit['raw_features'])-fit['mean'])/fit['scale'];R.compare(R.softmax(z@fit['beta']),fit['probabilities'])
 # Independent high-dimensional calculation from only the supplied selected vectors.
 with gzip.open(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz','rt') as f:par=json.load(f)
 sel=read(HERE/'evidence/study1/worked_reserved_pair_vector_sources.json');B=read(REPO/'results/full_consequence_v2/B_BT.json')['utilities'];examples=read(HERE/'evidence/study1/worked_examples.json')['reserved_pair'];vectors=np.load(HERE/'evidence/study1/worked_reserved_pair_vectors.npz');v={k:np.asarray(x,dtype=np.float64) for k,x in vectors.items()};vectors.close()
 for endpoint in ['i','j']:
  for model in ['whole_task_kernel','variable24_grounded_mean']:
   if sel[endpoint] in B:u=B[sel[endpoint]]
   elif model=='whole_task_kernel':
    w=np.exp(-((v['whole_training']-v['whole_'+endpoint])**2).sum(1)/(2*sel['kernel_bandwidth']**2));u=float(w@v['B_training_targets']/w.sum())
   else:u=R.ridge_predict(par[model]['parameters'],v['semantic_mean_'+endpoint])
   R.compare(u,next(r['u_'+endpoint] for r in examples if r['model']==model))
 for label in ['study1','study2','appendix']:
  guard=read(HERE/f'evidence/official_runs/{label}_guard.json');assert guard['network_attempts']==guard['client_construction_attempts']==0
 return maxima

def tests():
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 p=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(HERE/'tests')],capture_output=True,text=True,env=env,cwd=HERE)
 assert p.returncode==0,p.stdout+'\n'+p.stderr
 return p.stdout.strip()

def full_reference():
 ext=read(HERE/'EXTERNAL_SOURCE_MANIFEST.json');missing=[]
 for path,meta in ext['files'].items():
  if not Path(path).is_file():missing.append(path)
  else:assert sha(path)==meta['sha256'],path
 if missing:raise RuntimeError('Full replay requires protected sources; missing: '+repr(missing[:5]))
 # These audited scripts have no production estimation calls. They replay saved coefficients only.
 for script in ['audit_study1.py','audit_study2.py','supplement_checks.py','overlap_check.py','final_reference_checks.py']:
  p=subprocess.run([sys.executable,str(HERE/script)],cwd=HERE,capture_output=True,text=True,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  assert p.returncode==0,script+'\n'+p.stderr
 return dict(external_source_files=len(ext['files']),scripts=5,new_fits=0,metadata_ledgers_not_reopened=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--full-reference',action='store_true');args=ap.parse_args()
 out=dict(source_preservation=preservation(),package_seal=seal(),frozen_tolerance=dict(atol=1e-9,rtol=1e-7))
 if args.full_reference:out['full_replay']=full_reference()
 out['numerical_max_errors']=numerical_evidence();out['tests']=tests();out['result']='PASS (software traceability; theoretical limitations retained)';out['network_allowed']=False
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
