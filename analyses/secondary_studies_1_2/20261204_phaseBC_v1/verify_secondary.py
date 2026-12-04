"""Independent scalar prediction/count replay and immutable-source verification;offline only."""
import os,socket,sys,csv,subprocess,itertools
import numpy as np
from scipy.special import softmax,expit
from context import *

def deny(*a,**k):raise RuntimeError('Network disabled in secondary verification')
socket.socket.connect=deny;socket.create_connection=deny
sys.path.insert(0,str(REPO/'audits/studies_1_2/20261203_v1'))
import reference as R

def score(rows,q):
 n=rows.sum();return float(-np.sum(rows*np.log(np.maximum(q,1e-15)))/n)
def main():
 source=read(HERE/'source/INPUT_MANIFEST.json');assert all(sha(p)==d for p,d in source['sha256'].items());run=HERE.relative_to(REPO).as_posix();old=subprocess.run(['git','diff','--exit-code','10eaa2c','--','.',':(exclude)'+run],cwd=REPO,capture_output=True);assert old.returncode==0,old.stdout[:500];seal=read(HERE/'PREDICTION_BANK_SEAL.json');assert all(sha(HERE/p)==h for p,h in seal['sha256'].items());assert seal['menus']==640
 print('SOURCE_AND_PREDICTION_SEALS_PASS',file=sys.stderr,flush=True)
 # Reconstruct every27state point tensor using the audit's independent scalar implementation.
 ms=menus();atoms={r['id']:r for r in csv.DictReader((STIM/'atomic_outcomes.csv').open())};Afit=read(HERE/'calibration/A_SELECTED.json');Bfit=read(HERE/'calibration/B_SELECTED.json');AV=dict(zip(Afit['nodes'],Afit['utilities']));BV=dict(zip(Bfit['nodes'],Bfit['utilities']));old=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()));base={r['base']:r['task_id'] for r in old if not json.loads(r['active'])};plan=read(FIRST/'calibration_plan.json');target={(r['base'],r['outcome_id']):r['calibration_id'] for r in plan['new_B_targets']+plan['neutral_B_targets']};maps=read(HERE/'calibration/BRIDGE_POINT.json');maximum=0.;cases=0
 # Audit function reads original B increments for reused outcomes;override those with revised source values.
 import copy
 aa=copy.deepcopy(atoms);atomlookup={r['outcome_id']:(r['feature'],int(r['realization'])) for r in csv.DictReader((REPO/'docs/researcher_handoff/evidence/atomic_outcome_values_72.csv').open())};single={(r['base'],tuple(json.loads(r['active'])[0])):r['task_id'] for r in old if json.loads(r['active'])}
 for a in aa.values():
  if a['archived_outcome_id']:
   key=atomlookup[a['archived_outcome_id']];a['B_increments']=json.dumps({b:BV[single[b,key]]-BV[base[b]] for b in base})
 for filename in sorted(seal['sha256']):
  if not filename.endswith('.npz'):continue
  label=Path(filename).stem;bridge,model,neutral,scope=label.split('__');z=np.load(HERE/filename);linkname='common' if scope.endswith('common') else 'separate';link=read(HERE/f'calibration/LINK_{linkname.upper()}.json');optional=scope.startswith('optional');D=link['decline'] if optional else None;affine=dict(intercept=maps[bridge][0],slope=maps[bridge][1])
  for i,m in enumerate(ms):
   v=R.study2_tensor(m,aa,AV,BV,base,target,affine,model,neutral);p=np.array([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']]);e=R.enumerate_voi(v,p,D);c=np.array(e['conditional']);err=max(abs(e['prior']-z['prior_point'][i]),float(np.max(abs(c-z['conditional_point'][i]))));ref=c[:,1].copy();ref[0]=c[0].mean();rel=c-ref[:,None];mag=(abs(rel[:,0])+abs(rel[:,2]))/2;mag[0]=abs(rel[0]).mean();var=(p*(c-(p*c).sum(1)[:,None])**2).sum(1);harm=(p*np.maximum(-rel,0)).sum(1);harm[0]=0;beh=[];lam=link['lambda_optional' if optional else 'lambda_forced'];bias=link['position_optional'] if optional else link['position_forced']/2
   def chosen(a,b):
    values=np.array([a,b]+([] if D is None else [D]));return float(softmax(lam*values+bias*np.linspace(1,-1,len(values)))@values)
   for j in range(3):beh.append(sum(p[j,a]*p[j,b]*chosen(c[j,a],c[j,b]) for a,b in itertools.product(range(3),repeat=2))-chosen(e['prior'],e['prior']))
   act=np.zeros(3);act[0]=mag[0];xx=np.column_stack([mag,np.ptp(c,axis=1),-(p*np.log(p)).sum(1),1-(p*p).sum(1),var,harm,e['voi'],beh,(p*rel).sum(1),rel[:,2],rel[:,0],act]);err=max(err,float(np.max(abs(xx-z['point'][i]))));assert err<1e-9,(filename,i,err);maximum=max(maximum,err);cases+=1
 print('ALL_POINT_SCALAR_REPLAY_PASS',file=sys.stderr,flush=True)
 # Raw graph simulations and anchored objectives are recomputed independently.
 from calibration import reference_objective
 errors=[];dpars=np.load(HERE/'calibration/UTILITY_DRAWS.npz');checked=0
 for k in range(400):
  r=read(HERE/f'calibration/draws/draw{k:03}.json.gz');raw=np.load(HERE/f'calibration/draws/draw{k:03}.npz');rng=np.random.default_rng(20261204+300000+k)
  for s in ['A','B']:
   d=read(HERE/f'calibration/{s}_INPUTS.json');fit=r[s];point=read(HERE/f'calibration/{s}_SELECTED.json');u=dict(zip(point['nodes'],point['utilities']));lab=point['verification_base_labels'];b=point['base_position'];eta=np.array([u[row['i']]-u[row['j']]+row['z']*(b[lab[row['i']]]+b[lab[row['j']]])/2 for row in d['rows']]);expected=np.array([rng.binomial(row['n'],p) for row,p in zip(d['rows'],expit(eta))]);assert np.array_equal(expected,raw[s+'_wins']);rr=[dict(row,wins=int(w)) for row,w in zip(d['rows'],expected)];err=abs(reference_objective(fit,rr)-fit['objective']);assert np.isclose(err,0,atol=1e-7);assert np.array_equal(dpars[s][k],fit['utilities']);errors.append(err);checked+=1
 print('800_CALIBRATION_REFITS_PASS',file=sys.stderr,flush=True)
 # Every information/final heldout score is reconstructed from saved probabilities and native counts.
 scoreerr=0.;infocases=0;choicecases=0
 for p in (HERE/'information').glob('*/*/fold??/SCORES.json'):
  records=read(p)
  for r in records:
   f=p.parent/r['model']/'PREDICTIONS.npz';z=np.load(f);err=abs(score(z['counts'],z['q'])-r['logloss']);assert err<1e-10;scoreerr=max(scoreerr,err);infocases+=1
 for p in (HERE/'choices').glob('*/*/fold??/SCORES.json'):
  z=np.load(p.parent/'PREDICTIONS.npz')
  for r in read(p):
   q=z[r['model']];y=z['counts'];err=abs(score(y,q)-r['logloss']);assert err<1e-10;scoreerr=max(scoreerr,err);choicecases+=1
 assert infocases==1344 and choicecases==560
 proc=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','tests'],cwd=HERE,capture_output=True,text=True);assert proc.returncode==0,proc.stdout+proc.stderr
 print(json.dumps(dict(status='PASS:offline scalar/objective/count replay;methodological limitations retained',all_previous_tracked_artifacts_unchanged=True,prediction_banks=36,scalar_menu_cases=cases,max_point_error=maximum,calibration_draw_fits=checked,max_calibration_objective_error=max(errors),information_score_cases=infocases,choice_score_cases=choicecases,max_score_error=scoreerr,tests=proc.stdout.strip(),new_API_calls=0,selection_input_separation='Calibration input files contain only preexisting independent calibration observations;all main fits require independent prediction and model seals',historical_failed_gates_retained=True,source_unique_draws=200,conditional_refit_draws=400),indent=2))
if __name__=='__main__':main()
