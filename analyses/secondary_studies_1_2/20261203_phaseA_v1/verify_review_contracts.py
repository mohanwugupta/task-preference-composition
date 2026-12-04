"""Independent review-boundary,source-anchor and report-link checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import re,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from scipy.special import expit
import data as D
from run_measurement import load
H=D.HERE

def main():
 data=D.load();proposal=load(H/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json');z=np.load(H/'study1/PROPOSED_SOURCE_BANK_DRAWS.npz');Ar=load(D.REPO/'results/full_consequence_v2/A_counts.json');selected=load(H/'study1/A_regularization/SELECTED.json')['fit'];ix={n:k for k,n in enumerate(selected['nodes'])};n=np.array([r['n'] for r in Ar]);i=np.array([ix[r['i']] for r in Ar]);j=np.array([ix[r['j']] for r in Ar]);sign=np.array([r['z'] for r in Ar]);u=np.array(selected['utilities']);beta=selected['base_position']['A'];p=expit(u[i]-u[j]+sign*beta);worst=0.
 assert z['A'].shape==(200,73) and z['B_D'].shape==(200,4164)
 assert len(proposal['point_anchors']['A'])==73 and len(proposal['point_anchors']['B_D'])==4164
 for d in range(200):
  fit=load(H/f'study1/proposed_source_A/draw{d:03}.json.gz');raw=np.load(H/f'study1/proposed_source_A/draw{d:03}.npz')['A_wins'];rng=np.random.default_rng(20261204+200000+d);expected=np.array([rng.binomial(r['n'],q) for r,q in zip(Ar,p)]);assert np.array_equal(raw,expected)
  u=np.array(fit['utilities']);assert np.array_equal(z['A'][d],u);b=fit['base_position']['A'];eta=u[i]-u[j]+sign*b;objective=float(np.sum(n*np.logaddexp(0,eta)-raw*eta)+fit['alpha']/2*np.sum((u-u.mean())**2)+fit['alpha']/2*b*b);worst=max(worst,abs(objective-fit['objective']));assert np.isclose(objective,fit['objective'],atol=1e-9,rtol=1e-7)
  other=np.load(H/f'study1/graph_refits/draw{d:03}.npz');assert np.array_equal(z['B_D'][d],other['D_utilities'])
 assert proposal['PhaseB_not_started'] and proposal['no_Study2_main_data_used']
 bad=[]
 for f in H.glob('*.md'):
  for target in re.findall(r'\]\(([^)]+)\)',f.read_text()):
   if '://' in target or target.startswith('#'):continue
   target=target.split('#')[0]
   if target and not (f.parent/target).exists():bad.append([f.name,target])
 assert not bad,bad
 result=subprocess.run(['git','diff','--exit-code','134e33facbf0aaf82aa190909e048b93b65a6610','--','.',':(exclude)analyses/secondary_studies_1_2/20261203_phaseA_v1'],cwd=D.REPO,capture_output=True,text=True);assert result.returncode==0,result.stdout+result.stderr
 assert not (H/'study2').exists() and load(H/'CONFIG.json')['approvals']['checkpoint2'] is False
 pure=load(H/'results/PURE_PAIR_ACTUAL_FACTORIAL_CONTRACT.json');assert len(pure)==2 and all(r['zero_contract_pass'] and r['triple_conditions']==1944 for r in pure)
 nominal=load(H/'results/NOMINAL_VALENCE_SENSITIVITY.json');assert all(sum(r['n'] for r in nominal if r['bank']==b)==1782 for b in ['archived','revised'])
 out=dict(status='PASS',proposed_A_draw_objectives=200,max_objective_error=worst,source_A_anchors=73,source_task_anchors=4164,paired_draws=200,source_raw_wins_seed_verified=True,all_preexisting_tracked_files_unchanged=True,local_report_links_valid=True,pure_pair_actual_triples_verified=3888,PhaseB_not_started=True,paid_calls=0)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
