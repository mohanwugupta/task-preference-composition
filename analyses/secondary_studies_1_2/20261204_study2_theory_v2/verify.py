"""Independent reference and source-integrity checks; never changes source artifacts."""
from theory import *
import subprocess

def run():
 ms=menus();assert len(ms)==640
 with gzip.open(HERE/'results/FINAL_RESPONSE_PREDICTION_LEDGER.jsonl.gz','rt') as f:led=[json.loads(s) for s in f]
 frozen={}
 with gzip.open(REPO/'artifacts/information_seeking/round2_20261202_v1/results/final_choice_predictions.jsonl.gz','rt') as f:
  for s in f:
   x=json.loads(s)
   if x['model']=='transfer' and x['neutral']=='measured' and x['choice_link']=='separate':
    for c in x['cases']:frozen[x['regime'],x['menu_id'],x['revealed_category'],c['A_state'],c['B_state']]=np.pad(c['probabilities'],(0,3-len(c['probabilities'])))
 # Join actual physical option orientation from immutable trial records.
 with gzip.open(MAIN/'analysis/trial_outcomes_92160.jsonl.gz','rt') as f:raw={r['trial_id']:r for r in map(json.loads,f)}
 err=0.;mi={m['menu_id']:i for i,m in enumerate(ms)}
 for x in led:
  if not x['probabilities']:continue
  row=raw[x['trial_id']];a,b=row['hidden'][x['category']];a,b=(b,a) if row['swap'] else (a,b);j=[c['category'] for c in ms[mi[x['menu_id']]]['categories']].index(x['category']);key=x['regime'],x['menu_id'],j,a,b
  # Frozen bank stores category index; fallback category identity for schema variants.
  if key not in frozen:key=x['regime'],x['menu_id'],x['category'],a,b
  err=max(err,float(abs(frozen[key]-x['probabilities']['original']).max()))
 assert err<1e-9,err
 seal=read(BC/'PREDICTION_BANK_SEAL.json')
 for path,h in seal['sha256'].items():assert sha(BC/path)==h,path
 for path,h in seal['calibration_files'].items():assert sha(BC/path)==h,path
 splits=read(MAIN/'heldout_splits.json')
 for f in splits:assert not set(f['train_menu_ids'])&set(f['test_menu_ids'])
 base='86f1e1be0931b63ce065d5711a3c91e106c8069b';changed=[p for p in subprocess.check_output(['git','diff','--name-only',base],cwd=REPO,text=True).splitlines() if not p.startswith(str(HERE.relative_to(REPO))+'/')];assert not changed,changed
 assert len(led)==92160 and len({x['trial_id'] for x in led})==92160
 assert sum(x['status']=='valid' for x in led)==91731;assert sum(x['status']=='indifferent' for x in led)==380;assert sum(x['status']=='missing' for x in led)==1
 # Manual resampling check: count one sampled block population directly vs matrix aggregation.
 z=np.load(HERE/'BLOCK_RESAMPLES.npz');w=z['weights'][0];literal=np.repeat(np.arange(3840),w);direct=z['counts'][0,literal].sum(0);matrix=w@z['counts'][0];np.testing.assert_array_equal(direct,matrix)
 # Numerical identity underlying non-identifiability at matched probabilities.
 f=np.load(BC/'predictions/GLS__transfer__measured__forced.npz')['point'];errors=[]
 for i,m in enumerate(ms):
  for j,c in enumerate(m['categories'][1:],1):
   t=.1 if c['likelihood']=='rare' else .4;errors.append(abs(f[i,j,6]-2*t*(1-t)*f[i,j,0]))
 assert max(errors)<1e-9,max(errors)
 standalone=np.load(BC/'predictions/STANDALONE_MAGNITUDES.npz')['point'][0,:,1:,0];gamma=read(BC/'calibration/BRIDGE_POINT.json')['GLS'][1];scale_error=float(abs(f[:,1:,0]-gamma*standalone).max());assert scale_error<1e-9
 conditional=np.load(BC/'predictions/GLS__transfer__measured__forced.npz')['conditional_point'];manual=(abs(conditional[:,1:,0]-conditional[:,1:,1])+abs(conditional[:,1:,2]-conditional[:,1:,1]))/2;manual_error=float(abs(manual-f[:,1:,0]).max());assert manual_error<1e-9
 save('VERIFICATION.json',dict(status='PASS',planned_trials=len(led),valid_final_responses=91731,unique_menus=640,original_final_probability_max_error=err,source_prediction_files_checked=len(seal['sha256']),source_calibration_files_checked=len(seal['calibration_files']),all_grouped_splits_disjoint=True,original_files_changed=len(changed),forced_consequence_voi_identity_max_error=max(errors),bootstrap_direct_count_replay=True,standalone_scale_max_error=scale_error,conditional_manual_magnitude_max_error=manual_error,new_API_calls=0,new_spending_USD=0,base_commit=base,root_README_sha256=sha(REPO/'README.md')))
 print('VERIFICATION_PASS',flush=True)
if __name__=='__main__':run()
