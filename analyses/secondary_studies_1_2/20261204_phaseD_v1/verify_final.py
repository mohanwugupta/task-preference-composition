"""Offline final-synthesis and source-package verification;no model fitting."""
import csv,re,subprocess,sys,socket
from integration import *
def deny(*a,**k):raise RuntimeError('No network in final integration')
socket.socket.connect=deny;socket.create_connection=deny

def main():
 manifest=read(HERE/'SOURCE_MANIFEST.json');bad=[n for n,h in manifest['sha256'].items() if sha(REPO/n)!=h];assert not bad,bad
 checked=0
 for root in [A,BC]:
  seal=read(root/'PACKAGE_SEAL.json');digests=seal['sha256'];bad=[n for n,h in digests.items() if sha(root/n)!=h];assert not bad,bad;checked+=len(digests)
 f=read(HERE/'results/INTEGRATED_FACTS.json');raw=read(A/'results/R1_SCORES.json');lookup={r['model']:r['logloss'] for r in raw};r=read(A/'results/ORIGINAL_OLS_MAP_SENSITIVITY.json');independent=1-(lookup['revised_addition']-r['logloss'])/(lookup['archived_addition']-lookup['archived_transfer']);assert abs(independent-f['Study1']['matched_OLS_gap_closure'])<1e-12
 assert abs(f['Study1']['standalone_incremental_gain']-(lookup['pooled']-lookup['A_pool']))<1e-12
 # Independent fold weighting checks both scoring conventions;never blend split schemes.
 raw=read(BC/'results/FIRST_ARGMAX_VS_HALF_CREDIT.json')
 for row in f['Study2']['accuracy_convention_sensitivity']:
  rr=[r for r in raw if r['regime']==row['regime'] and r['arm']==row['arm'] and r['model']==row['model'] and r['scheme']=='pair'];N=sum(r['n'] for r in rr)
  for metric in ['first_argmax_accuracy','half_credit_accuracy']:assert abs(sum(r['n']*r[metric] for r in rr)/N-row[metric])<1e-12
 assert sum(r['planned'] for r in f['Study2']['coverage'])==92160 and sum(r['valid'] for r in f['Study2']['coverage'])==91731
 claims=list(csv.DictReader((HERE/'CLAIM_EVIDENCE_MATRIX.csv').open()));expected={'Evaluative reuse','Approximate additive composition','Context-dependent contributions','Evaluative importance','Instrumental information value','Evaluation-guided decisions','Shared internal evaluative representation'};assert {r['hypothesis'] for r in claims}==expected and len(claims)==7;assert all(r['boundary'] and r['source'] for r in claims)
 for r in claims:
  for source in r['source'].split(';'):assert (HERE/source).exists(),source
 for p in HERE.glob('*.md'):
  for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if '://' not in target and not target.startswith('#'):assert (p.parent/target.split('#')[0]).exists(),(p.name,target)
 auth=read(HERE/'AUTHORIZATION.json');assert not auth['new_fits'] and not auth['new_data'] and not auth['Study3_design'] and not auth['gate_waivers']
 assert f['Study1']['blocked_panel']['no_affected_GLS_fit_executed'] and f['Study1']['marginal_FDR_discoveries']==0
 base=manifest['parent_commit'];prefix=HERE.relative_to(REPO).as_posix();proc=subprocess.run(['git','diff','--exit-code',base,'--','.',':(exclude)'+prefix],cwd=REPO,capture_output=True);assert proc.returncode==0,proc.stdout[:300]
 tests=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider','tests'],cwd=HERE,capture_output=True,text=True);assert tests.returncode==0,tests.stdout+tests.stderr
 print(json.dumps(dict(status='PASS:final integration arithmetic,source preservation,and review boundaries',source_manifest_files=len(manifest['sha256']),upstream_sealed_artifacts_checked=checked,previous_tracked_files_unchanged=True,hypotheses=7,scientific_gaps_retained=True,prior_failures_not_waived=True,new_fits=0,new_data=0,new_spending_USD=0,Study3_designed=False,tests=tests.stdout.strip()),indent=2))
if __name__=='__main__':main()
