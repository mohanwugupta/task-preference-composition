"""Version final synthesis,retain incomplete science gates,and seal only new artifacts."""
import csv,platform,sys
from integration import *
EXCLUDE={'PACKAGE_SEAL.json','evidence/SEAL_BUILD.json','evidence/SEAL_BUILD.stderr','evidence/PACKAGE_SEAL_VERIFY.json'}
def files():return sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and str(p.relative_to(HERE)) not in EXCLUDE)
def run():
 if '--verify' in sys.argv:
  seal=read(HERE/'PACKAGE_SEAL.json');actual={str(p.relative_to(HERE)) for p in files()};assert actual==set(seal['sha256']);bad=[p for p,h in seal['sha256'].items() if sha(HERE/p)!=h];assert not bad,bad;print(json.dumps(dict(status='PASS',files=len(actual),all_hashes_match=True)));return
 verify=read(HERE/'evidence/FINAL_VERIFY.json');assert verify['status'].startswith('PASS');rows=[]
 for root,study in [(A,'Study1secondary'),(BC,'Study2secondary')]:
  path=root/'MODEL_REGISTRY.csv'
  for i,r in enumerate(csv.DictReader(path.open()),2):rows.append(dict(source_package=study,model=r['model'],panel=r['panel'],status=r.get('status','executed;see source registry for interpretation'),objective=r['objective'],inputs=r['inputs'],source_registry=str(Path('..')/path.relative_to(ROOT)),source_row=i,source_registry_sha256=sha(path),source_artifacts=r.get('artifact',r.get('artifacts',''))))
 with (HERE/'MODEL_REGISTRY.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 (HERE/'ARTIFACT_GUIDE.md').write_text('''# Artifact guide

- Start with [the integrated handoff](INTEGRATED_RESEARCHER_HANDOFF.md) and [seven-hypothesis matrix](CLAIM_EVIDENCE_MATRIX.csv).
- [Claim-source ledger](CLAIM_SOURCE_LEDGER.csv) pins the actual numeric tables,selectors and hashes; [model registry](MODEL_REGISTRY.csv) indexes both source registries without collapsing different information budgets.
- [Acceptance ledger](ACCEPTANCE_LEDGER.csv) separates delivery from failed/unrun scientific gates. [Unresolved issues](UNRESOLVED_ISSUES.md) and [recommendations](STUDY3_RECOMMENDATIONS.md) name missing evidence.
- [Study 1 implementation](../20261203_phaseA_v1/METHODS_IMPLEMENTED.md), [results](../20261203_phaseA_v1/STUDY1_SECONDARY_RESULTS.md), [all fit artifacts](../20261203_phaseA_v1/FIT_ARTIFACT_INDEX.csv) and [verification](../20261203_phaseA_v1/evidence/INDEPENDENT_VERIFY.json) remain unchanged.
- [Study 2 implementation](../20261204_phaseBC_v1/METHODS_IMPLEMENTED.md), [results](../20261204_phaseBC_v1/STUDY2_SECONDARY_RESULTS.md), [all fit artifacts](../20261204_phaseBC_v1/FIT_ARTIFACT_INDEX.csv), [verification](../20261204_phaseBC_v1/evidence/INDEPENDENT_VERIFY.json) and [additional checks](../20261204_phaseBC_v1/evidence/ADDITIONAL_VERIFY.json) remain unchanged.
- The [original computational audit](../../../audits/studies_1_2/20261203_v1/AUDIT_REPORT.md) explains the pre-secondary methods. Primary raw scientific artifacts,source stimulus packages,response records and original acceptance decisions remain in their existing repository/archive locations.

The source-package status documents describe their historical checkpoint times. Current final delivery status is FINAL_STATUS.json here. Derived values in results/INTEGRATED_FACTS.json are deterministic summaries,not refitted outcomes. Exact private originals/caches may still be needed for complete upstream regeneration;there is no network/data-collection fallback.
''')
 src=read(HERE/'SOURCE_MANIFEST.json');base=src['parent_commit'];previous=len(subprocess.check_output(['git','ls-tree','-r','--name-only',base],cwd=REPO,text=True).splitlines())
 save(HERE/'FINAL_STATUS.json',dict(phase='D',delivery_complete=True,interim_review_deferred_by_user=True,phase_status=dict(A='delivered_with_explicit_unrun_marginal_GLS_panel',B='delivered_with_predictor_overlap_and_likelihood_limitations',C='delivered_with_choice_link_transport_and_tie_identification_limits',D='final_integrated_handoff_complete'),all_scientific_acceptance_criteria_pass=False,unrun_panels=['Additional full-covariance marginal-targetGLS;no approved contrast-space replacement fitted'],historical_failed_gates_retained=True,new_fits=0,new_data=0,new_API_calls=0,new_spending_USD=0,Study3='recommendations_only;not_designed_or_initiated',root_README='unchanged',previous_tracked_files_unchanged=previous,verification=verify['status'],final_handoff='INTEGRATED_RESEARCHER_HANDOFF.md'))
 save(HERE/'ENVIRONMENT.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,network_used=False))
 save(HERE/'CODE_MANIFEST.json',dict(sha256={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*.py') if '__pycache__' not in p.parts},scope='Deterministic integration,plots,verification only;no new fitting code'))
 pp=files();save(HERE/'PACKAGE_SEAL.json',dict(files=len(pp),bytes=sum(p.stat().st_size for p in pp),exclusions=sorted(EXCLUDE),sha256={str(p.relative_to(HERE)):sha(p) for p in pp}));print(json.dumps(dict(status='SEALED',files=len(pp),previous_files_unchanged=previous)))
if __name__=='__main__':run()
