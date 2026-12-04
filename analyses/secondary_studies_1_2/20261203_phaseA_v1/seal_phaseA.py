"""Versioned artifact seal,strict verification and checkpoint status;no scientific fit."""
import json,hashlib,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
EXCLUDED={'PACKAGE_SEAL.json','evidence/PACKAGE_SEAL_VERIFY.json'}
def paths():return sorted(p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and str(p.relative_to(H)) not in EXCLUDED)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def main():
 if '--verify' in sys.argv:
  seal=json.loads((H/'PACKAGE_SEAL.json').read_text());actual={str(p.relative_to(H)) for p in paths()};assert actual==set(seal['sha256']);bad=[n for n,d in seal['sha256'].items() if sha(H/n)!=d];assert not bad,bad;print(json.dumps(dict(status='PASS',files=len(actual),all_hashes_match=True)));return
 result=json.loads((H/'evidence/INDEPENDENT_VERIFY.json').read_text());smoke=json.loads((H/'evidence/INDEPENDENT_VERIFY_WITH_SMOKE.json').read_text());contract=json.loads((H/'evidence/REVIEW_CONTRACT_CHECKS.json').read_text());conv=json.loads((H/'evidence/CONVERGENCE_INVENTORY.json').read_text());assert result['status'].startswith('PASS') and contract['status']=='PASS' and conv['status']=='PASS';assert smoke['optimizer_smoke_all_pass'] is False
 status=dict(checkpoint=2,status='researcher_review_with_explicit_methodological_blocks',PhaseA_unaffected_comparisons='completed',additional_marginal_GLS='not_fit_pending_method_review',source_bank='proposal_only;73A+4164task anchors;200paired source draws',Study2_secondary='not_started',paid_calls=0,root_README='unchanged',original_scientific_artifacts='unchanged',all_acceptance_gates_pass=False,verification=dict(saved_fit_reference_replay='PASS',recorded_procedure_replay='PASS',alternate_numerical_path_gate='FAIL_preserved',unit_tests=result['tests'],optimizer_record_count=conv['total_optimizer_records']),no_merge_push_or_publication=True)
 (H/'CHECKPOINT_STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
 source=dict(frozen_parent_commit='134e33facbf0aaf82aa190909e048b93b65a6610',audit_commit='7100d4d54f94161714e59666c5ab4b889c11c90f',original_inputs='source/SOURCE_MANIFEST.json',frozen_plan_seal='source/PLAN_SEAL.json',code='SOURCE_CODE_MANIFEST.json',fit_index='FIT_ARTIFACT_INDEX.csv',dependencies='DEPENDENCIES.json',artifact_seal='PACKAGE_SEAL.json',private_input_availability='Exact local files/arrays required,all paths and hashes in original/audit manifests;no network fallback',source_epoch_note='Fit specs and saved v1 solver/resume hashes retained;current code hash seal does not claim prospective git commits')
 (H/'SOURCE_MANIFEST.json').write_text(json.dumps(source,indent=2)+'\n')
 pp=paths();seal=dict(scope='Every new PhaseA artifact except seal itself,verification receipt and bytecode/cache files',sha256={str(p.relative_to(H)):sha(p) for p in pp},files=len(pp),bytes=sum(p.stat().st_size for p in pp));(H/'PACKAGE_SEAL.json').write_text(json.dumps(seal,indent=2)+'\n');print(json.dumps(dict(files=seal['files'],bytes=seal['bytes'],status='SEALED')))
if __name__=='__main__':main()
