"""Seal the completed local calibration and repository review artifacts; never dispatch."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.metadata,json,platform,shutil,sqlite3,sys
from ..common import HERE,REPO,read,freeze,sha

def run(root):
    root=Path(root);public=REPO/'artifacts/information_seeking/round2_20261202_v1'
    if (root/'FINAL_ARCHIVE_MANIFEST.json').exists():raise FileExistsError('Completed archive already sealed')
    tests=(root/'FINAL_TEST_RESULTS.txt').read_text();assert '74 passed' in tests and 'failed' not in tests
    assert read(root/'EXPLORER_CHECKS.json')['actual_examples']==2560
    assert read(root/'STUDY1_VERIFY.json')['status']=='pass' and read(root/'ORIGINAL_PUBLICATION_VERIFY.json')['status']=='pass'
    audit=read(root/'ROUND2_VERIFIED_V2.json');assert audit['new_generation_calls']==6416 and audit['cumulative_usage_usd']==.789569708546
    for base in [root,public]:
        with (base/'RESEARCHER_REVIEW.md').open('a') as f:f.write('\n\nFinal verification: **74 automated tests passed**. Original publication and full Study1 verifiers passed; all123 preserved Study1 entries and the entire original calibration manifest match. The explorer passed interaction checks for2,560 actual saved examples; all three plots were visually inspected. Native-browser visual QA remains unclaimed. Current final metadata and review files are bound by FINAL_ANALYSIS_MANIFEST.json; PRIVATE_EVIDENCE_INDEX_FINAL.json supersedes the earlier pre-final private-evidence inventory. Raw provider bodies remain outside the public checkout.\n')
    for base in [root,HERE]:
        for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:
            with (base/name).open('a') as f:f.write('\n\nVerification complete:74 tests, both original public/Study1 verifiers and2560-example DOM explorer checks passed. Generic global assigned-category balance flag retained and explained; eligible-menu randomization balanced. Main remains disabled. Final evidence and source snapshots sealed; cumulative usage0.789569708546USD, remaining19.210430291454USD.\n')
    for name in ['FINAL_TEST_RESULTS.txt','EXPLORER_CHECKS.json','ORIGINAL_PUBLICATION_VERIFY.json','STUDY1_VERIFY.json','TEMPLATE_GLOBAL_BALANCE.txt','TEMPLATE_REGIME_ARM_BALANCE.txt','FINAL_REVIEW_SUPPLEMENT.json']:
        shutil.copy2(root/name,public/name)
    snapshot=root/'analysis_source_snapshot';shutil.copytree(HERE,snapshot/'information_seeking',ignore=shutil.ignore_patterns('__pycache__','*.pyc','.pytest_cache'))
    shutil.copytree(snapshot,public/snapshot.name)
    versions={name:importlib.metadata.version(name) for name in ['numpy','scipy','pytest','tiktoken','matplotlib','openai']}
    environment=dict(python=sys.version,platform=platform.platform(),packages=versions,source_files={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'},note='Actual paid collector source remains separately preserved in source_snapshot; this is the final offline analysis and guard revision. Raw audit/replay do not load credentials or construct model clients.')
    for base in [root,public]:freeze(base/'FINAL_ENVIRONMENT.json',environment)
    connection=sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro',uri=True);backup=sqlite3.connect(root/'FINAL_LEDGER.sqlite');connection.backup(backup);backup.close();connection.close()
    # The completed original log is part of this final snapshot. SQLite transient WAL/SHM files are excluded.
    def persistent(p):return p.is_file() and not p.name.endswith(('-wal','-shm')) and p.name!='collector.lock'
    files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if persistent(p)}
    freeze(public/'PRIVATE_EVIDENCE_INDEX_FINAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),status='complete_second_calibration_private_evidence_inventory',supersedes='PRIVATE_EVIDENCE_INDEX.json was a pre-final review snapshot; documents and analysis supplements were subsequently versioned.',private_root=str(root),files=files,raw_bodies_public=False,budget_cap_usd=20,cumulative_usage_usd=.789569708546,main_calls=0,original_calibration_and_Study1_unchanged=True))
    freeze(public/'FINAL_ANALYSIS_MANIFEST.json',dict(status='second_calibration_complete_researcher_review_checkpoint',created_at=datetime.now(timezone.utc).isoformat(),files={str(p.relative_to(public)):sha(p) for p in public.rglob('*') if persistent(p)},main_acquisition_enabled=False,scientific_gate='Partial measurement failures retained; read SCIENTIFIC_CHECKPOINT_FINAL.json',candidate_menus=640,main_trials_proposed=92160,new_model_requests=6416,total_recovery_simulations=5400,tests=74,cumulative_usage_usd=.789569708546,raw_private_ledger_sha256=sha(root/'FINAL_LEDGER.sqlite'),original_public_manifest_sha256=sha(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json')))
    freeze(root/'FINAL_ARCHIVE_MANIFEST.json',dict(status='second_calibration_preserved_main_stopped_for_review',created_at=datetime.now(timezone.utc).isoformat(),files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if persistent(p)},public_analysis_manifest_sha256=sha(public/'FINAL_ANALYSIS_MANIFEST.json'),cumulative_usage_usd=.789569708546,main_calls=0))
    freeze(REPO/'artifacts/information_seeking/SECOND_CALIBRATION_CURRENT.json',dict(review=str((public/'RESEARCHER_REVIEW.md').relative_to(REPO)),manifest_sha256=sha(public/'FINAL_ANALYSIS_MANIFEST.json'),checkpoint=str((public/'SCIENTIFIC_CHECKPOINT_FINAL.json').relative_to(REPO)),main_calls=0))
    print(json.dumps(dict(status='review_and_evidence_sealed',review=str(public/'RESEARCHER_REVIEW.md'),new_calls=6416,cumulative_usd=.789569708546,main_calls=0,tests=74)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
