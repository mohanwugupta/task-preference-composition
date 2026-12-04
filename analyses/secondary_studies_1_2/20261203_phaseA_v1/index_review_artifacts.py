"""Source-code pins and complete fit-artifact index;no scientific fitting."""
import csv,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix=='.py')
(H/'SOURCE_CODE_MANIFEST.json').write_text(json.dumps(dict(source_parent_commit='134e33facbf0aaf82aa190909e048b93b65a6610',audit_commit='7100d4d54f94161714e59666c5ab4b889c11c90f',phaseA_execution='Code/SHA epoch preservation;not a fabricated prospective per-fit git commit',original_solver_source='source/computation/direct_models_v1.py',solver_resume_event='evidence/PRECONDITIONING_RESUME_EVENT.json',sha256={str(p.relative_to(H)):sha(p) for p in files}),indent=2)+'\n')
rows=[]
for p in sorted((H/'study1').rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts:continue
 rel=str(p.relative_to(H));panel='D direct counts' if '/D_bank/' in rel else 'D utility targets' if '/D_target_bank/' in rel else 'B measurement CV' if '/measurement_cv/' in rel else 'paired graph simulation' if '/graph_refits/' in rel else 'other measurement/prediction'
 rows.append(dict(artifact=rel,panel=panel,bytes=p.stat().st_size,role='selected fit' if p.name=='FINAL.json' else 'all parameters/predictions/fold inputs as named'))
with (H/'FIT_ARTIFACT_INDEX.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(dict(source_files=len(files),indexed_scientific_artifacts=len(rows))))
