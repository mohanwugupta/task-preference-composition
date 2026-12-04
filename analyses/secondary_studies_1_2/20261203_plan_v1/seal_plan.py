"""Freeze this checkpoint's reviewable proposal; not approval to fit models."""
import json,hashlib
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
files={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.rglob('*')) if p.is_file() and p.name!='PLAN_SEAL.json' and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name not in ['PLAN_VERIFY.json','PLAN_VERIFY.stderr']}
(HERE/'PLAN_SEAL.json').write_text(json.dumps(dict(state='proposed_not_approved',frozen_at=datetime.now(timezone.utc).isoformat(),scope='Pre-fit secondary-analysis proposal; retrospective data already examined;not prospective preregistration',sha256=files),indent=2,sort_keys=True)+'\n')
print(len(files),'plan files sealed')
