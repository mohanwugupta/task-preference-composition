"""Version audit outputs only; original source manifest is never rewritten."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 skip={'AUDIT_PACKAGE_MANIFEST.json'}
 files={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.name not in skip and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and not str(p.relative_to(HERE)).startswith('evidence/final_validation/')}
 (HERE/'AUDIT_PACKAGE_MANIFEST.json').write_text(json.dumps(dict(scope='Audit package files; final_validation logs excluded to permit read-only check capture without a self-referential seal',sha256=files),indent=2,sort_keys=True)+'\n')
 print(json.dumps(dict(sealed_files=len(files))))
if __name__=='__main__':run()
