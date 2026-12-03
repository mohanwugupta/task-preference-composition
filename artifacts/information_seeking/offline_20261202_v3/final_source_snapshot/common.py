"""Small deterministic, immutable artifact helpers (no model dependencies)."""
from pathlib import Path
import csv,hashlib,json,random

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
SOURCE=HERE/'source/study2_stimuli'

def read(path):return json.loads(Path(path).read_text())
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rng(seed,*parts):return random.Random(int(digest([seed,*parts])[:16],16))
def freeze(path,value):
    path=Path(path);body=canonical(value)+'\n';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_text()!=body:raise FileExistsError('Immutable artifact differs: '+str(path))
    else:
        with path.open('x') as f:f.write(body)
def csv_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    if not rows:return
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows({k:canonical(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in rows)
