"""Check preserved optimizer statuses across all candidate/selected fit artifacts."""
import json,gzip
from pathlib import Path
H=Path(__file__).resolve().parent
counts={};bad=[]
def scan(x,path):
 if isinstance(x,dict):
  if 'converged' in x:
   key=path.split('/')[1] if '/' in path else path;counts[key]=counts.get(key,0)+1
   if not x['converged']:bad.append(path)
  for k,v in x.items():
   if isinstance(v,(dict,list)):scan(v,path)
 elif isinstance(x,list):
  for v in x:
   if isinstance(v,(dict,list)):scan(v,path)
for p in sorted((H/'study1').rglob('*')):
 if not p.is_file() or p.name.endswith('.tmp'):continue
 if p.suffix=='.json':x=json.loads(p.read_text())
 elif p.name.endswith('.json.gz'):
  with gzip.open(p,'rt') as f:x=json.load(f)
 else:continue
 scan(x,str(p.relative_to(H)))
print(json.dumps(dict(status='PASS' if not bad else 'FAIL',optimizer_records_by_directory=counts,total_optimizer_records=sum(counts.values()),nonconverged_records=bad),indent=2))
assert not bad,bad
