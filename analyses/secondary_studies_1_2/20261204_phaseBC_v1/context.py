"""Read-only paths and offline scientific dependencies. No acquisition import/entrypoint."""
import os,sys,json,gzip,hashlib,importlib.util
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];A=HERE.parent/'20261203_phaseA_v1';PLAN=HERE.parent/'20261203_plan_v1';MAIN=REPO/'artifacts/information_seeking/main_20261202_v1';STIM=REPO/'experiments/information_seeking/source/study2_stimuli'
sys.path[:0]=[str(REPO),str(REPO/'src')]
PRIVATE=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs');FIRST=PRIVATE/'calibration_20261202_v1';SECOND=PRIVATE/'calibration_20261202_round2_v1'
def read(p):
 if str(p).endswith('.gz'):
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.tmp')
 if str(p).endswith('.gz'):
  with gzip.open(temp,'wt') as f:json.dump(x,f,separators=(',',':'),allow_nan=False)
 else:temp.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
 temp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
spec=importlib.util.spec_from_file_location('phaseA_measurement',A/'measurement.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
def menus():return [json.loads(s) for s in (STIM/'menu_manifest.jsonl').read_text().splitlines()]
