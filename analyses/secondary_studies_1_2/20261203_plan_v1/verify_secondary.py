#!/usr/bin/env python3
"""Read-only checkpoint1 replay. No scientific optimizer or acquisition entrypoint."""
from pathlib import Path
import hashlib,json,subprocess,sys,socket,os
from plan_checks import check_folds,validate_B,require_review
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def deny(*a,**k):raise RuntimeError('Network prohibited by secondary-analysis PRD')
socket.socket.connect=deny;socket.create_connection=deny

def main():
 source=read(HERE/'SOURCE_MANIFEST.json');bad=[p for p,digest in source['tracked_sha256'].items() if sha(REPO/p)!=digest];assert not bad,bad
 for p,digest in source['scientific_external_inputs'].items():assert sha(p)==digest,p
 assert sha(HERE/'source/PRD_Secondary_Analysis.md')==source['attachment_sha256']
 seal=read(HERE/'PLAN_SEAL.json')
 for name,digest in seal['sha256'].items():assert sha(HERE/name)==digest,name
 config=read(HERE/'CONFIG.json');assert config['status']=='checkpoint1_pending_researcher_review';assert not config['new_fits_authorized'];assert not any(config['approvals'].values());assert not config['network_allowed'] and not config['paid_calls_allowed']
 for phase in ['A','B','C']:
  try:require_review(config['approvals'],phase)
  except PermissionError:pass
  else:raise AssertionError('Review gate failed')
 rows=read(REPO/'results/full_consequence_v2/B_counts.json');groups=validate_B(rows);split=read(HERE/'study1/B_SPLITS.json');edges={e:tuple(v) for e,v in split['logical_edge_endpoints'].items()};assert set(groups)==set(edges);check_folds(edges,split['outer'],2)
 for fold in split['outer']:check_folds({e:edges[e] for e in fold['train']},split['inner'][str(fold['fold'])],1)
 # Validate existing adopted Study2 partitions without refitting any policy.
 folds=read(REPO/'artifacts/information_seeking/main_20261202_v1/heldout_splits.json');assert len(folds)==14
 for f in folds:assert not set(f['train_menu_ids'])&set(f['test_menu_ids']) and len(set(f['train_menu_ids'])|set(f['test_menu_ids']))==640
 assert not list((HERE/'results').glob('*')), 'Checkpoint1 must contain no new scientific result files'
 p=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(HERE/'tests')],capture_output=True,text=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1'),cwd=HERE);assert p.returncode==0,p.stdout+p.stderr
 out=dict(status='PASS:plan/structural checks only;not scientific findings',original_files_unchanged=len(source['tracked_sha256']),external_counts_and_splits_unchanged=len(source['scientific_external_inputs']),plan_seal_files=len(seal['sha256']),graph_only_checks=read(HERE/'evidence/B_GRAPH_CHECKS.json'),adopted_Study2_folds=14,tests=p.stdout.strip(),new_scientific_fits=0,new_API_calls=0,review='checkpoint1 pending;PhaseA/B/C blocked')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
