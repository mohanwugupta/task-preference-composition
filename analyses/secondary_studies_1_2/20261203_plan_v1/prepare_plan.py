"""Pin sources and graph-only validation partitions. Does not fit any scientific model."""
import json,hashlib,subprocess,sys,csv,os,platform
from pathlib import Path
from datetime import datetime,timezone
import importlib.metadata
from plan_checks import validate_B,split_graph,check_folds
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
def write(n,x):(HERE/n).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def main():
 source=REPO/'results/full_consequence_v2/B_counts.json';groups=validate_B(json.loads(source.read_text()));edges={e:(r[0]['i'],r[0]['j']) for e,r in groups.items()};outer=split_graph(edges,5,20261203,2);check_folds(edges,outer,2);inner={}
 for fold in outer:
  parent={e:edges[e] for e in fold['train']};ii=split_graph(parent,3,20261203+fold['fold']+1,1);check_folds(parent,ii,1);inner[str(fold['fold'])]=ii
 write('study1/B_SPLITS.json',dict(outer=outer,inner=inner,logical_edge_endpoints=edges,counts_source='results/full_consequence_v2/B_counts.json',counts_sha256=sha(source),uses_wins_for_assignment=False,no_fits=True))
 write('evidence/B_GRAPH_CHECKS.json',dict(nodes=438,edges=len(edges),outer_test_counts=[len(f['test']) for f in outer],outer_protected_counts=[len(f['protected']) for f in outer],inner_test_counts={k:[len(f['test']) for f in v] for k,v in inner.items()},inner_protected_counts={k:len(v[0]['protected']) for k,v in inner.items()},all_training_graphs_connected=True,all_outer_training_min_degree=2,all_inner_training_min_degree=1,response_orders_grouped=True,no_fits=True))
 tracked=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0');files={p:sha(REPO/p) for p in tracked if p and not p.startswith('analyses/secondary_studies_1_2/')}
 audit=REPO/'audits/studies_1_2/20261203_v1';ext=json.loads((audit/'EXTERNAL_SOURCE_MANIFEST.json').read_text());scientific=Path(ext['private_scientific_root']);paths=[scientific/'secondary/D_counts.json'];splits=[]
 for p in sorted((scientific/'secondary').rglob('SPLIT.json')):
  x=json.loads(p.read_text());splits.append(dict(relative_path=str(p.relative_to(scientific)),sha256=sha(p),split=x));paths.append(p)
 write('study1/ARCHIVED_D_SPLITS.json',dict(source_root=str(scientific),folds=splits,note='Existing retrospective partitions;not newly untouched validation. New double-to-triple mask is specified in the plan.'))
 manifests=dict(source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),audit_commit='7100d4d54f94161714e59666c5ab4b889c11c90f',source_captured_at=datetime.now(timezone.utc).isoformat(),network_fetch_performed=False,tracked_sha256=files,attachment_sha256=sha(HERE/'source/PRD_Secondary_Analysis.md'),scientific_external_inputs={str(p):sha(p) for p in paths},prior_external_manifest=dict(path='audits/studies_1_2/20261203_v1/EXTERNAL_SOURCE_MANIFEST.json',sha256=sha(audit/'EXTERNAL_SOURCE_MANIFEST.json')),environment=dict(python=sys.version,platform=platform.platform(),packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','pytest','matplotlib','scikit-learn']}),collaborator_implementation='Not attached or found in scoped local repository/document/filename searches; PRD prose only. Independent reconstructions will not be labeled exact replications.')
 write('SOURCE_MANIFEST.json',manifests)
 print(json.dumps(dict(original_files=len(files),B_graph_checks='pass',archived_D_folds=len(splits),new_model_fits=0)))
if __name__=='__main__':main()
