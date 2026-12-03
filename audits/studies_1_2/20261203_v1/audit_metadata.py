"""Read only immutable ledger metadata; do not expose provider bodies, credentials or billing identity."""
from pathlib import Path
from datetime import datetime
import sqlite3,json,hashlib
import reference as R
from audit_study1 import HERE,REPO,read,save

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()

def run():
 ext=read(HERE/'EXTERNAL_SOURCE_MANIFEST.json');root=Path(ext['private_scientific_root']);files=[('study1',root/'audit/FINAL_LEDGER.sqlite'),('study2',Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/main_20261202_v1/FINAL_LEDGER.sqlite'))];output={}
 for study,p in files:
  before=sha(p);conn=sqlite3.connect('file:'+str(p)+'?mode=ro&immutable=1',uri=True)
  q="select json_extract(request,'$.stage'),json_extract(request,'$.role'),json_extract(request,'$.run_id'),count(*),min(json_extract(response,'$.started_at')),max(json_extract(response,'$.started_at')),sum(cost),sum(case when cost is null then bound else 0 end) from jobs group by 1,2,3"
  groups=[dict(stage=a,role=b,run_id=c,requests=n,first_started_at=lo,last_started_at=hi,known_cost_units=cost,unresolved_bound_units=bound) for a,b,c,n,lo,hi,cost,bound in conn.execute(q)]
  if study=='study1':
   assert sum(g['requests'] for g in groups)==435218
   primary=read(root/'predictions/PREDICTIONS_SEAL.json')['created_at'];secondary=read(root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json')['created_at']
   for g in groups:
    if g['stage']=='D':
     missing=conn.execute("select count(*) from jobs where json_extract(request,'$.stage')='D' and json_extract(request,'$.role')=? and json_extract(response,'$.started_at') is null",(g['role'],)).fetchone()[0]
     R.verify_chronology([g['first_started_at']]+[None]*missing,primary)
     assert datetime.fromisoformat(g['first_started_at'])>=datetime.fromisoformat(primary)
     if g['role']=='heldout':assert datetime.fromisoformat(g['first_started_at'])>=datetime.fromisoformat(secondary)
   sel=read(HERE/'evidence/study1/worked_examples.json');eid=sel['reserved_pair'][0]['edge_stage_id'];aid=sel['standalone']['edge_stage_id'];brows=read(REPO/'results/full_consequence_v2/B_counts.json');bid=sorted(r['edge_stage_id'] for r in brows)[0];requests=[]
   for edge in [aid,bid,eid]:
    for z in [1,-1]:
     sql="select request from jobs where json_extract(request,'$.edge_stage_id')=? and json_extract(request,'$.orientation')=? and (json_extract(request,'$.stage')='A' or json_extract(request,'$.run_id')='live_v2_20261201_amendment_v2') limit 1"
     row=conn.execute(sql,(edge,z)).fetchone();assert row;job=json.loads(row[0]);requests.append(dict(edge_stage_id=edge,orientation=z,stage=job['stage'],payload=job['payload'],i=job['i'],j=job['j'],source='Read from immutable original request ledger; provider response content not exported'))
   save('study1/exact_archived_measurement_payloads.json',requests)
   output[study]=dict(snapshot_sha256=before,groups=groups,primary_created_at=primary,secondary_created_at=secondary,all_D_after_primary=True,all_reserved_D_after_secondary=True,selected_measurement_payloads=6)
  else:
   assert sum(g['requests'] for g in groups)==138240
   primary=read(REPO/'artifacts/information_seeking/main_20261202_v1/PRIMARY_PREDICTION_SEAL.json')['created_at']
   for g in groups:
    if g['stage'] in ['acquisition','final']:
     missing=conn.execute("select count(*) from jobs where json_extract(request,'$.stage')=? and json_extract(response,'$.started_at') is null",(g['stage'],)).fetchone()[0]
     R.verify_chronology([g['first_started_at']]+[None]*missing,primary)
   assert before==read(REPO/'artifacts/information_seeking/main_20261202_v1/RAW_AUDIT.json')['final_ledger_sha256']
   output[study]=dict(snapshot_sha256=before,groups=groups,primary_created_at=primary,all_main_after_primary=True)
  conn.close();assert sha(p)==before
 output['scope']='New immutable-ledger timing/count/request metadata verification. Full provider-body content, server-header authenticity and original per-receipt cost forensic replay not performed; historical certificates remain distinguished.'
 output['no_native_provider_response_text_exported']=True
 save('new_immutable_metadata_chronology.json',output);return output

if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
