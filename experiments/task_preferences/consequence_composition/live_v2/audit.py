"""Offline source snapshots and independent completion/chronology/cost verification."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,sqlite3,json,sys,platform,shutil
from collections import Counter
from ..common import read,freeze,sha,digest,canonical
from .amended_run import jobs
from .run import plan_jobs
from ..semantic_v2.workflow import load


def assert_chronology(records,primary,secondary):
    p=datetime.fromisoformat(primary);s=datetime.fromisoformat(secondary)
    for r in records:
        if r['job']['stage']!='D':continue
        t=datetime.fromisoformat(r['started_at'])
        assert t>=p,'Composed preference predates primary prediction seal'
        if r['job']['role']=='heldout':assert t>=s,'Reserved preference predates secondary/descriptive seal'


def snapshot_sources(root,repository):
    root=Path(root);repo=Path(repository).resolve();marker=root/'PROSPECTIVE_SOURCE_MANIFEST.json'
    files=[]
    for name in ('experiments/task_preferences/consequence_composition','utility_engineering_replication','feature_space_pilot/utility_validation'):
        files.extend(p for p in (repo/name).rglob('*.py') if '__pycache__' not in p.parts)
    files.extend(repo/name for name in ('feature_space_pilot/clients.py','feature_space_pilot/io.py','configs/utility_feature_embedding_pca.json'))
    hashes={str(p.relative_to(repo)):sha(p) for p in sorted(set(files)) if p.exists()}
    if marker.exists():
        saved=read(marker)
        if saved['files']!=hashes:raise PermissionError('Prospectively snapshotted source changed')
        return marker
    folder=root/'source_snapshot'
    for rel,h in hashes.items():
        out=folder/rel;out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():assert sha(out)==h
        else:shutil.copy2(repo/rel,out)
    freeze(marker,dict(created_at=datetime.now(timezone.utc).isoformat(),files=hashes,snapshot_root=str(folder.resolve()),python=sys.version,platform=platform.platform(),code_only_no_credentials=True))
    return marker


def run(root,repository):
    root=Path(root).resolve();repo=Path(repository).resolve();config=read(root/'config.json');parent=Path(config['parent_attempt']);out=root/'audit';out.mkdir(exist_ok=True)
    if (root/'EXPERIMENT_VERIFIED.json').exists():return
    assert (root/'EXPERIMENT_COMPLETE.json').exists(),'Scoring incomplete'
    primary=read(root/'predictions/PREDICTIONS_SEAL.json');secondary=read(root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json')
    secondary_time=secondary.get('created_at') or read(root/'pipeline/secondary_freeze_complete.json')['completed_at']
    for key,name in [('task_predictions_sha256','task_predictions.json'),('edge_predictions_sha256','edge_predictions.json')]:assert sha(root/'predictions'/name)==primary[key]
    for rel,h in secondary['files'].items():assert sha(root/rel)==h
    conn=sqlite3.connect('file:'+str((parent/'jobs.sqlite').resolve())+'?mode=ro',uri=True)
    settled,reserved,n=conn.execute('select settled,reserved,n from totals where id=1').fetchone()
    actual=conn.execute('select coalesce(sum(coalesce(cost,0)),0),coalesce(sum(case when cost is null then bound else 0 end),0),count(*) from jobs').fetchone()
    assert (settled,reserved,n)==actual and settled+reserved<=30*10**12
    assert not conn.execute("select count(*) from jobs where state in ('sent','reserved','overrun')").fetchone()[0]
    data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json')
    expected=set()
    for stage,role in [('B','train'),('D','train'),('D','heldout')]:
        expected.update(j['job_id'] for j in jobs(root,data,graph,stage,role))
    measured={jid for jid, in conn.execute("select id from jobs where json_extract(request,'$.run_id')=? and json_extract(request,'$.stage') in ('B','D')",(config['run_id'],))}
    assert measured==expected,'Missing/extra amended preference jobs'
    old_expected=set()
    for role in ('train','heldout'):old_expected.update(j['job_id'] for j in plan_jobs(parent,data,graph,'A',role))
    old_measured={jid for jid, in conn.execute("select id from jobs where json_extract(request,'$.stage')='A'")};assert old_expected==old_measured
    states=Counter();counts=Counter();unknown=[];receipt_ids=set();parser_counts=Counter()
    manifest=out/'RECEIPTS.jsonl'
    with manifest.open('x') as stream:
        for jid,request,response,state,bound,cost in conn.execute('select id,request,response,state,bound,cost from jobs order by id'):
            job=json.loads(request);r=json.loads(response);states[state]+=1;counts[job['stage']+'_'+job['role']]+=1
            assert r['job']==job and r['request_sha256']==digest(job['payload'])
            if job['stage']=='D':assert_chronology([r],primary['created_at'],secondary_time)
            if jid.startswith('pref_'):assert jid=='pref_'+digest({k:v for k,v in job.items() if k!='job_id'})
            path=(root if job.get('run_id')==config['run_id'] else parent)/'receipts'/jid/'response.json'
            assert read(path)==r;receipt_ids.add(jid);parser_counts[job['stage']+'_'+r['status']]+=1
            if state=='unknown':unknown.append(dict(job_id=jid,stage=job['stage'],error_class=r.get('error_class'),http_status=r.get('http_status'),reserved_usd=bound/10**12))
            stream.write(canonical(dict(job_id=jid,path=str(path.relative_to(root.parent)),sha256=sha(path),state=state,cost_units=cost,bound_units=bound))+'\n')
    logged=[]
    for folder in (parent,root):
        with (folder/'raw_responses.jsonl').open() as stream:
            for line in stream:logged.append(json.loads(line)['job']['job_id'])
    assert len(logged)==len(set(logged))==n and set(logged)==receipt_ids,'Raw log has duplicate/missing receipts'
    assert len(data['tasks'])==4164 and len(data['outcomes'])==72
    for name in ('A_train','A_heldout'):
        assert read(parent/'phases'/f'{name}_complete.json')['valid_rate']>=.99
    for name in ('B_train','D_train','D_heldout'):
        assert read(root/'phases'/f'{name}_complete.json')['valid_rate']>=.99
    # SQLite backup includes all WAL transactions; original live journal is retained.
    target=sqlite3.connect(out/'FINAL_LEDGER.sqlite');conn.backup(target);target.close();conn.close()
    report=dict(status='all_authorized_main_choices_and_offline_analysis_verified',counts=dict(counts),parser_counts=dict(parser_counts),states=dict(states),
        receipt_count=n,unique_tasks=4164,atomic_outcomes=72,primary_predictions_precede_all_D=True,secondary_models_precede_all_reserved_D=True,
        primary_seal_sha256=sha(root/'predictions/PREDICTIONS_SEAL.json'),secondary_seal_sha256=sha(root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json'),
        known_conservative_usage_usd=settled/10**12,unknown_reserved_usd=reserved/10**12,total_accounted_usd=(settled+reserved)/10**12,budget_cap_usd=30,unknown_requests=unknown,
        raw_log_unique_and_complete=True,raw_receipt_manifest_sha256=sha(manifest),ledger_backup_sha256=sha(out/'FINAL_LEDGER.sqlite'),
        source_manifest_sha256=sha(root/'predictions/PROSPECTIVE_SOURCE_MANIFEST.json'),results_seal_sha256=sha(root/'results/RESULTS_SEAL.json'),
        scope='Full factorial primary study; ratings/enactment/appendices excluded. Semantic missingness/refusals remain explicitly flagged, never retried or charged zero. Costs are conservative provider-usage accounting, not invoice reconciliation.')
    freeze(out/'VERIFICATION.json',report);freeze(root/'EXPERIMENT_VERIFIED.json',report)
    for name in ('RESEARCHER_HANDOFF.md','SCRATCHPAD.md'):
        with (root/name).open('a') as f:f.write('\n\nFinal independent audit: '+canonical(report)+'\n')
    print(canonical(report),flush=True)

def replay(root):
    root=Path(root);config=read(root/'config.json');parent=Path(config['parent_attempt']);data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json')
    from .collector import aggregate
    from ..evaluation import fit_stage
    from .scoring import metrics
    diagnostics=[]
    B=None
    for stage,folder,saved_path in [('A',parent,parent/'fits/A_BT.json'),('B',root,root/'fits/B_BT.json'),('D',root,root/'secondary/D_conditional_BT.json')]:
        rows=aggregate(folder,stage,'train');saved=read(saved_path)
        fitted=fit_stage(data,graph,stage,rows,B_fit=B if stage=='D' else None)
        error=max(abs(fitted['utilities'][k]-v) for k,v in saved['utilities'].items())
        assert error<1e-5 and abs(fitted['position']-saved['position'])<1e-5
        if stage=='B':B=fitted
        diagnostics.append(dict(stage=stage,maximum_utility_difference=error,position_difference=abs(fitted['position']-saved['position'])))
    rows=aggregate(root,'D','heldout');frozen=read(root/'predictions/edge_predictions.json')['predictions'];summary=read(root/'results/PRIMARY_SUMMARY.json')
    for entry in summary:
        m=entry['model'];p=[.5]*len(rows) if m=='chance' else [frozen[r['edge_stage_id']][m]['original' if r['z']==1 else 'reversed'] for r in rows]
        score=metrics(rows,p);assert abs(score['logloss']-entry['logloss'])<1e-12
    result=dict(status='offline_replay_passed',BT_refits=diagnostics,primary_scores_reproduced=len(summary),API_calls=0,raw_or_frozen_artifacts_modified=False)
    print(canonical(result),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repository',default='.');p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    replay(a.output) if a.replay else run(a.output,a.repository)
