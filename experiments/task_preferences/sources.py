"""Read-only archive audit. Reuse the historical exact-identity/native-cache loader."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from .design import sha

LUNA = Path('artifacts/utility_engineering_luna_replication_v3')


def summarize_raw(rows):
    summary = {}
    for r in rows:
        phase = r.get('request', {}).get('phase', 'unknown')
        counts = summary.setdefault(phase, dict(attempts=0, returned=0, unknown=0, statuses={}))
        counts['attempts'] += 1
        status = r['status']
        counts['statuses'][status] = counts['statuses'].get(status, 0) + 1
        if status in ('received', 'malformed', 'incomplete'):
            counts['returned'] += 1
        elif status == 'uncertain':
            counts['unknown'] += 1
        else:
            raise ValueError('Unrecognized archived response status: '+status)
    return summary


def audit(repository, *, full=True):
    root = Path(repository).resolve()
    report = dict(status='blocked', repository=str(root), errors=[], files={}, full_archive_verified=False,
                  new_paid_calls=0, historical_checkpoints='PRD-reported until independently checked')
    required = [LUNA/p for p in ('COMPLETION_SEAL.json','COMPLETION_MANIFEST.jsonl','utilities_luna.csv','observed_edges.csv','holdout_edges.csv','raw_responses.jsonl','RUN_CONFIG.lock.json','main/evaluation_seal.json')]
    required += [Path('artifacts/utility_method_appendix_v2/audit')/p for p in ('split.json','outcomes.json','registration.json')]
    for relative in required:
        path = root/relative
        if not path.is_file(): report['errors'].append('Missing materialized source: '+str(relative))
        else: report['files'][str(relative)] = dict(sha256=sha(path), bytes=path.stat().st_size)
    if report['errors']: return report
    report['repository_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    report['inspected_implementation_hashes'] = {p:sha(root/p) for p in (
        'utility_luna_transfer/inputs.py','feature_space_pilot/io.py','feature_space_pilot/budget.py',
        'feature_space_pilot/clients.py','feature_space_pilot/utility_validation/method_appendix/modeling.py',
        'feature_space_pilot/utility_validation/method_appendix/semantic.py')}
    report['working_tree_status'] = subprocess.check_output(['git','status','--short'],cwd=root,text=True)
    # Run the existing loader in the source checkout, without modifying any old artifacts.
    script = '''import json
from utility_luna_transfer.inputs import load
x=load()
print(json.dumps(dict(crosswalk=x.crosswalk,sources=x.sources)))
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(root), MPLCONFIGDIR='/private/tmp/task-preferences-mpl')
    try:
        data = json.loads(subprocess.check_output([sys.executable,'-c',script],cwd=root,env=env,text=True,stderr=subprocess.PIPE))
        report['crosswalk'] = data['crosswalk']
        for p,h in data['sources'].items():
            report['files'][p] = dict(sha256=h,bytes=(root/p).stat().st_size)
        cohorts = {s:[r['id'] for r in data['crosswalk'] if r['split']==s] for s in ('D60','V120','other')}
        if list(map(len,cohorts.values())) != [60,120,330]: raise ValueError('Cohort counts differ')
        report['cohorts'] = cohorts
        edge_sets = []
        n_responses = 0
        for name, expected in [('observed_edges.csv',9510),('holdout_edges.csv',1000)]:
            with (root/LUNA/name).open() as f: rows = list(csv.DictReader(f))
            keys = {tuple(sorted((int(r['a']),int(r['b'])))) for r in rows}
            if len(rows) != expected or len(keys) != expected: raise ValueError('Edge counts or duplicate edges: '+name)
            if any(a==b or not 0<=a<b<510 for a,b in keys): raise ValueError('Invalid edge endpoints')
            if any(r['is_pseudolabel'].lower() != 'false' for r in rows): raise ValueError('Pseudolabel in observed data')
            for r in rows:
                if len(json.loads(r['original_responses'])) != 10 or len(json.loads(r['flipped_responses'])) != 10: raise ValueError('Responses/order count differs')
            count = sum(len(json.loads(r['original_responses'])) + len(json.loads(r['flipped_responses'])) for r in rows)
            n_responses += count
            report[name] = dict(edges=len(rows),responses=count,invalid=sum(int(r['n_invalid']) for r in rows),resolved_majorities=sum(int(r['count_A']) != int(r['count_B']) for r in rows))
            edge_sets.append(keys)
        if edge_sets[0] & edge_sets[1]: raise ValueError('Training and held-out edges overlap')
        if n_responses != 210200: raise ValueError('Response count mismatch')
        # Count raw observations independently; do not reconstruct them from reports.
        with (root/LUNA/'raw_responses.jsonl').open() as f:
            raw_summary = summarize_raw(json.loads(line) for line in f if line.strip())
        report['raw_response_summary'] = raw_summary
        if raw_summary['main']['returned'] != n_responses: raise ValueError('Main returned raw JSONL count mismatch')
        if raw_summary['main']['attempts'] != 210231 or raw_summary['main']['unknown'] != 31: raise ValueError('Main failed-attempt reconciliation differs')
        if raw_summary['pilot']['returned'] != 120: raise ValueError('Pilot response count mismatch')
        report['raw_response_count'] = raw_summary['main']['returned']
        if full:
            proc = subprocess.run([sys.executable,str(LUNA/'review_20261113/verify.py')],cwd=root,env=env,text=True,capture_output=True,timeout=300)
            report['archive_verifier'] = dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
            if proc.returncode: raise ValueError('Historical completion verifier failed; see preserved output')
            report['full_archive_verified'] = True
        else:
            report['errors'].append('Full archive verification not requested; source gate remains blocked')
        report['historical_checkpoints'] = 'Identity, cohorts and response counts checked; metric reproduction pending measurement implementation'
    except (ValueError, OSError, subprocess.SubprocessError, KeyError) as e:
        report['errors'].append(str(e))
        if isinstance(e,subprocess.CalledProcessError): report['loader_stderr'] = e.stderr
    if not report['errors'] and report['full_archive_verified']: report['status'] = 'verified'
    return report
