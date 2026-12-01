"""Public checkout replay without local home paths, network, or original archives.

The original sealed run stays byte-for-byte intact. Legacy inputs are restored
only inside a temporary directory for the unchanged measurement computation.
"""
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from experiments.task_preferences.outcome_validation.analysis import select, report
from experiments.task_preferences.outcome_validation.stage import parse_receipt

BASE = Path(__file__).resolve().parents[1]
RUN = BASE / 'artifacts/task_preferences/outcome_measurement_20261201_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inside(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Manifest path escapes its root')
    return target


def verify_archive():
    seal = read(RUN / 'COMPLETION_SEAL.json')
    manifest = RUN / 'COMPLETION_MANIFEST.jsonl'
    if sha(manifest) != seal['manifest_sha256']:
        raise ValueError('Original completion manifest changed')
    count = 0
    for line in manifest.read_text().splitlines():
        entry = json.loads(line)
        path = inside(RUN, entry['path'])
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError('Original sealed artifact differs: ' + entry['path'])
        count += 1
    if count != seal['files']:
        raise ValueError('Original seal count differs')
    # Verify archived acquisition-time snapshots using names, not historic home paths.
    for old_path, expected in read(RUN / 'code.lock.json').items():
        if sha(RUN / 'source_code' / Path(old_path).name) != expected:
            raise ValueError('Archived source snapshot changed')
    amendment = read(RUN / 'reporting/reporting_fix_001/AMENDMENT.json')
    if sha(BASE / 'experiments/task_preferences/outcome_validation/analysis.py') != amendment['patched_source_sha256']:
        raise ValueError('Current analysis does not match the audited reporting correction')
    return dict(status='pass', files_verified=count, original_seal_sha256=sha(RUN/'COMPLETION_SEAL.json'), new_api_calls=0)


def load_accepted():
    jobs = []
    for phase in ('development', 'validation', 'final'):
        jobs.extend(read(RUN / (phase + '_jobs.lock.json')))
    if len(jobs) != 4050 or len({j['job_id'] for j in jobs}) != 4050:
        raise ValueError('Expected exactly 4,050 distinct logical samples')
    mapping = read(RUN / 'ACCEPTED_SAMPLES.lock.json')['logical_to_attempt']
    records = []
    with sqlite3.connect((RUN / 'ledger_snapshot.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        for job in jobs:
            attempt = mapping[job['job_id']]
            row = db.execute('SELECT state, request, response FROM jobs WHERE id=?', (attempt,)).fetchone()
            expected_request = job if attempt == job['job_id'] else dict(job, job_id=attempt, logical_job_id=job['job_id'], review_id='RECOVERY_REVIEW_001')
            if not row or row[0] != 'complete' or json.loads(row[1]) != expected_request:
                raise ValueError('Accepted sample identity/state differs')
            record = json.loads(row[2])
            if record != read(RUN / 'receipts' / attempt / 'response.json'):
                raise ValueError('Ledger and raw receipt differ')
            parsed = parse_receipt(record['body'], job['low'], job['high'])
            if any(record[k] != parsed[k] for k in ('raw', 'score', 'status')):
                raise ValueError('Strict score parser does not reproduce the receipt')
            records.append(record)
        states = dict(db.execute('SELECT state, COUNT(*) FROM jobs GROUP BY state'))
        known, unknown = db.execute('SELECT SUM(cost)/1e12, SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END)/1e12 FROM jobs').fetchone()
    if states != {'complete':4050, 'unknown':12} or known + unknown >= 10:
        raise ValueError('Closed-run counts or cost bounds differ')
    raw_ids = []
    with (RUN / 'raw_responses.jsonl').open() as handle:
        for line in handle:
            raw_ids.append(json.loads(line)['job']['job_id'])
    if len(raw_ids) != 4062 or len(set(raw_ids)) != 4062:
        raise ValueError('Raw attempt stream count differs')
    budget = dict(states=states, network_attempts=len(raw_ids), known_cost_estimate_usd=known,
                  unknown_liability_usd=unknown, total_accounted_usd=known+unknown)
    return records, read(RUN / 'outcomes.lock.json'), budget


def source_edges(name):
    manifest = read(RUN / 'source_inputs/MANIFEST.json')
    key = 'artifacts/utility_engineering_luna_replication_v3/' + name
    entry = manifest[key]
    path = inside(RUN, entry['copy'])
    if sha(path) != entry['sha256']:
        raise ValueError('Copied historical choices changed')
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row['a'], row['b'] = int(row['a']), int(row['b'])
        for field in ('original_responses', 'flipped_responses'):
            row[field] = json.loads(row[field])
    return rows


@contextmanager
def legacy_sources_in_temporary_directory():
    """The archived computation expects old relative fit paths; never edit its inputs."""
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='task-preference-replay-') as temporary:
        root = Path(temporary)
        for old_path, entry in read(RUN / 'source_inputs/MANIFEST.json').items():
            original = inside(RUN, entry['copy'])
            if sha(original) != entry['sha256']:
                raise ValueError('Historical input hash changed')
            restored = inside(root, old_path)
            restored.parent.mkdir(parents=True, exist_ok=True)
            restored.write_bytes(original.read_bytes())
        output = root / 'recomputed'
        output.mkdir()
        try:
            os.chdir(root)
            yield output
        finally:
            os.chdir(previous)


def numeric_equal(first, second):
    """Explicit cross-platform float tolerance; identities, counts and gates stay exact."""
    if isinstance(first, bool) or isinstance(second, bool):
        return type(first) is type(second) and first == second
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(numeric_equal(first[k],second[k]) for k in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(numeric_equal(a,b) for a,b in zip(first,second))
    if isinstance(first, (int,float)) and isinstance(second, (int,float)):
        if isinstance(first,int) or isinstance(second,int):
            return first == second
        return math.isclose(first,second,rel_tol=1e-6,abs_tol=1e-8)
    return type(first) is type(second) and first == second


def numeric_file_equal(first, second):
    if first.suffix == '.json':
        return numeric_equal(read(first),read(second))
    with first.open(newline='') as handle:
        left=list(csv.DictReader(handle))
    with second.open(newline='') as handle:
        right=list(csv.DictReader(handle))
    if len(left)!=len(right):return False
    exact={'id','outcome_id','category','cohort','description','prompt_id','n_valid','a','b','position','wins','n'}
    for a,b in zip(left,right):
        if a.keys()!=b.keys():return False
        for key in a:
            if a[key] == b[key]:continue
            if key in exact:return False
            try:
                if not numeric_equal(float(a[key]),float(b[key])):return False
            except ValueError:return False
    return True


def replay_results():
    integrity = verify_archive()
    records, roster, budget = load_accepted()
    train, heldout = source_edges('observed_edges.csv'), source_edges('holdout_edges.csv')
    with legacy_sources_in_temporary_directory() as output:
        selected = select(output, [r for r in records if r['job']['phase']=='development'], roster, train)
        report(output, records, roster, heldout, selected)
        expected = {
            'selection.lock.json':'selection.lock.json',
            'measurement_report.json':'measurement_report.corrected.json',
            'outcome_ratings.csv':'outcome_ratings.csv',
            'development_prompt_comparison.csv':'development_prompt_comparison.csv',
            'final330_both_endpoints_choice_predictions.csv':'final330_both_endpoints_choice_predictions.csv',
            'all_eligible_choice_predictions.csv':'all_eligible_choice_predictions.csv',
        }
        matches = {new:sha(output/new)==sha(RUN/old) for new,old in expected.items()}
        compatible={new:matches[new] or numeric_file_equal(output/new,RUN/old) for new,old in expected.items()}
        if not all(compatible.values()):
            raise ValueError('Public checkout replay differs beyond declared float tolerance: ' + str(compatible))
    return dict(status='pass', new_api_calls=0, files_verified=integrity['files_verified'],
                accepted_samples=len(records), exact_outputs=matches, matching_outputs=compatible,
                comparison='byte-identical' if all(matches.values()) else 'numeric: rtol=1e-6, atol=1e-8; counts, IDs and gates exact', budget=budget,
                gate_status=read(RUN/'measurement_report.corrected.json')['gate_status'])
