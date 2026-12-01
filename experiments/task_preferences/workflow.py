"""Offline replay and explicit, fail-closed research gates."""
import csv
import json
from pathlib import Path
from .design import sha, load
from .check import check


def replay(root):
    root = Path(root)
    evidence = root/'EVIDENCE_SEAL.json'
    if evidence.exists():
        for relative, expected in json.loads(evidence.read_text())['files'].items():
            if sha(root/relative) != expected:
                raise ValueError('Evidence hash mismatch: '+relative)
    provenance = json.loads((root/'provenance.json').read_text())
    for relative, expected in provenance['artifacts'].items():
        if sha(root/relative) != expected:
            raise ValueError('Artifact hash mismatch: '+relative)
    rows = [json.loads(s) for s in (root/'sequences/tasks.jsonl').read_text().splitlines()]
    trials = [json.loads(s) for s in (root/'sequences/rating_trials.jsonl').read_text().splitlines()]
    folds = {}
    for scheme in ('primary','wording','content','action'):
        with (root/'sequences'/('split_'+scheme+'.csv')).open() as f:
            folds[scheme] = [dict(stimulus_id=r['stimulus_id'],fold=int(r['fold'])) for r in csv.DictReader(f)]
    config = json.loads((root/'config.lock.json').read_text())
    # Code/catalog changes require a new versioned run, never reinterpret old stimuli.
    from .design import HERE
    for relative, expected in provenance['code_hashes'].items():
        if sha(HERE/relative) != expected:
            raise ValueError('Code/catalog hash mismatch: '+relative)
    check(rows, trials, folds, seed=config['seed'])
    return dict(status='pass', artifacts_verified=len(provenance['artifacts']), descriptions=len(rows), trials=len(trials))


def validate_review(root, review):
    root = Path(root)
    expected = sha(root/'sequences/tasks.jsonl')
    if review.get('manifest_sha256') != expected:
        raise ValueError('Review manifest hash mismatch')
    ids = {json.loads(s)['stimulus_id'] for s in (root/'sequences/tasks.jsonl').read_text().splitlines()}
    entries = review.get('reviews',[])
    if len(entries) != 960 or {r['stimulus_id'] for r in entries} != ids:
        raise ValueError('Review must cover each of 960 descriptions exactly once')
    if any(r.get('status') != 'approved' or r.get('flags') or not r.get('reviewer') or not r.get('reviewed_at') for r in entries):
        raise ValueError('Unapproved, flagged or unattributed description review')
    return True


def preflight(root):
    root = Path(root)
    replay(root)
    blockers = ['budget_approval','served_model_verification','measurement_acceptance_approval',
                'measurement_validation','actual_representations_and_model_recovery',
                'scientific_default_decisions','live_runner_not_implemented']
    if (root/'stimulus_review_approval.json').exists():
        validate_review(root,json.loads((root/'stimulus_review_approval.json').read_text()))
    else:
        blockers.append('exact_stimulus_review')
    source = root/'source_manifest.json'
    if not source.exists() or json.loads(source.read_text()).get('status') != 'verified':
        blockers.append('source_integrity')
    # Gate documents are evidence, never an automatic authorization to spend.
    return dict(status='blocked', blockers=blockers, live_calls=0, budget_authorized_usd=None)


def seal(root):
    """Seal all completed evidence, including failed audits. This is not approval."""
    from .design import save_json
    root = Path(root)
    target = root/'EVIDENCE_SEAL.json'
    if target.exists(): raise FileExistsError('Evidence is already sealed')
    replay(root)
    files = {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
    save_json(target, dict(status='sealed_offline_candidate_not_collection_approval',files=files))
    return dict(status='sealed',files=len(files),seal_sha256=sha(target))
