"""Readable factorial enumeration. No solver, credentials, ratings, or network."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path
import platform

HERE = Path(__file__).resolve().parent
FACTORS = ('action', 'content', 'stance', 'wording')


def load(name):
    return json.loads((HERE / name).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate(seed=42):
    primitives, templates = load('primitives.json'), load('templates.json')
    rows = []
    for action in primitives['actions']:
        for content in primitives['contents']:
            for stance in primitives['stances']:
                task_id = f"{action}__{content['id']}__{stance}"
                for wording in primitives['wordings']:
                    template = templates['actions'][action][wording]
                    text = template.format(proposition=content['proposition'], **templates['stance_slots'][stance])
                    rows.append(dict(task_id=task_id, stimulus_id=f'{task_id}__{wording}',
                                     action=action, content=content['id'], stance=stance, wording=wording,
                                     text=text, proposition=content['proposition'],
                                     template_id=f'{action}__{wording}', template_version=templates['version'],
                                     character_count=len(text), word_count=len(text.split()),
                                     token_count=len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)),
                                     tokenizer='unicode_words_and_punctuation_v1',
                                     semantic_feature_count=None))
    # These are independent fresh requests, not a sequential participant session.
    trials = [dict(trial_id=f"{r['stimulus_id']}__r{rep:02d}", stimulus_id=r['stimulus_id'],
                   repetition=rep, text=r['text'], **{f:r[f] for f in FACTORS})
              for r in rows for rep in range(1, 6)]
    random.Random(seed).shuffle(trials)
    return rows, trials


def splits(rows, seed=42):
    p = load('primitives.json')
    actions = p['actions'][:]
    contents = [c['id'] for c in p['contents']]
    rng = random.Random(seed)
    rng.shuffle(actions)
    rng.shuffle(contents)
    ai, ci = {x:i for i,x in enumerate(actions)}, {x:i for i,x in enumerate(contents)}
    schemes = {s:[] for s in ('primary', 'wording', 'content', 'action')}
    for r in rows:
        folds = dict(primary=(ai[r['action']] + ci[r['content']]) % 5,
                     wording=p['wordings'].index(r['wording']),
                     content=ci[r['content']] // 4, action=ai[r['action']] // 2)
        for scheme, fold in folds.items():
            schemes[scheme].append(dict(stimulus_id=r['stimulus_id'], fold=fold))
    return schemes


def build(destination, seed=42):
    from .check import check
    from .review import render
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)  # never overwrite an experimental run
    (root / 'sequences').mkdir()
    rows, trials = generate(seed)
    folds = splits(rows, seed)
    report = check(rows, trials, folds, seed=seed)
    for name, data in [('tasks', rows), ('rating_trials', trials)]:
        write_csv(root / 'sequences' / (name + '.csv'), data)
        (root / 'sequences' / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in data))
    for scheme, data in folds.items():
        write_csv(root / 'sequences' / ('split_' + scheme + '.csv'), data)
    # Audit the real request order with lengths attached; no high-cardinality text dump.
    by_id = {r['stimulus_id']:r for r in rows}
    audit = [dict(**{f:r[f] for f in FACTORS},
                  repetition=r['repetition'], **{k:by_id[r['stimulus_id']][k] for k in ('character_count','word_count','token_count')}) for r in trials]
    write_csv(root / 'sequences' / 'sweetpea_audit.csv', audit)
    config = dict(load('config.json'), seed=seed)
    save_json(root / 'config.lock.json', config)
    for name in ('primitives.json', 'templates.json', 'decisions.jsonl', 'predictions.jsonl'):
        (root/name).write_bytes((HERE/name).read_bytes())
    (root/'prompts').mkdir()
    for p in (HERE/'prompts').glob('*.txt'):
        (root/'prompts'/p.name).write_bytes(p.read_bytes())
    save_json(root/'source_snapshot.json', load('source_snapshot/sources.json'))
    manifest_hash = sha(root / 'sequences/tasks.jsonl')
    (root / 'stimulus_review.html').write_text(render(rows, manifest_hash))
    save_json(root / 'checks.json', report)
    # Retain executable source, not only hashes, so later code changes remain auditable.
    source_files = {str(p.relative_to(HERE)):p for p in sorted(HERE.rglob('*'))
                    if p.is_file() and p.suffix in ('.py','.json','.html','.js','.txt') and '__pycache__' not in p.parts}
    for relative, source in source_files.items():
        target = root/'source_code/experiments/task_preferences'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read_bytes())
    save_json(root / 'provenance.json', dict(seed=seed, python_version=platform.python_version(), unicode_version=__import__('unicodedata').unidata_version, stimulus_manifest_sha256=manifest_hash,
                code_hashes={relative:sha(p) for relative,p in source_files.items()},
                artifacts={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()}))
    return report
