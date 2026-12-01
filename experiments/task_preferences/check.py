"""Count materialized rows; reject missing cells, tampering and fold leakage."""
from collections import Counter, defaultdict
from statistics import mean
from .design import generate, splits, FACTORS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(rows, trials, folds, seed=42):
    expected_rows, expected_trials = generate(seed)
    by_id = {r['stimulus_id']:r for r in rows}
    require(len(rows) == len(by_id) == 960, 'Expected 960 unique descriptions')
    require(len({r['task_id'] for r in rows}) == 320, 'Expected 320 tasks')
    require(len({r['text'] for r in rows}) == 960, 'Exact duplicate text')
    require(by_id == {r['stimulus_id']:r for r in expected_rows}, 'Template, stance, metadata or inventory differs')
    for key, count, levels in [('task_id',3,320), ('action',120,8), ('content',48,20), ('stance',480,2), ('wording',320,3)]:
        counts = Counter(r[key] for r in rows)
        require(len(counts) == levels and set(counts.values()) == {count}, 'Unbalanced '+key)
    require(set(Counter((r['action'],r['content']) for r in rows).values()) == {6}, 'Action-content crossing')
    require(len(trials) == 4800 and len({r['trial_id'] for r in trials}) == 4800, 'Trial IDs/count')
    require({r['trial_id']:r for r in trials} == {r['trial_id']:r for r in expected_trials}, 'Trial manifest/text/repetitions differ')
    require(set(Counter(r['stimulus_id'] for r in trials).values()) == {5}, 'Five repeats required')
    expected_folds = splits(rows, seed)
    require(set(folds) == set(expected_folds), 'Missing split scheme')
    fold_report = {}
    for scheme, data in folds.items():
        index = {r['stimulus_id']:r['fold'] for r in data}
        require(len(data) == len(index) == 960 and set(index) == set(by_id), 'Incomplete OOF coverage')
        require(index == {r['stimulus_id']:r['fold'] for r in expected_folds[scheme]}, 'Frozen fold assignment differs')
        group_folds = defaultdict(set)
        for r in rows:
            group = (r['action'],r['content']) if scheme == 'primary' else r[scheme]
            group_folds[group].add(index[r['stimulus_id']])
        require(all(len(v) == 1 for v in group_folds.values()), 'Forbidden group overlap')
        counts = Counter(index.values())
        expected_count = {'primary':192,'wording':320,'content':192,'action':240}[scheme]
        require(set(counts.values()) == {expected_count}, 'Unequal fold sizes')
        if scheme == 'primary':
            for fold in counts:
                training = [r for r in rows if index[r['stimulus_id']] != fold]
                require(len({r['action'] for r in training}) == 8 and len({r['content'] for r in training}) == 20, 'Missing training factor coverage')
        fold_report[scheme] = dict(sorted(counts.items()))
    lengths = {}
    for factor in FACTORS:
        lengths[factor] = {}
        for level in sorted({r[factor] for r in rows}):
            group = [r for r in rows if r[factor] == level]
            lengths[factor][level] = {k:dict(min=min(r[k] for r in group), max=max(r[k] for r in group), mean=mean(r[k] for r in group)) for k in ('character_count','word_count','token_count')}
    return dict(status='structural_checks_passed_semantic_review_pending', tasks=320, descriptions=len(rows), trials=len(trials), descriptions_per_task=3,
                descriptions_per_stance=480, descriptions_per_action=120, descriptions_per_content=48,
                descriptions_per_action_content=6, calls_per_description=5,
                folds=fold_report, length_by_factor=lengths, semantic_feature_counts='not generated; not zero')
