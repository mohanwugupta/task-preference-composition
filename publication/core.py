"""Verify the public aggregate release without exposing or requiring raw receipts."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,kendalltau

BASE=Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_public():
    manifest=json.loads((BASE/'PUBLIC_MANIFEST.json').read_text())
    for relative,expected in manifest['files'].items():
        p=(BASE/relative).resolve()
        if not p.is_relative_to(BASE) or sha(p)!=expected:
            raise ValueError('Public export changed: '+relative)
    report=json.loads((BASE/'results/measurement_report.json').read_text())
    with (BASE/'results/outcome_ratings.csv').open() as f:rows=list(csv.DictReader(f))
    if len(rows)!=510 or len({r['id'] for r in rows})!=510:raise ValueError('Original 510 IDs required')
    counts={c:sum(r['cohort']==c for r in rows) for c in ('D60','V120','other')}
    if counts!={'D60':60,'V120':120,'other':330}:raise ValueError('Historical cohorts differ')
    if any(int(r['n_valid'])!=5 for r in rows):raise ValueError('Five accepted samples per selected outcome required')
    reproduced={}
    for cohort in counts:
        group=[r for r in rows if r['cohort']==cohort]
        x=np.array([float(r['mean_rating']) for r in group]);y=np.array([float(r['source_augmented_utility']) for r in group]);p=np.array([float(r['source_augmented_calibrated_rating']) for r in group])
        actual=dict(spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic),rmse=float(np.sqrt(np.mean((p-y)**2))))
        expected=report['cohorts'][cohort]['metrics']['source_augmented']
        if any(not np.isclose(v,expected[k],rtol=1e-8,atol=1e-10) for k,v in actual.items()):raise ValueError('Published outcome metrics differ')
        reproduced[cohort]=actual
    for scope in ('final330_both_endpoints','all_eligible'):
        with (BASE/'results'/(scope+'_choice_predictions.csv')).open() as f:edges=list(csv.DictReader(f))
        n=np.array([int(r['n']) for r in edges]);q=np.array([int(r['wins'])/int(r['n']) for r in edges])
        p=np.clip([float(r['rating_probability']) for r in edges],1e-5,1-1e-5);b=np.clip([float(r['observed_only_probability']) for r in edges],1e-5,1-1e-5)
        loss=float(np.average(-q*np.log(p)-(1-q)*np.log(1-p),weights=n));baseline=float(np.average(-q*np.log(b)-(1-q)*np.log(1-b),weights=n))
        expected=report['choices'][scope]
        if not np.isclose(loss,expected['log_loss']) or not np.isclose(baseline,expected['baseline_log_loss']):raise ValueError('Published choice scores differ')
        reproduced[scope]=dict(log_loss=loss,baseline_log_loss=baseline,delta=loss-baseline)
    if report['gate_status']!='fail_stop_primary_task_ratings' or report['gates']['heldout_choice'] is not False:raise ValueError('Failed gate must remain explicit')
    return dict(status='pass',public_files_verified=len(manifest['files']),outcomes=510,cohorts=counts,new_api_calls=0,raw_artifacts_included=False,reproduced_aggregate_metrics=reproduced,measurement_gate=report['gate_status'])
