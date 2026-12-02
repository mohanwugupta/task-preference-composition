"""Human-readable measured values and frozen predictions, exported offline."""
from pathlib import Path
import argparse
import numpy as np
from ..common import read,freeze,sha,csv_write
from ..semantic_v2.workflow import load


def bootstrap_interval(bootstrap,node,baseline=None):
    names=bootstrap['parameters'];draws=np.asarray(bootstrap['draws'],float)
    if len(set(names))!=len(names) or draws.ndim!=2 or draws.shape[1]!=len(names) or not np.isfinite(draws).all():raise ValueError('Invalid aligned parameter draws')
    values=draws[:,names.index(node)]
    if baseline is not None:values=values-draws[:,names.index(baseline)]
    return np.quantile(values,[.025,.975]).tolist()


def run(root):
    root=Path(root);out=root/'researcher_tables'
    if (out/'TABLES_SEAL.json').exists():return
    if not (root/'EXPERIMENT_COMPLETE.json').exists():raise PermissionError('Data and scoring must finish first')
    data=load(read(root/'config.json')['catalog_path']);tasks=data['tasks'];A=read(root/'fits/A_BT.json');B=read(root/'fits/B_BT.json');D=read(root/'secondary/D_conditional_BT.json')
    ab=read(root/'fits/A_bootstrap.json');bb=read(root/'fits/B_bootstrap.json');joint=read(root/'results/JOINT_GRAPH_BOOTSTRAP.json');pred=read(root/'predictions/task_predictions.json')['predictions']
    bases={t['base']:t['id'] for t in tasks if t['n_features']==0};out.mkdir(exist_ok=True)
    rows=[]
    for t in data['outcomes']:
        rows.append(dict(outcome_id=t['id'],feature=t['feature'],realization=t['realization'],dimension=t['dimension'],text=t['text'],A_logit_utility=A['utilities'][t['id']],parametric_interval=bootstrap_interval(ab,t['id']),source_ids=t.get('source_ids',[]),construct_change=t.get('construct_change',''),scale='A standalone-outcome reference scale; not the B task scale'))
    csv_write(out/'atomic_outcome_values_72.csv',rows)
    rows=[]
    for t in tasks:
        if t['n_features']>1:continue
        base=bases[t['base']]
        rows.append(dict(task_id=t['id'],base=t['base'],active=t['active'],text=t['text'],B_logit_utility=B['utilities'][t['id']],utility_interval=bootstrap_interval(bb,t['id']),baseline_increment=B['utilities'][t['id']]-B['utilities'][base],increment_interval=bootstrap_interval(bb,t['id'],base),scope='Parametric observed-B graph refits, shared baseline covariance retained'))
    csv_write(out/'baseline_singleton_values_438.csv',rows)
    ids=[t['id'] for t in tasks];draws=np.array([[r['D']['utilities'][i] for i in ids] for r in joint['draws']]);index={node:i for i,node in enumerate(ids)};rows=[]
    for t in tasks:
        k=index[t['id']];base=bases[t['base']];delta=draws[:,k]-draws[:,index[base]]
        row=dict(task_id=t['id'],base=t['base'],n_features=t['n_features'],active=t['active'],triplets=t['triplets'],text=t['text'],measured_BT_logit_utility=D['utilities'][t['id']],utility_interval=np.quantile(draws[:,k],[.025,.975]).tolist(),baseline_increment=D['utilities'][t['id']]-D['utilities'][base],increment_interval=np.quantile(delta,[.025,.975]).tolist(),estimation_stage='B reused anchor' if t['n_features']<=1 else 'D conditional on frozen B')
        row.update({'predicted_'+m:v for m,v in pred[t['id']].items()});rows.append(row)
    csv_write(out/'all_task_values_and_predictions_4164.csv',rows)
    (out/'README.md').write_text('These are measured Bradley–Terry logit values, not dollar rewards or absolute psychological utilities. A has its own no-change reference; B/D use the task baseline gauge. Do not equate A and B scales. All72 atomic rows,438 baseline/singletons and4164 unique tasks are included. Every predicted value comes from the prospective primary seal; no D labels trained those primary predictors. Intervals are100 parametric graph-refit percentiles conditional on the finite inventory and fitted independent-binomial model. Task intervals propagate B anchor uncertainty into D; baseline increments use paired draws so shared-node covariance is preserved. They are not iid-edge or arbitrary-task-population confidence intervals. Raw missing replies were never losses or repeated measurements. See the complete report, missingness policies and raw-response ledger.\n')
    freeze(out/'TABLES_SEAL.json',dict(files={p.name:sha(p) for p in out.iterdir() if p.is_file()},A_fit=sha(root/'fits/A_BT.json'),B_fit=sha(root/'fits/B_BT.json'),D_fit=sha(root/'secondary/D_conditional_BT.json'),primary_seal=sha(root/'predictions/PREDICTIONS_SEAL.json'),joint_bootstrap=sha(root/'results/JOINT_GRAPH_BOOTSTRAP.json'),source_sha256=sha(__file__)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
