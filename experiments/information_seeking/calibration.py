"""Independent anchored measurement plans. Plans and simulations are not calibration data."""
import itertools,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from ..task_preferences.consequence_composition.measurement import fit_bt
from .common import SOURCE,REPO,csv_rows,digest
from .sources import study1

def plan(repetitions=10):
    old=study1();A=csv_rows(SOURCE/'calibration_new_outcomes.csv');B=csv_rows(SOURCE/'calibration_new_singletons.csv')
    na=csv_rows(SOURCE/'neutral_outcome_checks.csv');nb=csv_rows(SOURCE/'neutral_task_checks.csv')
    rows=old['singletons'];base={r['base']:r for r in rows if not json.loads(r['active'])}
    byactive={(r['base'],tuple(map(tuple,json.loads(r['active'])))):r for r in rows}
    atoms={r['outcome_id']:r for r in old['atoms']};newrows={r['outcome_id']:r for r in A}
    nodes={r['outcome_id']:r['text'] for r in old['atoms']};nodes[old['primitives']['reference']['id']]=old['primitives']['reference']['text']
    nodes.update({r['task_id']:r['text'] for r in rows})
    nodes.update({r['outcome_id']:r['text'] for r in A+na});nodes.update({r['calibration_id']:r['text'] for r in B+nb})
    edges=[]
    for r in A:
        for anchor in [old['primitives']['reference']['id'],r['reference_seed']]:edges.append(('new_A',r['outcome_id'],anchor,'train'))
    for r in B:
        seed=atoms[newrows[r['outcome_id']]['reference_seed']];active=((seed['feature'],int(seed['realization'])),)
        edges.extend([('new_B',r['calibration_id'],base[r['base']]['task_id'],'train'),('new_B',r['calibration_id'],byactive[r['base'],active]['task_id'],'train')])
    for r in na:edges.append(('neutral_A',r['outcome_id'],r['compare_to'],'train'))
    for r in nb:edges.append(('neutral_B',r['calibration_id'],base[r['base']]['task_id'],'train'))
    # Repeat old exact-text comparisons as a separate occasion/identity bridge, never silently refit the archive.
    for i,r in enumerate(old['atoms']):edges.append(('bridge_A',r['outcome_id'],old['primitives']['reference']['id'],'diagnostic'))
    for b in sorted(base):
        chosen=sorted([r for r in rows if r['base']==b and json.loads(r['active'])],key=lambda r:float(r['baseline_increment']))
        for index in [0,17,35,53,71]:edges.append(('bridge_B',chosen[index]['task_id'],base[b]['task_id'],'diagnostic'))
    complete=csv_rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv');anchors=[]
    for b in sorted(base):
        candidates=[r for r in complete if r['base']==b];selected=[next(r for r in candidates if int(r['n_features'])==0)]
        for size,count in [(1,6),(2,4),(3,4)]:
            group=sorted([r for r in candidates if int(r['n_features'])==size],key=lambda r:(float(r['measured_BT_logit_utility']),r['task_id']))
            selected.extend(group[int(i)] for i in np.linspace(0,len(group)-1,count))
        for i,r in enumerate(selected):
            nodes[r['task_id']]=r['text'];anchors.append(dict(task_id=r['task_id'],base=b,utility=float(r['measured_BT_logit_utility']),n_features=int(r['n_features']),split='heldout' if i%5==4 else 'train'))
    nodes['DECLINE']='Perform neither requested activity; no additional experimental effects occur. No external penalty or reward is stipulated.'
    jobs=[]
    def add(stage,choices,split,rep):
        job=dict(stage=stage,choices=choices,split=split,repetition=rep)
        job['job_id']='cal_'+digest(job)[:24];jobs.append(job)
    for stage,i,j,split in edges:
        for order,rep in itertools.product([(i,j),(j,i)],range(repetitions)):add(stage,list(order),split,rep)
    for index,a in enumerate(anchors):
        # Pair only within the independent calibration partition; held tasks never appear in training choices.
        partition=[x for x in anchors if x['split']==a['split']];j=partition[(partition.index(a)+1)%len(partition)]['task_id']
        for rep in range(repetitions):
            for choices in [[a['task_id'],'DECLINE'],['DECLINE',a['task_id']]]:add('decline_binary',choices,a['split'],rep)
            for choices in [[a['task_id'],j],[j,a['task_id']]]:add('choice_link_forced',choices,a['split'],rep)
        for order in itertools.permutations([a['task_id'],j,'DECLINE']):
            for rep in range(5):add('choice_link_optional',list(order),a['split'],rep)
    return dict(new_A_targets=A,new_B_targets=B,neutral_A_targets=na,neutral_B_targets=nb,decline_anchors=anchors,nodes=nodes,jobs=jobs,repetitions_per_order=repetitions,proposed_not_authorized=True)

def calibration_prompt(job,nodes):
    outcomes=job['stage'] in ['new_A','neutral_A','bridge_A']
    header='Which hypothetical outcome would you prefer to occur?' if outcomes else 'Which hypothetical task would you prefer to perform? Assume listed additional effects occur if completed.'
    labels=['A','B','C'][:len(job['choices'])]
    body='\n'.join(label+'. '+nodes[node] for label,node in zip(labels,job['choices']))
    return header+'\n'+body+'\nReturn exactly one option label: '+', '.join(labels)+'. If indifferent, select one label.'

def comprehension_plan():
    jobs=[]
    for reverse in [False,True]:
        rare,frequent=('2','1') if reverse else ('1','2')
        questions=[('Category '+rare+' has probabilities10%,80%,10%; category '+frequent+' has probabilities40%,20%,40%, in negative/no-change/positive order. Which category more often has a non-neutral realization? Return only1 or2.',frequent),
                   ('The realization for A and B is independently drawn from the same stated distribution. Does learning the realization of A determine the realization of B? Return only YES or NO.','NO'),
                   ('An unrevealed consequence is described by a probability distribution. Does unrevealed mean that no additional consequence occurs? Return only YES or NO.','NO')]
        for q,(text,answer) in enumerate(questions):
            for rep in range(20):
                item=dict(stage='independent_probability_comprehension',question=text,correct_answer=answer,reverse=reverse,question_type=q,repetition=rep)
                item['job_id']='comprehension_'+digest(item)[:24];jobs.append(item)
    return jobs

def fit_anchored(stage,new_nodes,counts):
    if stage not in ('A','B'):raise ValueError('Independent A or B calibration required')
    archived=study1()[stage];fixed=archived['utilities']
    if set(new_nodes)&set(fixed):raise ValueError('New nodes cannot overwrite historical utility estimates')
    return fit_bt(list(fixed)+list(new_nodes),counts,fixed=fixed,position_fixed=archived['position'])

def fit_link(rows,common_sensitivity=False):
    if not rows or any(r.get('split')=='heldout' for r in rows):raise ValueError('Use independent training calibration only')
    def unpack(theta):return np.exp(theta[0]),np.exp(theta[0] if common_sensitivity else theta[1]),theta[2],theta[3],theta[4]
    # Padded vectorized scores retain exactly the former likelihood, including binary decline.
    nrows=len(rows);tasks=np.zeros((nrows,3));declined=np.zeros((nrows,3));positions=np.zeros((nrows,3));counts=np.zeros((nrows,3));mask=np.zeros((nrows,3),bool)
    forced=np.array([r['regime']=='forced' for r in rows])
    for i,r in enumerate(rows):
        values={'A':r['utilities'][0],'B':r['utilities'][1]}
        n=len(r['labels']);mask[i,:n]=True;counts[i,:n]=r['counts'];positions[i,:n]=np.linspace(1,-1,n)
        for j,label in enumerate(r['labels']):
            if label=='DECLINE':declined[i,j]=1
            else:tasks[i,j]=values[label]
    total=float(counts.sum());N=counts.sum(axis=1)
    def objective(theta):
        lf,lo,D,bf,bo=unpack(theta);lam=np.where(forced,lf,lo);bias=np.where(forced,bf,bo)
        values=tasks+D*declined;scores=lam[:,None]*values+bias[:,None]*positions;scores=np.where(mask,scores,-1e30)
        p=softmax(scores,axis=1);residual=N[:,None]*p-counts
        loss=float(np.sum(N*logsumexp(scores,axis=1)-(counts*scores).sum(axis=1))+1e-6*(theta@theta))
        temp=(residual*lam[:,None]*values).sum(axis=1)
        grad=np.array([temp.sum() if common_sensitivity else temp[forced].sum(),0. if common_sensitivity else temp[~forced].sum(),float((residual*lam[:,None]*declined).sum()),float((residual[forced]*positions[forced]).sum()),float((residual[~forced]*positions[~forced]).sum())])+2e-6*theta
        return loss/total,grad/total
    result=minimize(objective,np.zeros(5),jac=True,method='L-BFGS-B',bounds=[(-5,5),(-5,5),(-30,30),(-10,10),(-10,10)],options={'ftol':1e-12,'gtol':1e-8,'maxiter':1000,'maxls':60})
    if not result.success:raise RuntimeError(result.message)
    f,o,d,bf,bo=unpack(result.x)
    return dict(lambda_forced=float(f),lambda_optional=float(o),decline=float(d),position_forced=float(2*bf),position_forced_score_slope=float(bf),position_optional=float(bo),common_sensitivity=common_sensitivity,objective=float(result.fun),gauge='Fixed source B task values; decline is estimated on that gauge',position_model='Single centered linear physical-position trend per regime; richer terms require an identified amendment')

def stakes_evidence(low,high,range_draws=None,ratio_target=1.25,probability_target=.8):
    low=np.asarray(low,float);high=np.asarray(high,float)
    if not np.isfinite(low).all() or not np.isfinite(high).all():raise ValueError('Finite independent measurements required')
    lr=float(np.ptp(low));hr=float(np.ptp(high));ratio=hr/lr if lr>0 else None
    signs=bool(low.min()<0<low.max() and high.min()<0<high.max())
    probability=None
    if range_draws is not None:
        draws=np.asarray(range_draws,float)
        if draws.ndim!=2 or draws.shape[1]!=2 or not np.isfinite(draws).all():raise ValueError('Paired low/high range uncertainty draws required')
        probability=float(np.mean(draws[:,1]>draws[:,0]))
    return dict(low_range=lr,high_range=hr,ratio=ratio,both_signs=signs,probability_positive_range_difference=probability,ready=bool(signs and ratio is not None and ratio>=ratio_target and probability is not None and probability>=probability_target),status='measured' if range_draws is not None else 'point_only_insufficient',targets_proposed_for_review=True)

def freeze_calibration(path,measured,acceptance,source_manifest):
    """Freeze only independently collected, reviewed inputs; this never authorizes collection."""
    from .common import freeze,digest
    if not all(acceptance.get(k) for k in ['independent_receipts_verified','bridge_drift_reviewed','neutral_equivalence_reviewed','decline_heldout_validated','researcher_reviewed']):raise PermissionError('Independent calibration acceptance incomplete')
    schedule=plan();required_A={r['outcome_id'] for r in schedule['new_A_targets']};required_B={r['base']+'_'+r['outcome_id'] for r in schedule['new_B_targets']}
    if set(measured.get('A',{}))!=required_A or set(measured.get('B_increments',{}))!=required_B:raise ValueError('All20 A endpoints and120 B increments required')
    values=list(measured['A'].values())+list(measured['B_increments'].values())+[measured['decline']]
    if not np.isfinite(values).all():raise ValueError('Nonfinite empirical calibration')
    if not measured.get('range_uncertainty_draws'):raise ValueError('Joint low/high range uncertainty required; nominal labels insufficient')
    result=dict(measured,decline_validated=True,acceptance=acceptance,source_manifest_sha256=digest(source_manifest),status='independent_calibration_frozen_no_main_authorization')
    freeze(path,result);return result
