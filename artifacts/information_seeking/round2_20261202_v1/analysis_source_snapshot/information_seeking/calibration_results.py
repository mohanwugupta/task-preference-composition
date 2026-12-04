"""Independent calibration estimates, held-out replay and empirical stakes diagnostics."""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone
import json,sqlite3
import numpy as np
from scipy.special import softmax,expit
from .common import read,freeze,sha,digest,canonical,csv_rows,csv_write,REPO,SOURCE
from .sources import study1,inventory
from .calibration import fit_anchored,fit_link,stakes_evidence
from ..task_preferences.consequence_composition.measurement import fit_bt,probability

def receipts(root):
    conn=sqlite3.connect('file:'+str((Path(root)/'jobs.sqlite').resolve())+'?mode=ro',uri=True)
    result=[json.loads(s) for s, in conn.execute('select response from jobs where response is not null')];conn.close();return result

def pair_counts(records,stages):
    counts={}
    for rec in records:
        j=rec['job']
        if j['stage'] not in stages:continue
        choices=j['original']['choices'];i,k=sorted(choices);z=1 if choices[0]==i else -1
        row=counts.setdefault((i,k,z),dict(i=i,j=k,z=z,n=0,wins=0,role='train',attempts=0));row['attempts']+=1
        if rec['status']=='valid':row['n']+=1;row['wins']+=j['answer_to_node'][rec['answer']]==i
    return list(counts.values())

def link_rows(records,split):
    values={r['task_id']:float(r['measured_BT_logit_utility']) for r in csv_rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv')}
    grouped={}
    for rec in records:
        j=rec['job']
        if j['stage'] not in ['decline_binary','choice_link_forced','choice_link_optional'] or j['split']!=split or rec['status']!='valid':continue
        choices=j['original']['choices'];tasks=sorted(n for n in choices if n!='DECLINE');labels={n:label for n,label in zip(tasks,['A','B'])};labels['DECLINE']='DECLINE'
        key=(j['stage'],tuple(choices));row=grouped.setdefault(key,dict(stage=j['stage'],choices=choices,utilities=[values[tasks[0]],values[tasks[1]] if len(tasks)>1 else 0.],labels=[labels[n] for n in choices],regime='forced' if j['stage']=='choice_link_forced' else 'optional',counts=[0]*len(choices),split=split))
        chosen=j['answer_to_node'][rec['answer']];row['counts'][choices.index(chosen)]+=1
    return list(grouped.values())

def link_probabilities(row,fit):
    task={'A':row['utilities'][0],'B':row['utilities'][1],'DECLINE':fit['decline']};forced=row['regime']=='forced'
    lam=fit['lambda_forced'] if forced else fit['lambda_optional'];bias=fit.get('position_forced_score_slope',fit['position_forced']/2) if forced else fit['position_optional']
    return softmax(lam*np.array([task[l] for l in row['labels']])+bias*np.linspace(1,-1,len(row['labels'])))

def freeze_training_link(root):
    root=Path(root)
    if (root/'HELDOUT_PREDICTION_SEAL.json').exists():return
    train=link_rows(receipts(root),'train');fit=fit_link(train);common=fit_link(train,common_sensitivity=True)
    archive=study1();benchmark=dict(decline=fit['decline'],lambda_forced=1.,lambda_optional=1.,position_forced=archive['B']['position'],position_forced_score_slope=archive['B']['position']/2,position_optional=0.,scope='Mandatory archived forced link; optional unit-link+train-calibrated decline is separately labeled sensitivity')
    freeze(root/'fits/LINK_SEPARATE.json',fit);freeze(root/'fits/LINK_COMMON.json',common);freeze(root/'fits/LINK_ARCHIVED_BENCHMARK.json',benchmark)
    schedule=read(root/'calibration_plan.json');values={a['task_id']:a['utility'] for a in schedule['decline_anchors']}
    held=[]
    for j in read(root/'jobs_plan.json'):
        if j['split']!='heldout':continue
        choices=j['original']['choices'];tasks=sorted(n for n in choices if n!='DECLINE');labels={n:l for n,l in zip(tasks,['A','B'])};labels['DECLINE']='DECLINE'
        row=dict(utilities=[values[tasks[0]],values[tasks[1]] if len(tasks)>1 else 0],labels=[labels[n] for n in choices],regime='forced' if j['stage']=='choice_link_forced' else 'optional')
        held.append(dict(job_id=j['job_id'],choices=choices,predictions={name:link_probabilities(row,f).tolist() for name,f in [('separate',fit),('common',common),('archived_unit_sensitivity',benchmark)]}))
    freeze(root/'fits/HELDOUT_PREDICTIONS.json',held)
    freeze(root/'HELDOUT_PREDICTION_SEAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),training_receipt_ids=sorted(r['job']['job_id'] for r in receipts(root) if r['job']['split']=='train' and r['job']['stage'].startswith(('decline','choice_link'))),files={str(p.relative_to(root)):sha(p) for p in (root/'fits').glob('*.json')},heldout_jobs=len(held),no_heldout_responses_used=True))

def score_heldout(root,records):
    root=Path(root);seal=read(root/'HELDOUT_PREDICTION_SEAL.json')
    for name,h in seal['files'].items():assert sha(root/name)==h
    saved={r['job_id']:r for r in read(root/'fits/HELDOUT_PREDICTIONS.json')};sums=defaultdict(lambda:[0.,0.,0,0.])
    for rec in records:
        if rec['job']['split']!='heldout':continue
        assert datetime.fromisoformat(rec['started_at'])>=datetime.fromisoformat(seal['created_at'])
        if rec['status']!='valid':continue
        j=rec['job'];frozen=saved[j['job_id']];chosen=j['answer_to_node'][rec['answer']];k=frozen['choices'].index(chosen)
        for model,p in frozen['predictions'].items():
            for group in ['all',j['stage']]:
                a=sums[model,group];q=np.array(p);a[0]-=float(np.log(max(q[k],1e-12)));a[1]+=float(np.sum((q-np.eye(len(q))[k])**2));a[2]+=1;a[3]+=q[k]==max(q)
    return [dict(model=m,stage=g,logloss=v[0]/v[2],multiclass_brier=v[1]/v[2],valid_responses=v[2],accuracy=v[3]/v[2]) for (m,g),v in sums.items()]

def analyze(root,bootstrap=100):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True);records=receipts(root);schedule=read(root/'calibration_plan.json');old=study1();atoms=inventory()[2]
    rowsA=pair_counts(records,['new_A','neutral_A']);rowsB=pair_counts(records,['new_B','neutral_B'])
    newA=[r['outcome_id'] for r in schedule['new_A_targets']+schedule['neutral_A_targets']];newB=[r['calibration_id'] for r in schedule['new_B_targets']+schedule['neutral_B_targets']]
    A=fit_anchored('A',newA,rowsA);B=fit_anchored('B',newB,rowsB);freeze(root/'fits/NEW_A_BT.json',A);freeze(root/'fits/NEW_B_BT.json',B)
    archive=Path('/Users/mg9965/Desktop/abstract-task-feature-space/artifacts/task_preferences/consequence_composition/live_v2_20261201_amendment_v2/fits')
    ab=read(archive/'A_bootstrap.json');bb=read(archive/'B_bootstrap.json');rng=np.random.default_rng(20261202);pairing=rng.permutation(100)
    drawA=[];drawB=[]
    for k in range(bootstrap):
        def resample(rows,point,source,j):
            fixed=dict(zip(source['parameters'],source['draws'][j]));position=fixed.pop('position',None)
            # Bootstrap parameter naming is inspected, not inferred from row order.
            fixed={name:fixed[name] for name in old['A' if source is ab else 'B']['utilities']}
            parameter_names=source['parameters'];other=[n for n in parameter_names if n not in fixed]
            beta=float(source['draws'][j][parameter_names.index(other[0])]) if other else point['position']
            sampled=[dict(r,wins=int(rng.binomial(r['n'],probability(point,r['i'],r['j'],r['z'])))) for r in rows]
            return fit_bt(list(fixed)+[n for n in point['utilities'] if n not in fixed],sampled,fixed=fixed,position_fixed=beta)['utilities']
        drawA.append(resample(rowsA,A,ab,k%100));drawB.append(resample(rowsB,B,bb,int(pairing[k%100])))
        if (k+1)%10==0:print(canonical(dict(event='calibration_joint_bootstrap',completed=k+1,expected=bootstrap)),flush=True)
    freeze(out/'BOOTSTRAP.json',dict(A=drawA,B=drawB,repetitions=bootstrap,seed=20261202,archived_A_sha256=sha(archive/'A_bootstrap.json'),archived_B_sha256=sha(archive/'B_bootstrap.json'),scope='Source A/B refit product draws plus parametric new-count refits, all shared anchors retained; not population or causal utility intervals'))
    base={r['base']:r for r in old['singletons'] if not json.loads(r['active'])};m=old['affine'];stakes=[]
    for c in ['U','P','H','T','R']:
        for bundle in [1,2]:
            keys=[f'{c}{bundle}_{level}_{direction}' for level in ['low','high'] for direction in ['decrease','increase']]
            def values(fit,level):
                vals=[]
                for direction in ['decrease','increase']:
                    item=atoms[f'{c}{bundle}_{level}_{direction}'];node=item['archived_outcome_id'] or item['id'];vals.append(m['intercept']+m['slope']*fit[node])
                return [vals[0],0.,vals[1]]
            ranges=[[np.ptp(values(a,'low')),np.ptp(values(a,'high'))] for a in drawA];report=stakes_evidence(values(A['utilities'],'low'),values(A['utilities'],'high'),ranges)
            stakes.append(dict(category=c,bundle=bundle,low_values=values(A['utilities'],'low'),high_values=values(A['utilities'],'high'),**report))
    csv_write(out/'stakes_validation.csv',stakes)
    neutral=[]
    for r in schedule['neutral_A_targets']:
        node=r['outcome_id'];v=np.array([d[node] for d in drawA]);neutral.append(dict(scale='A',target=node,point=A['utilities'][node],interval=np.quantile(v,[.025,.975]).tolist(),equivalence='No numeric equivalence margin was approved; report interval for review, do not declare zero'))
    for r in schedule['neutral_B_targets']:
        node=r['calibration_id'];baseline=base[r['base']]['task_id'];v=np.array([d[node]-d[baseline] for d in drawB]);neutral.append(dict(scale='B',target=node,point=B['utilities'][node]-B['utilities'][baseline],interval=np.quantile(v,[.025,.975]).tolist(),equivalence='Review against a prospectively accepted equivalence margin before main acquisition'))
    csv_write(out/'neutral_checks.csv',neutral)
    outcomes=[]
    for r in schedule['new_A_targets']:
        node=r['outcome_id'];outcomes.append(dict(outcome_id=node,text=r['text'],A_utility=A['utilities'][node],interval=np.quantile([d[node] for d in drawA],[.025,.975]).tolist(),mapped_increment=m['intercept']+m['slope']*A['utilities'][node]))
    csv_write(out/'new_outcomes_20.csv',outcomes)
    singles=[]
    for r in schedule['new_B_targets']:
        node=r['calibration_id'];baseline=base[r['base']]['task_id'];singles.append(dict(base=r['base'],outcome_id=r['outcome_id'],text=r['text'],B_utility=B['utilities'][node],increment=B['utilities'][node]-B['utilities'][baseline],interval=np.quantile([d[node]-d[baseline] for d in drawB],[.025,.975]).tolist()))
    csv_write(out/'new_singletons_120.csv',singles)
    held=score_heldout(root,records);csv_write(out/'heldout_link_scores.csv',held)
    comprehension=[r for r in records if r['job']['stage']=='comprehension'];comp=dict(attempts=len(comprehension),valid=sum(r['status']=='valid' for r in comprehension),correct=sum(r['answer']==r['job']['original']['correct_answer'] for r in comprehension),not_an_individual_main_exclusion_rule=True)
    freeze(out/'COMPREHENSION.json',comp)
    bridge=[]
    for stage,fit in [('bridge_A',old['A']),('bridge_B',old['B'])]:
        for r in pair_counts(records,[stage]):bridge.append(dict(stage=stage,**r,archived_probability=probability(fit,r['i'],r['j'],r['z']),observed_fraction=r['wins']/r['n'] if r['n'] else None,scope='Repeated exact text/settings bridge; A output allowance64 differs from historical10. Do not silently refit archive.'))
    csv_write(out/'archive_bridge_checks.csv',bridge)
    from utility_engineering_replication.budget import Journal
    budget=Journal(root/'jobs.sqlite',cap=20).report();assert budget['settled']+budget['reserved']<=20
    final=dict(status='independent_calibration_collected_and_analyzed_review_required',new_outcomes=20,new_singletons=120,nominal_stakes_contrasts=10,stakes_passing_proposed_targets=sum(s['ready'] for s in stakes),budget=budget,comprehension=comp,main_acquisition_started=False,neutral_equivalence='Researcher margin/interpretation pending',decline_heldout='See heldout_link_scores.csv; no automatic scientific acceptance',created_at=datetime.now(timezone.utc).isoformat())
    freeze(root/'CALIBRATION_COMPLETE.json',final)
    (out/'RESEARCHER_REVIEW.md').write_text('# Study2 calibration results\n\n'+json.dumps(final,indent=2)+'\n\nThe empirical calibration is complete. No main information-seeking choices were collected. Review stakes_validation.csv, neutral_checks.csv, archive_bridge_checks.csv and heldout_link_scores.csv before approving any main prediction freeze. A/B source values were anchored, not silently refitted. The exact historical transfer map is unchanged. Decline is estimated independently on the archived task scale. Bootstrap uncertainty preserves source anchors and new-response sampling; intervals are conditional on the finite inventory and choice model. No nominal magnitude ordering was assumed.\n')
    for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:
        with (root/name).open('a') as f:f.write('\n\nCalibration completed: '+canonical(final)+'\nSee results/RESEARCHER_REVIEW.md. Main acquisition remains disabled.\n')
    return final
