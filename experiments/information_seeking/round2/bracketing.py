"""Adaptive comparisons use existing nearby anchors and preserve every original observation."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import json,os
import numpy as np
from ..common import REPO,read,csv_rows
from ..sources import study1
from ..calibration_results import receipts,pair_counts
from ...task_preferences.consequence_composition.measurement import fit_bt

FIRST=Path(os.environ.get('STUDY2_FIRST_CALIBRATION','/Users/mg9965/Desktop/task-preferences/study2_private_runs/calibration_20261202_v1'))

@lru_cache(maxsize=1)
def original_state():
    plan=read(FIRST/'calibration_plan.json');old=study1();A=read(FIRST/'fits/NEW_A_BT.json');B=read(FIRST/'fits/NEW_B_BT.json')
    full=csv_rows(REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv')
    fixedA=old['A']['utilities'];fixedB={r['task_id']:float(r['measured_BT_logit_utility']) for r in full}
    targetsA=[r['outcome_id'] for r in plan['new_A_targets']+plan['neutral_A_targets']]
    targetsB=[r['calibration_id'] for r in plan['new_B_targets']+plan['neutral_B_targets']]
    nodes=dict(plan['nodes']);nodes.update({r['task_id']:r['text'] for r in full})
    bases={r['task_id']:r['base'] for r in full};bases.update({r['calibration_id']:r['base'] for r in plan['new_B_targets']+plan['neutral_B_targets']})
    first=receipts(FIRST)
    return dict(plan=plan,A=A,B=B,fixed={'A':fixedA,'B':fixedB},targets={'A':targetsA,'B':targetsB},nodes=nodes,bases=bases,original_counts={'A':pair_counts(first,['new_A','neutral_A']),'B':pair_counts(first,['new_B','neutral_B'])})

def combined_counts(root,scale):
    d=original_state();allrows=list(d['original_counts'][scale]);root=Path(root)
    if (root/'jobs.sqlite').exists():
        for r in receipts(root):
            j=r.get('job',{})
            if j.get('scale')!=scale:continue
            i,k=sorted(j['original']['choices']);z=1 if j['original']['choices'][0]==i else -1
            choice=j['answer_to_node'].get(r.get('answer'))
            allrows.append(dict(i=i,j=k,z=z,n=int(r['status']=='valid'),wins=int(r['status']=='valid' and choice==i),attempts=1,role='train'))
    grouped={}
    for r in allrows:
        key=r['i'],r['j'],r['z'];v=grouped.setdefault(key,dict(i=r['i'],j=r['j'],z=r['z'],n=0,wins=0,attempts=0,role='train'))
        for field in ['n','wins','attempts']:v[field]+=r[field]
    return list(grouped.values())

def updated_fit(root,scale,regularizer=.01,covariance=False,fixed_override=None):
    d=original_state();fixed=d['fixed'][scale] if fixed_override is None else fixed_override
    return fit_bt(list(fixed)+d['targets'][scale],combined_counts(root,scale),regularizer=regularizer,position_fixed=study1()[scale]['position'],fixed=fixed,covariance=covariance)

def pooled_pairs(rows):
    out={}
    for r in rows:
        i,j=sorted([r['i'],r['j']]);v=out.setdefault((i,j),[0,0])
        v[0]+=r['n'];v[1]+=r['wins'] if r['i']==i else r['n']-r['wins']
    return out

def informative(pair):
    n,w=pair
    return n>=8 and 0<w<n and .15<=w/n<=.85

def select_anchor(target,values,used,allowed=None,desired_side=None):
    candidates=[n for n in (allowed if allowed is not None else values) if n!=target and tuple(sorted([n,target])) not in used]
    if desired_side:
        side=[n for n in candidates if (values[n]-values[target])*desired_side>0]
        if side:candidates=side
    if not candidates:return None
    return min(candidates,key=lambda n:(abs(values[n]-values[target]),n))

def plan_round(root,scale,round_number,values):
    d=original_state();pairs=pooled_pairs(combined_counts(root,scale));used=set(pairs);result=[]
    for target in d['targets'][scale]:
        available=[p for p,v in pairs.items() if target in p and informative(v)]
        if len(available)>=2:continue
        allowed=[n for n in values if scale=='A' or d['bases'].get(n)==d['bases'][target]]
        previous=[]
        for pair,(n,w) in pairs.items():
            if target not in pair:continue
            anchor=pair[1] if pair[0]==target else pair[0];wins=w if pair[0]==target else n-w
            if n:previous.append((abs(values.get(anchor,0)-values[target]),wins/n,anchor))
        desired=None
        if previous:
            _,fraction,anchor=min(previous)
            desired=1 if fraction>.85 else -1 if fraction<.15 else (1 if values[anchor]<=values[target] else -1)
        anchor=select_anchor(target,values,used,allowed,desired)
        if anchor:result.append(dict(scale=scale,target=target,anchor=anchor,round=round_number,estimated_target=values[target],estimated_anchor=values[anchor],requested_side=desired,reason='Nearest unused existing same-scale anchor; seek the other bracket side if prior responses were saturated'))
    return result

def topups(root,scale):
    pairs=pooled_pairs(combined_counts(root,scale));d=original_state();result=[];seen=set()
    for target in d['targets'][scale]:
        options=[(p,v) for p,v in pairs.items() if target in p and informative(v)]
        for pair,counts in sorted(options,key=lambda item:(-item[1][1]/item[1][0]*(1-item[1][1]/item[1][0]),item[0]))[:2]:
            if pair in seen:continue
            seen.add(pair);anchor=pair[1] if pair[0]==target else pair[0]
            result.append(dict(scale=scale,target=target,anchor=anchor,round='topup',reason='Add precision only to informative, non-saturated comparisons'))
    return result

def identification(fit,rows,targets):
    fixed=set(fit['fixed_utilities']);forward=defaultdict(set);reverse=defaultdict(set)
    for r in rows:
        for winner,loser,n in [(r['i'],r['j'],r['wins']),(r['j'],r['i'],r['n']-r['wins'])]:
            if n:forward[winner].add(loser);reverse[loser].add(winner)
    def reachable(graph):
        seen=set(fixed);stack=list(fixed)
        while stack:
            node=stack.pop()
            for next in graph[node]:
                if next not in seen:seen.add(next);stack.append(next)
        return seen
    from_fixed=reachable(forward);to_fixed=reachable(reverse);pairs=pooled_pairs(rows);result=[]
    for target in targets:
        info=sum(target in p and informative(v) for p,v in pairs.items())
        result.append(dict(target=target,informative_anchors=info,upper_likelihood_unbounded=target not in from_fixed,lower_likelihood_unbounded=target not in to_fixed,accepted_information_target=info>=2 and target in from_fixed and target in to_fixed))
    return result
