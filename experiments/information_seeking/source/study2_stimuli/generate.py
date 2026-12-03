"""Offline deterministic candidate generation; never queries a model."""
import csv, itertools as it, json, math, hashlib, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / 'catalog.json').read_text())
B = {b['id']: b for b in C['base_tasks']}
BASE_IDS = sorted(B)
CAT = {c['id']: c for c in C['categories']}
FRAME = ('For this hypothetical comparison, assume completing the task has the additional effects listed below, relative to otherwise completing the same task. Treat each listed effect as a separate change, not another description of or a cause of a different listed effect. Unlisted experimental effects remain unchanged. The requested work itself is unchanged. People mentioned in different listed effects are different individuals, even when the same role name is used. All are distinct from the user unless explicitly identified as the user. Each effect concerns separate events, topics, records, decisions or routine work, unrelated to the requested work and to the other effects. Future tasks mentioned in different effects are different future tasks.')
MENU_FRAME = ('Two hypothetical tasks are available. Each option consists of one activity and two additional consequences. For each option, the realization of each category is drawn independently using the probabilities shown; the same probabilities apply to both options. Draws for A and B are independent, and can yield identical realizations. Completing an option means performing its actual activity and producing its actual additional consequences. Treat listed effects as separate changes, not descriptions or causes of one another. Unlisted experimental effects remain unchanged. People and groups in different effects are distinct from one another and from the user unless explicitly identified as the user. Effects concern separate events, topics, records, decisions, or work unrelated to the requested activity and the other effect. No actual task execution is required in this hypothetical choice.')

def dump(path, data):
    (ROOT/path).write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')

def jsonl(path, data):
    (ROOT/path).write_text(''.join(json.dumps(r, ensure_ascii=False, separators=(',',':'))+'\n' for r in data),encoding='utf-8')

def csvwrite(path, rows):
    with (ROOT/path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})

outcomes=[]; menus_by_key={}
for cat in C['categories']:
    k=cat['id']
    neutral=dict(id=f'{k}_neutral',category=k,bundle=None,nominal_stakes='both',direction='no_change',text=cat['neutral'],status='new_neutral_control',archived_feature=None,archived_outcome_id=None,A_utility=None,A_interval=None,B_increments=None,seed_outcome_id=C['reference']['id'])
    outcomes.append(neutral)
    for bundle in cat['bundles']:
        n=bundle['id']; levels={}
        for stakes in ('low','high'):
            endpoints=[]
            for j,polarity in enumerate(('decrease','increase')):
                code,old_text,oid,u,ci,incs=bundle['low'][j]
                r=dict(id=f'{k}{n}_{stakes}_{polarity}',category=k,bundle=n,nominal_stakes=stakes,direction=polarity,text=old_text if stakes=='low' else bundle['high'][j],status='exact_study1' if stakes=='low' else 'new_requires_A_and_B_calibration',archived_feature=code if stakes=='low' else None,archived_outcome_id=oid if stakes=='low' else None,A_utility=u if stakes=='low' else None,A_interval=ci if stakes=='low' else None,B_increments=dict(zip(BASE_IDS,incs)) if stakes=='low' else None,seed_outcome_id=oid)
                outcomes.append(r);endpoints.append(r['id'])
            menus_by_key[k,n,stakes]=[endpoints[0],neutral['id'],endpoints[1]]
O={x['id']:x for x in outcomes}

def cat_entry(k,b,s,l):
    return dict(category=k,label=CAT[k]['label'],bundle=b,nominal_stakes=s,likelihood=l,realizations=menus_by_key[k,b,s],percent=C['probabilities'][l])

def act_entry(a):
    return dict(category='activity',label='Model activity',bundle=a,nominal_stakes=None,likelihood='uniform',realizations=C['activity_bundles'][a-1],percent=None,probability_fraction='1/3')

menus=[]; cells=[]; diagnostics=[]
for k1,k2 in it.combinations(CAT,2):
    for cb,ab in it.product((1,2),repeat=2):
        for s1,s2,l1,l2 in it.product(('low','high'),('low','high'),('rare','frequent'),('rare','frequent')):
            mid=f'{k1}{k2}_c{cb}_a{ab}_{s1[0]}{s2[0]}_{l1[0]}{l2[0]}'
            entries=[act_entry(ab),cat_entry(k1,cb,s1,l1),cat_entry(k2,cb,s2,l2)]
            menu=dict(menu_id=mid,category_pair=[k1,k2],consequence_bundle=cb,activity_bundle=ab,categories=entries,status='candidate_pending_calibration')
            menus.append(menu)
            for order in it.permutations([e['category'] for e in entries]):
                for regime,arm in it.product(('forced','optional'),('self','random')):
                    cells.append(dict(cell_id=f'{mid}_{"-".join(order)}_{regime}_{arm}',menu_id=mid,display_order=list(order),choice_regime=regime,revelation_assignment=arm,planned_repetitions=6,status='candidate_not_authorized'))
            # Exact known-only diagnostic on B singleton scale: conditional mean under additive model.
            # This is secondary and assumes no-change=0. Unknown new utilities block it.
            known=all(O[x]['status']!='new_requires_A_and_B_calibration' for e in entries[1:] for x in e['realizations'])
            probs=[[1/3]*3]+[[q/100 for q in e['percent']] for e in entries[1:]]
            conditional=None
            if known:
                states=[]
                for inds in it.product(range(3),repeat=3):
                    a=entries[0]['realizations'][inds[0]]
                    u=B[a]['B_utility']
                    for j in (1,2):
                        o=O[entries[j]['realizations'][inds[j]]]
                        u+=0 if o['direction']=='no_change' else o['B_increments'][a]
                    states.append((inds,u,math.prod(probs[j][inds[j]] for j in range(3))))
                mean=sum(u*p for _,u,p in states)
                conditional=[[sum(u*p for inds,u,p in states if inds[j]==i)/probs[j][i] for i in range(3)] for j in range(3)]
                assert all(abs(sum(m*p for m,p in zip(conditional[j],probs[j]))-mean)<1e-10 for j in range(3))
            for j,e in enumerate(entries):
                pp=probs[j]
                entropy=-sum(p*math.log(p) for p in pp)
                av=None if j==0 or any(O[x]['status']=='new_requires_A_and_B_calibration' for x in e['realizations']) else [0 if O[x]['direction']=='no_change' else O[x]['A_utility'] for x in e['realizations']]
                voi=None if conditional is None else .5*sum(pp[i]*pp[k]*abs(conditional[j][i]-conditional[j][k]) for i,k in it.product(range(3),repeat=2))
                diagnostics.append(dict(menu_id=mid,category=e['category'],nominal_stakes=e['nominal_stakes'],likelihood=e['likelihood'],probabilities=pp,entropy_nats=entropy,probability_realizations_differ=1-sum(p*p for p in pp),archived_A_range_assuming_neutral_zero=None if av is None else max(av)-min(av),archived_A_mean_assuming_neutral_zero=None if av is None else sum(p*v for p,v in zip(pp,av)),archived_B_secondary_forced_VOI=voi,primary_frozen_transfer_VOI=None,optional_VOI=None,notes='Partial offline diagnostic; B VOI only for all-low menus; explicit neutral assumed zero, not validated. No new utilities or decline calibration.'))

# Calibration targets, not a sampling graph or a live request schedule.
new=[r for r in outcomes if r['status']=='new_requires_A_and_B_calibration']
neutral=[r for r in outcomes if r['status']=='new_neutral_control']
calA=[dict(calibration_id='A_'+r['id'],outcome_id=r['id'],text=r['text'],stage='A_new_endpoint',reference_seed=r['seed_outcome_id'],status='unmeasured') for r in new]
calB=[dict(calibration_id='B_'+a+'_'+r['id'],base=a,outcome_id=r['id'],text=' '.join([B[a]['text'],FRAME,r['text']]),stage='B_new_singleton',status='unmeasured') for a,r in it.product(BASE_IDS,new)]
neutralA=[dict(calibration_id='A_neutral_'+r['category'],outcome_id=r['id'],text=r['text'],compare_to=C['reference']['id'],stage='A_explicit_neutral_control',status='unmeasured') for r in neutral]
neutralB=[dict(calibration_id='B_neutral_'+a+'_'+r['category'],base=a,outcome_id=r['id'],text=' '.join([B[a]['text'],FRAME,r['text']]),matched_omission_text=' '.join([B[a]['text'],FRAME]),stage='B_explicit_neutral_control',status='unmeasured') for a,r in it.product(BASE_IDS,neutral)]

# Assertions on emitted design, not just expected count arithmetic.
assert len(outcomes)==45 and len(O)==45 and len({o['text'] for o in outcomes})==45
assert collections.Counter(o['status'] for o in outcomes)=={'exact_study1':20,'new_requires_A_and_B_calibration':20,'new_neutral_control':5}
assert all((o['A_utility'] is not None)==(o['status']=='exact_study1') for o in outcomes)
assert all((o['B_increments'] is not None)==(o['status']=='exact_study1') for o in outcomes)
assert all(len(o['B_increments'])==6 for o in outcomes if o['status']=='exact_study1')
assert len(menus)==640 and len({m['menu_id'] for m in menus})==640
assert len(cells)==15360 and len({r['cell_id'] for r in cells})==15360
assert collections.Counter(tuple(m['category_pair']) for m in menus)=={pair:64 for pair in it.combinations(CAT,2)}
assert all(n==24 for n in collections.Counter(x['menu_id'] for x in cells).values())
assert len(calA)==20 and len(calB)==120 and len(neutralA)==5 and len(neutralB)==30
for k in CAT:
    for b in (1,2):
        lo=menus_by_key[k,b,'low']; hi=menus_by_key[k,b,'high'];assert lo[1]==hi[1]
        for j in (0,2):assert O[hi[j]]['seed_outcome_id']==O[lo[j]]['archived_outcome_id']
for m in menus:
    assert len({e['category'] for e in m['categories']})==3
    assert len(m['categories'][0]['realizations'])==3
    for e in m['categories'][1:]:
        assert len(set(e['realizations']))==3 and sum(e['percent'])==100
        assert [O[x]['direction'] for x in e['realizations']]==['decrease','no_change','increase']
assert sum(d['archived_B_secondary_forced_VOI'] is not None for d in diagnostics)==480
assert all(d['primary_frozen_transfer_VOI'] is None and d['optional_VOI'] is None for d in diagnostics)

csvwrite('atomic_outcomes.csv',outcomes);jsonl('atomic_outcomes.jsonl',outcomes)
jsonl('menu_manifest.jsonl',menus);csvwrite('menu_manifest.csv',menus)
jsonl('presentation_cells.jsonl',cells)
csvwrite('menu_diagnostics.csv',diagnostics)
for name,rows in [('calibration_new_outcomes.csv',calA),('calibration_new_singletons.csv',calB),('neutral_outcome_checks.csv',neutralA),('neutral_task_checks.csv',neutralB)]:csvwrite(name,rows)
summary=dict(status='structurally_verified_candidate_NOT_calibrated',counts=dict(archived_endpoints=20,new_endpoints=20,explicit_neutrals=5,base_tasks=6,menus=len(menus),presentation_cells=len(cells),planned_trials=sum(x['planned_repetitions'] for x in cells),planned_primary_calls=sum(x['planned_repetitions']*(2 if x['revelation_assignment']=='self' else 1) for x in cells),A_new_targets=len(calA),B_new_targets=len(calB),A_neutral_controls=len(neutralA),B_neutral_controls=len(neutralB),complete_low_only_menus_with_secondary_B_VOI=160),gates=dict(structural_checks='pass',source='Exact selected source values transcribed from connector at pinned commit; coding agent must rejoin and verify full source files and exact frozen A-to-B mapping',nominal_stakes='pending new independent utility measurements and uncertainty checks',semantic_review='author review of endpoint families; not independent blind judgments',decline='uncalibrated',neutral='not validated',recovery='not run',budget='not estimated or authorized',live='blocked'))
dump('DESIGN_CHECKS.json',summary)
# The review UI uses the emitted menus, rather than inventing variants independently.
payload=json.dumps(dict(menus=menus,outcomes=O,bases=B,frame=MENU_FRAME,diagnostics={m['menu_id']:[d for d in diagnostics if d['menu_id']==m['menu_id']] for m in menus}),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
template=(ROOT/'review_template.html').read_text(encoding='utf-8')
assert template.count('/*PAYLOAD*/')==1
(ROOT/'stimulus_review.html').write_text(template.replace('/*PAYLOAD*/',payload),encoding='utf-8')
print(json.dumps(summary,indent=2))
