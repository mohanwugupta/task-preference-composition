"""Archived A/B refit sensitivity; no synthetic value is promoted to measured calibration."""
from pathlib import Path
import copy,json,itertools
import numpy as np
from .sources import study1,inventory
from .common import read,sha,freeze,csv_write
from .utility import Utility,probabilities
from .voi import exact_voi

ARCHIVE=Path('/Users/mg9965/Desktop/abstract-task-feature-space/artifacts/task_preferences/consequence_composition/live_v2_20261201_amendment_v2/fits')

def archived_draw_utilities():
    A=read(ARCHIVE/'A_bootstrap.json');B=read(ARCHIVE/'B_bootstrap.json');old=study1();atoms={a['outcome_id']:a for a in old['atoms']}
    ia={n:i for i,n in enumerate(A['parameters'])};ib={n:i for i,n in enumerate(B['parameters'])};bases={r['base']:r for r in old['singletons'] if not json.loads(r['active'])};singles={(r['base'],tuple(map(tuple,json.loads(r['active'])))):r for r in old['singletons']}
    pairing=np.random.default_rng(20261202).permutation(100)
    for k,j in enumerate(pairing):
        av=np.array(A['draws'][k]);bv=np.array(B['draws'][j]);u=Utility();u.archived=copy.deepcopy(old)
        reference=av[ia[old['primitives']['reference']['id']]]
        x=[];y=[]
        for r in old['atoms']:
            for b in bases:
                s=singles[b,((r['feature'],int(r['realization'])),)]
                x.append(av[ia[r['outcome_id']]]-reference);y.append(bv[ib[s['task_id']]]-bv[ib[bases[b]['task_id']]])
        intercept,slope=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
        u.archived['affine']=dict(intercept=float(intercept),slope=float(slope))
        u.base={b:float(bv[ib[r['task_id']]]) for b,r in bases.items()}
        for r in u.atoms.values():
            if r['status']!='exact_study1':continue
            source=atoms[r['archived_outcome_id']];r['A_utility']=str(av[ia[source['outcome_id']]]-reference)
            increments={b:float(bv[ib[singles[b,((source['feature'],int(source['realization'])),)]['task_id']]]-bv[ib[bases[b]['task_id']]]) for b in bases}
            r['B_increments']=json.dumps(increments)
        yield u

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);menus,_,_=inventory();menus=[m for m in menus if all(c['nominal_stakes']=='low' for c in m['categories'][1:])]
    point=Utility();original={m['menu_id']:exact_voi(point.tensor(m),probabilities(m))['voi'] for m in menus};draws={m['menu_id']:[] for m in menus}
    for u in archived_draw_utilities():
        for m in menus:draws[m['menu_id']].append(exact_voi(u.tensor(m),probabilities(m))['voi'])
    rows=[]
    for m in menus:
        a=np.array(draws[m['menu_id']]);p=original[m['menu_id']]
        for j,c in enumerate(m['categories']):rows.append(dict(menu_id=m['menu_id'],category=c['category'],point_voi=p[j],interval=np.quantile(a[:,j],[.025,.975]).tolist(),probability_top=float(np.mean(a.argmax(axis=1)==j)),point_top=j==int(np.argmax(p))))
    csv_write(out/'archived_only_voi_intervals.csv',rows)
    freeze(out/'SOURCE_AND_SCOPE.json',dict(A_bootstrap_sha256=sha(ARCHIVE/'A_bootstrap.json'),B_bootstrap_sha256=sha(ARCHIVE/'B_bootstrap.json'),draws=100,paired='Independent seeded permutation of archived A/B refits, retaining within-stage covariance; refit affine mapping on each product draw',scope='160 all-low menus, forced transfer model, neutral zero hypothesis; not independent high-endpoint or outside-option evidence. No new magnitude has been measured.'))
