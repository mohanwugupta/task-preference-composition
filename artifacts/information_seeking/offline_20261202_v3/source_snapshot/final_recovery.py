"""Known-link final-choice recovery using actual matched six-draw clusters (synthetic utilities)."""
from pathlib import Path
from collections import Counter
import itertools,json
import numpy as np
from scipy.special import softmax
from .sources import inventory
from .utility import Utility,probabilities
from .voi import exact_voi
from .design import trials
from .recovery import synthetic_calibration
from .common import csv_write,freeze

MODELS=['transfer','singleton','weakened','mean']

def run(output,seeds=50):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);menus,_,_=inventory();u=Utility(synthetic_calibration());lookup={m['menu_id']:i for i,m in enumerate(menus)}
    templates=[t for t in trials(menus) if t['arm']=='self' and t['regime']=='forced' and t['order']==['activity',*next(m['category_pair'] for m in menus if m['menu_id']==t['menu_id'])]]
    assert len(templates)==3840
    mi=np.array([lookup[t['menu_id']] for t in templates]);pairs=np.array([''.join(menus[i]['category_pair']) for i in mi]);unique=sorted(set(pairs))
    cond=np.empty((4,len(menus),3,3));priors=np.empty((4,len(menus)))
    for k,m in enumerate(menus):
        for model_index,model in enumerate(MODELS):
            v=exact_voi(u.tensor(m,model),probabilities(m));cond[model_index,k]=v['conditional'];priors[model_index,k]=v['prior']
    cases=[]
    for D,arm in itertools.product([None,-8.,0.,8.],['random','self']):
        voi=np.array([exact_voi(u.tensor(m),probabilities(m),D)['voi'] for m in menus]);acq=softmax(voi,axis=1)
        for seed in range(seeds):
            rng=np.random.default_rng(88712+seed);selected=[]
            for index,t in enumerate(templates):
                names=['activity',*menus[mi[index]]['category_pair']]
                selected.append(names.index(t['assigned']) if arm=='random' else int(rng.choice(3,p=acq[mi[index]])))
            selected=np.array(selected);a=[];b=[]
            for t,j,i in zip(templates,selected,mi):
                category=['activity',*menus[i]['category_pair']][j];h=t['hidden'][category]
                a.append(h[int(t['swap'])]);b.append(h[1-int(t['swap'])])
            a=np.array(a);b=np.array(b)
            meansA=cond[:,mi,selected,a];meansB=cond[:,mi,selected,b]
            held=np.array([unique.index(p)%5==seed%5 for p in pairs])
            for lam,true_model in itertools.product([.5,1.,2.],MODELS):
                probabilities_model=[]
                for k in range(4):
                    scores=np.column_stack([meansA[k],meansB[k]])
                    if D is not None:scores=np.column_stack([scores,np.repeat(D,len(scores))])
                    probabilities_model.append(softmax(lam*scores,axis=1))
                truth=probabilities_model[MODELS.index(true_model)]
                response=(rng.random(len(truth))[:,None]>truth.cumsum(axis=1)).sum(axis=1)
                losses={model:float(-np.log(np.clip(p[np.arange(len(p))[held],response[held]],1e-12,1)).mean()) for model,p in zip(MODELS,probabilities_model)}
                best=min(losses,key=losses.get)
                cases.append(dict(decline=D,arm=arm,sensitivity=lam,seed=seed,generator=true_model,selected=best,correct=best==true_model,scores=losses,held_responses=int(held.sum()),scope='Synthetic endpoints; known independent link; first category order with actual six matched draws; not power under unknown calibration'))
    with (out/'cases.jsonl').open('x') as f:
        for r in cases:f.write(json.dumps(r,separators=(',',':'))+'\n')
    summary=[]
    for D,arm,lam,model in itertools.product([None,-8.,0.,8.],['random','self'],[.5,1.,2.],MODELS):
        rows=[r for r in cases if (r['decline'],r['arm'],r['sensitivity'],r['generator'])==(D,arm,lam,model)]
        summary.append(dict(decline=D,arm=arm,sensitivity=lam,generator=model,seeds=len(rows),correct_family=sum(r['correct'] for r in rows)/len(rows)))
    csv_write(out/'summary.csv',summary);freeze(out/'SUMMARY.json',dict(cases=len(cases),summaries=summary,scope='Conditional final-choice simulation; all640 menus with actual matched six-draw clusters, first display order only; no empirical endpoint or decline validation'))
    print(json.dumps(dict(event='final_choice_recovery_complete',cases=len(cases))))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
