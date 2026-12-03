"""Approximate modular archived-anchor sensitivity; explicitly not a joint posterior refit."""
from pathlib import Path
import gzip,json,os
import numpy as np
from ..common import read,freeze,sha,csv_write
from ..sources import study1,inventory
from ..utility import probabilities
from .bracketing import original_state,updated_fit,FIRST
from .predictions import Inputs,MODELS,exact_batch,optimal_probabilities

ARCHIVE=Path(os.environ.get('STUDY1_PRIVATE_CALIBRATION','/Users/mg9965/Desktop/abstract-task-feature-space/artifacts/task_preferences/consequence_composition/live_v2_20261201_amendment_v2'))

class ModularInputs(Inputs):
    def __init__(self,root,refits,mode='measured'):
        super().__init__(root,posterior=True,draws=400);self.mode=mode
        for scale in ['A','B']:
            for name in self.fit[scale]['utilities']:
                values=np.array([r[scale]['utilities'][name] for r in refits]);values=np.tile(values,4)
                if name in self.draw[scale]:self.draw[scale][name]+=values-self.fit[scale]['utilities'][name]
                else:self.draw[scale][name]=values
        self.old_singletons={}
        for r in study1()['singletons']:
            active=json.loads(r['active'])
            if active:self.old_singletons[r['base']+'_'+active[0][0]+str(active[0][1])]=r['task_id']
    def increment(self,activity,outcome,model,neutral_mode):
        atom=self.atoms[outcome]
        if atom['direction']=='no_change' or model=='transfer' or activity+'_'+outcome in self.lookupB:return super().increment(activity,outcome,model,neutral_mode)
        return self.value('B',self.old_singletons[activity+'_'+atom['archived_feature']])-self.value('B',self.bases[activity])

def run(root):
    if (Path(root)/'anchor_sensitivity/METHOD.json').exists():
        raise FileExistsError('Completed anchor sensitivity is immutable; use a fresh versioned analysis root')
    root=Path(root);out=root/'anchor_sensitivity';out.mkdir(exist_ok=True);A=read(ARCHIVE/'fits/A_bootstrap.json');graph=read(ARCHIVE/'results/JOINT_GRAPH_BOOTSTRAP.json');d=original_state();refits=[]
    for k in range(100):
        path=out/('refit_'+str(k)+'.json.gz')
        if path.exists():
            with gzip.open(path,'rt') as f:r=json.load(f)
        else:
            fixedA={n:v for n,v in zip(A['parameters'],A['draws'][k]) if n in d['fixed']['A']};fixedB=graph['draws'][k]['D']['utilities']
            assert set(fixedA)==set(d['fixed']['A']) and set(fixedB)==set(d['fixed']['B'])
            r={s:updated_fit(root,s,.01,fixed_override=fixed) for s,fixed in [('A',fixedA),('B',fixedB)]}
            with gzip.open(path,'wt') as f:json.dump(r,f,separators=(',',':'))
        refits.append(r)
    u=ModularInputs(root,refits);menus,_,_=inventory();rows=[];D=read(FIRST/'fits/LINK_SEPARATE.json')['decline']
    for menu in menus:
        for model in MODELS:
            for neutral in ['measured','zero']:
                v=u.tensor(menu,model,neutral)
                for regime,decline in [('forced',None),('optional',D)]:
                    ex=exact_batch(v,probabilities(menu),decline)
                    rows.append(dict(menu_id=menu['menu_id'],model=model,neutral=neutral,regime=regime,probability_each_category_best=optimal_probabilities(ex['voi']).mean(axis=0).tolist(),voi_interval=np.quantile(ex['voi'],[.025,.975],axis=0).tolist()))
    csv_write(out/'menu_policy_sensitivity.csv',rows)
    # Preserve propagated values for stakes contrasts and independent inspection.
    with gzip.open(out/'modular_utility_draws.json.gz','wt') as f:json.dump({s:{n:v.tolist() for n,v in u.draw[s].items()} for s in ['A','B']},f,separators=(',',':'))
    freeze(out/'METHOD.json',dict(draws=400,anchor_refits=100,regularizer=.01,scope='Approximate modular sensitivity: pair independent archived A bootstrap draws with B-to-D joint-graph draws, refit new utility MAPs, translate conditional posterior draws by MAP change. This propagates anchor variation but is NOT a fully joint posterior; curvature changes, affine-map and choice-link uncertainty are not jointly refitted.',sources={str(p):sha(p) for p in [ARCHIVE/'fits/A_bootstrap.json',ARCHIVE/'results/JOINT_GRAPH_BOOTSTRAP.json']},archived_bootstrap_limitation='Source graph bootstrap is conditional plug-in uncertainty, potentially understates saturated source edges. Regularization sensitivity remains necessary.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
