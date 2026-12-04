"""Expand supplied menus, never generate replacement stimuli. Named independent RNG streams."""
import itertools
from .common import rng,digest

PERMUTATIONS=list(itertools.permutations(range(3)))

def trials(menus,seed=20261202):
    for menu in menus:
        names=[c['category'] for c in menu['categories']]
        draws=[]
        for rep in range(6):
            hidden={}
            for c in menu['categories']:
                prob=[1/3]*3 if c['category']=='activity' else [x/100 for x in c['percent']]
                hidden[c['category']]=[rng(seed,'draw',menu['menu_id'],rep,c['category'],side).choices(range(3),weights=prob,k=1)[0] for side in range(2)]
            draws.append(hidden)
        for order in itertools.permutations(names):
            assignment=names*2;rng(seed,'assignment',menu['menu_id'],order).shuffle(assignment)
            swaps=[None]*6
            for c in names:
                indices=[i for i,x in enumerate(assignment) if x==c]
                flags=[False,True];rng(seed,'swap',menu['menu_id'],order,c).shuffle(flags)
                for i,f in zip(indices,flags):swaps[i]=f
            realization_orders={}
            for c in names:
                perms=PERMUTATIONS.copy();rng(seed,'realization_order',menu['menu_id'],order,c).shuffle(perms)
                realization_orders[c]=perms
            for regime,arm,rep in itertools.product(['forced','optional'],['self','random'],range(6)):
                cell=menu['menu_id']+'_'+'-'.join(order)+'_'+regime+'_'+arm
                trial_id='trial_'+digest([cell,rep,seed])[:24]
                yield dict(trial_id=trial_id,cell_id=cell,menu_id=menu['menu_id'],family=''.join(menu['category_pair'])+'_c'+str(menu['consequence_bundle']),rep=rep,order=list(order),regime=regime,arm=arm,draw_id='draw_'+digest([seed,menu['menu_id'],rep])[:24],hidden=draws[rep],assigned=assignment[rep],swap=swaps[rep],realization_orders={c:list(realization_orders[c][rep]) for c in names},initial_attempt_id=trial_id+('_acquisition_0' if arm=='self' else '_final_0'),final_attempt_id=trial_id+'_final_0')

def queue_ids(ids,seed):
    result=list(ids);rng(seed,'queue').shuffle(result);return result

def grouped_splits(menus):
    """All presentation, regime, arm, repetitions and matched draws inherit menu split."""
    return {m['menu_id']:dict(pair=''.join(m['category_pair']),realization_bundle=m['consequence_bundle'],activity_bundle=m['activity_bundle'],family=''.join(m['category_pair'])+'_c'+str(m['consequence_bundle'])) for m in menus}

def outer_splits(menus):
    metadata=grouped_splits(menus);folds=[]
    for scheme in ['pair','realization_bundle','activity_bundle']:
        for held in sorted({r[scheme] for r in metadata.values()}):
            training=[mid for mid,r in metadata.items() if r[scheme]!=held];testing=[mid for mid,r in metadata.items() if r[scheme]==held]
            train_family={metadata[mid]['family'] for mid in training};test_family={metadata[mid]['family'] for mid in testing}
            overlap=bool(train_family&test_family)
            if overlap and scheme!='activity_bundle':raise ValueError('Unintended family leakage')
            folds.append(dict(scheme=scheme,held_group=held,train_menu_ids=training,test_menu_ids=testing,overlapping_consequence_families=overlap,trial_rule='Every order, regime, revelation arm and repetition inherits its menu partition; activity-bundle transfer deliberately shares consequence families'))
    return folds
