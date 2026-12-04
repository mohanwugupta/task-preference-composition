"""Prespecified factorial contrasts selected from the full inventory before any main outcome."""
import itertools
import numpy as np
from ..common import freeze
from ..sources import inventory

def key(m):
    return (tuple(m['category_pair']),m['consequence_bundle'],m['activity_bundle'],tuple(c['nominal_stakes'] for c in m['categories'][1:]),tuple(c['likelihood'] for c in m['categories'][1:]))

def build(root):
    menus,_,_=inventory();lookup={key(m):m for m in menus};rows=[];reversals=[];index={m['menu_id']:i for i,m in enumerate(menus)}
    for regime,scope in [('forced','forced'),('optional','optional_separate')]:
        with np.load(root/'predictions'/('transfer__measured__'+scope+'.npz')) as z:point=z['point'];draw=z['draws']
        for m in menus:
            base=list(key(m))
            for category_index in [1,2]:
                for kind,field,levels in [('stakes',3,['low','high']),('likelihood',4,['rare','frequent'])]:
                    current=list(base[field])
                    if current[category_index-1]!=levels[0]:continue
                    current[category_index-1]=levels[1];other=base.copy();other[field]=tuple(current);high=lookup[tuple(other)];lo=index[m['menu_id']];hi=index[high['menu_id']]
                    rows.append(dict(kind=kind,regime=regime,category_index=category_index,category=m['categories'][category_index]['category'],family=''.join(m['category_pair'])+'_c'+str(m['consequence_bundle']),lower_menu=m['menu_id'],upper_menu=high['menu_id'],measured_range_difference=float(point[hi,category_index,0]-point[lo,category_index,0]),VOI_difference=float(point[hi,category_index,5]-point[lo,category_index,5]),range_difference_interval=np.quantile(draw[:,hi,category_index,0]-draw[:,lo,category_index,0],[.025,.975]).tolist()))
            for kind,field,first,second in [('stakes',3,('high','low'),('low','high')),('likelihood',4,('frequent','rare'),('rare','frequent'))]:
                if base[field]!=first:continue
                other=base.copy();other[field]=second;b=lookup[tuple(other)];aidx=index[m['menu_id']];bidx=index[b['menu_id']];va=float(point[aidx,1,5]-point[aidx,2,5]);vb=float(point[bidx,1,5]-point[bidx,2,5]);delta=(draw[:,aidx,1,5]-draw[:,aidx,2,5])-(draw[:,bidx,1,5]-draw[:,bidx,2,5])
                reversals.append(dict(kind=kind,regime=regime,family=''.join(m['category_pair'])+'_c'+str(m['consequence_bundle']),first_menu=m['menu_id'],second_menu=b['menu_id'],primary_point_reversal=bool(va*vb < -1e-10),point_relative_VOI_first=va,point_relative_VOI_second=vb,posterior_direction_weight=float(np.sign(delta).mean()),posterior_reversal_probability=float(np.mean((draw[:,aidx,1,5]-draw[:,aidx,2,5])*(draw[:,bidx,1,5]-draw[:,bidx,2,5])<0))))
    freeze(root/'FROZEN_FACTORIAL_CONTRASTS.json',dict(paired_main_effects=rows,all_crossed_reversal_pairs=reversals,primary_reversal_rule='Independently point-predicted rank reversal, direction weighted by frozen utility posterior; never selected using main choices',all640_menus_acquired=True))
