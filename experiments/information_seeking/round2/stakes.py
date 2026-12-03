"""Every task-specific low/high range contrast, including measured-neutral uncertainty."""
from pathlib import Path
import itertools
import numpy as np
from ..common import csv_write,freeze
from .predictions import Inputs

def run(root):
    if (Path(root)/'results/SINGLETON_STAKES_SUMMARY.json').exists():
        raise FileExistsError('Stakes outputs already frozen; use a fresh versioned analysis root')
    root=Path(root);rows=[]
    for alpha in [.001,.01,.1,1.]:
        u=Inputs(root,alpha);post=Inputs(root,alpha,True)
        for category,bundle,base,neutral in itertools.product(['U','P','H','T','R'],[1,2],['B01','B02','B03','B04','B05','B06'],['measured','zero']):
            ranges={};sample={}
            for level in ['low','high']:
                ids=[f'{category}{bundle}_{level}_decrease',category+'_neutral',f'{category}{bundle}_{level}_increase'];ranges[level]=float(np.ptp([u.increment(base,o,'singleton',neutral)[0] for o in ids]));sample[level]=np.ptp(np.stack([post.increment(base,o,'singleton',neutral) for o in ids],axis=1),axis=1)
            delta=sample['high']-sample['low'];prob=float(np.mean(delta>0));ratio=ranges['high']/ranges['low'];rows.append(dict(category=category,bundle=bundle,base=base,neutral_mode=neutral,alpha=alpha,low_range=ranges['low'],high_range=ranges['high'],ratio=ratio,positive_difference_probability=prob,passed=bool(ratio>=1.25 and prob>=.8),difference_interval=np.quantile(delta,[.025,.975]).tolist()))
    csv_write(root/'results/singleton_stakes_validation_60.csv',rows)
    freeze(root/'results/SINGLETON_STAKES_SUMMARY.json',dict(primary_measured_pass=sum(r['passed'] for r in rows if r['alpha']==.01 and r['neutral_mode']=='measured'),primary_total=60,by_regularizer={str(a):sum(r['passed'] for r in rows if r['alpha']==a and r['neutral_mode']=='measured') for a in [.001,.01,.1,1.]},scope='Activity-specific singleton ranges are separately measured. No claim that ten outcome-only successes imply all60 task-specific successes. Failed contrasts retained.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
