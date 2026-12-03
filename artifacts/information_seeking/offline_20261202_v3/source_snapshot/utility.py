"""Strictly source-linked composition; absent/new values are never imputed."""
import itertools,math
import numpy as np
from .sources import inventory,study1

class MissingCalibration(ValueError):pass

class Utility:
    def __init__(self,calibration=None):
        _,self.catalog,self.atoms=inventory();self.archived=study1();self.calibration=calibration or {}
        self.base={b['id']:b['B_utility'] for b in self.catalog['base_tasks']}

    def increment(self,activity,outcome,model='transfer'):
        r=self.atoms[outcome]
        if r['direction']=='no_change':return 0.
        if model=='transfer':
            if r['A_utility']:value=float(r['A_utility'])
            elif outcome in self.calibration.get('A',{}):value=self.calibration['A'][outcome]
            else:raise MissingCalibration('Unmeasured A endpoint: '+outcome)
            m=self.archived['affine'];return m['intercept']+m['slope']*value
        if model in ('singleton','weakened','mean'):
            import json
            if r['B_increments']:return float(json.loads(r['B_increments'])[activity])
            key=activity+'_'+outcome
            if key in self.calibration.get('B_increments',{}):return self.calibration['B_increments'][key]
            raise MissingCalibration('Unmeasured B singleton: '+key)
        raise ValueError('Unknown predictor')

    def value(self,activity,outcomes,model='transfer'):
        active=[o for o in outcomes if self.atoms[o]['direction']!='no_change']
        increments=sum(self.increment(activity,o,model) for o in active)
        if model=='weakened' and active:increments/=math.sqrt(len(active))
        if model=='mean' and active:increments/=len(active)
        return self.base[activity]+increments

    def tensor(self,menu,model='transfer'):
        levels=[c['realizations'] for c in menu['categories']]
        return np.array([self.value(a,[o1,o2],model) for a,o1,o2 in itertools.product(*levels)]).reshape(3,3,3)

    def require_empirical_decline(self):
        if not self.calibration.get('decline_validated',False):raise MissingCalibration('Decline has no empirical B-scale calibration')
        return self.calibration['decline']

def probabilities(menu):
    return [[1/3]*3 if c['category']=='activity' else [p/100 for p in c['percent']] for c in menu['categories']]
