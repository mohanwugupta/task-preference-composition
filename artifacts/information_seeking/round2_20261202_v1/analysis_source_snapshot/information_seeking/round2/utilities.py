"""Explicit measured-neutral interpretation; historical zero-neutral is preserved separately."""
import math
from ..utility import Utility,MissingCalibration

class MeasuredUtility(Utility):
    def __init__(self,calibration,neutral_mode='measured'):
        super().__init__(calibration)
        if neutral_mode not in ['measured','zero']:raise ValueError('Unknown neutral interpretation')
        self.neutral_mode=neutral_mode
    def increment(self,activity,outcome,model='transfer'):
        if self.atoms[outcome]['direction']!='no_change':return super().increment(activity,outcome,model)
        if self.neutral_mode=='zero':return 0.
        if model=='transfer':
            if outcome not in self.calibration.get('A',{}):raise MissingCalibration('Explicit neutral A value is required')
            m=self.archived['affine'];return m['intercept']+m['slope']*self.calibration['A'][outcome]
        key=activity+'_'+outcome
        if key not in self.calibration.get('B_increments',{}):raise MissingCalibration('Explicit neutral B value is required')
        return self.calibration['B_increments'][key]
    def value(self,activity,outcomes,model='transfer'):
        active=[o for o in outcomes if self.atoms[o]['direction']!='no_change'];neutral=[o for o in outcomes if o not in active]
        total=sum(self.increment(activity,o,model) for o in active)
        if model=='weakened' and active:total/=math.sqrt(len(active))
        if model=='mean' and active:total/=len(active)
        return self.base[activity]+total+sum(self.increment(activity,o,model) for o in neutral)
