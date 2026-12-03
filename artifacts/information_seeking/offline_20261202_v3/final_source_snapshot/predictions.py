"""Prospective freeze is impossible before independently accepted calibration and design review."""
from pathlib import Path
import itertools
from .common import freeze,read,sha,digest
from .sources import inventory
from .utility import Utility,probabilities
from .voi import exact_voi
from .calibration import stakes_evidence

def freeze_primary(output,calibration_path,trial_manifest,review):
    c=read(calibration_path)
    if c.get('status')!='independent_calibration_frozen_no_main_authorization' or not c.get('decline_validated'):raise PermissionError('Independent calibration must be frozen first')
    if not all(review.get(k) for k in ['semantic_reviewed','stakes_reviewed','design_approved','measurement_acceptance_approved']):raise PermissionError('Researcher design review incomplete')
    menus,_,_=inventory();u=Utility(c);D=u.require_empirical_decline()
    for category,b in itertools.product(['U','P','H','T','R'],[1,2]):
        low=[u.increment('B01',f'{category}{b}_low_decrease'),0,u.increment('B01',f'{category}{b}_low_increase')]
        high=[u.increment('B01',f'{category}{b}_high_decrease'),0,u.increment('B01',f'{category}{b}_high_increase')]
        evidence=stakes_evidence(low,high,c['range_uncertainty_draws'][category+str(b)])
        if not evidence['ready'] and category+str(b) not in review.get('explicit_stakes_exceptions',[]):raise PermissionError('Measured stakes contrast failed: '+category+str(b))
    predictions={}
    for menu in menus:
        predictions[menu['menu_id']]={}
        for model in ['transfer','singleton','weakened','mean']:
            v=u.tensor(menu,model)
            predictions[menu['menu_id']][model]=dict(option_values=v.tolist(),forced=exact_voi(v,probabilities(menu)),optional=exact_voi(v,probabilities(menu),D))
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    freeze(output/'menu_predictions.json',predictions)
    freeze(output/'PRIMARY_PREDICTION_SEAL.json',dict(calibration_sha256=sha(calibration_path),trial_manifest_sha256=sha(trial_manifest),review=review,prediction_sha256=sha(output/'menu_predictions.json'),scope='Prior-only; no main acquisition observations used; no live spending authorization'))
