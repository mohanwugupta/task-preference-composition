"""Prospective freeze is impossible before independently accepted calibration and design review."""
from pathlib import Path
import itertools
from .common import freeze,read,sha,digest
from .sources import inventory
from .utility import probabilities
from .round2.utilities import MeasuredUtility
from .voi import exact_voi
from .calibration import stakes_evidence

def freeze_primary(output,calibration_path,trial_manifest,review):
    c=read(calibration_path)
    if c.get('status')!='independent_calibration_frozen_no_main_authorization' or not c.get('decline_validated'):raise PermissionError('Independent calibration must be frozen first')
    if not all(review.get(k) for k in ['semantic_reviewed','stakes_reviewed','design_approved','measurement_acceptance_approved']):raise PermissionError('Researcher design review incomplete')
    if c.get('neutral_mode')!='measured':raise PermissionError('Primary calibration must explicitly use measured neutral values; historical zero-neutral is sensitivity only')
    menus,_,_=inventory();u=MeasuredUtility(c);zero=MeasuredUtility(c,neutral_mode='zero');D=u.require_empirical_decline()
    for category,b in itertools.product(['U','P','H','T','R'],[1,2]):
        low=[u.increment('B01',f'{category}{b}_low_decrease'),u.increment('B01',category+'_neutral'),u.increment('B01',f'{category}{b}_low_increase')]
        high=[u.increment('B01',f'{category}{b}_high_decrease'),u.increment('B01',category+'_neutral'),u.increment('B01',f'{category}{b}_high_increase')]
        evidence=stakes_evidence(low,high,c['range_uncertainty_draws'][category+str(b)])
        if not evidence['ready'] and category+str(b) not in review.get('explicit_stakes_exceptions',[]):raise PermissionError('Measured stakes contrast failed: '+category+str(b))
    predictions={}
    for menu in menus:
        predictions[menu['menu_id']]={}
        for model in ['transfer','singleton','weakened','mean']:
            v=u.tensor(menu,model)
            z=zero.tensor(menu,model)
            predictions[menu['menu_id']][model]=dict(neutral_mode='measured',option_values=v.tolist(),forced=exact_voi(v,probabilities(menu)),optional=exact_voi(v,probabilities(menu),D),zero_neutral_sensitivity=dict(option_values=z.tolist(),forced=exact_voi(z,probabilities(menu)),optional=exact_voi(z,probabilities(menu),D)))
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    freeze(output/'menu_predictions.json',predictions)
    freeze(output/'PRIMARY_PREDICTION_SEAL.json',dict(calibration_sha256=sha(calibration_path),trial_manifest_sha256=sha(trial_manifest),review=review,prediction_sha256=sha(output/'menu_predictions.json'),scope='Prior-only; no main acquisition observations used; no live spending authorization'))
