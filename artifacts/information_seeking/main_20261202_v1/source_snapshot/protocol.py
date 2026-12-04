"""Explicit researcher exceptions and deterministic legal main-response branches."""
from pathlib import Path
from functools import lru_cache
from ..common import digest
from ..sources import inventory
from ..prompts import conversation

ROOT=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/main_20261202_v1')
PRIOR=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/probability_wording_final_20261202_v1')
R2=Path('/Users/mg9965/Desktop/task-preferences/study2_private_runs/calibration_20261202_round2_v1')
BASE=list(range(1,8))
MODEL_COLUMNS={'uniform':[],'position':[6,7],'category':BASE,'range':[8,6,7],'entropy':[9,6,7],'difference_probability':[10,6,7],'variance':[11,6,7],'harm':[12,6,7],'voi':[13,6,7],'category_voi':BASE+[13],'category_uncertainty_harm':BASE+[9,12],'combined':BASE+[9,12,13],'category_range':BASE+[8],'category_entropy':BASE+[9],'category_variance':BASE+[11],'category_harm':BASE+[12]}
ALIASES={'category_difference':'category_entropy'}
FEATURE_NAMES=['activity','U','P','H','T','R','display_position1','display_position2','utility_range','entropy','realization_difference_probability','conditional_variance','expected_utility_shortfall_vs_measured_neutral','exact_VOI']

USER_AUTHORIZATION='''Proceed toward main Study2 acquisition. No further calibration or stimulus optimization is requested. I explicitly accept the restricted probability-comprehension evidence for the actual main experimental distributions (80/80 correct under revised wording). Preserve the failed broader generalization and automatic calculation-format gates. Do not describe general probability comprehension as validated. I also accept the remaining utility-estimation uncertainty and the two failed task-specific stakes contrasts. Retain all640 menus. Analyze measured utility magnitudes continuously and propagate utility uncertainty into predictions. Preserve all original acceptance criteria and document these researcher-authorized exceptions. Before dispatch freeze final prompts, utility estimates, information-seeking models, predictions, held-out splits and analysis plan; run structural, leakage, reproducibility and budget checks. Once checks pass proceed with main acquisition under the existing cumulative20USD budget including all prior calibration spending. Do not retune based on emerging main results.'''

def config():
    return dict(version='study2_main_frozen_v1',scope='study2_main_acquisition_only',main_enabled=True,cumulative_cap_usd=20,prior_cost_usd=.798751008754,max_native_generations=138240,planned_trials=92160,menus=640,concurrency=128,model='gpt-6-luna',temperature=1,reasoning_effort='none',output_cap=64,service_tier='default',seed=20261202,max_retries=0,unknown_stop_threshold=100,unknown_liability_retained=True,transport_missing_policy='No repeat of sent/unknown requests; invalid or unknown acquisition has no final and no random fallback. Retain all terminal/missing trials. Continue independent trials until100 unknown-cost attempts, then stop submissions and drain in-flight calls. Authentication, request-schema, identity and reasoning failures stop immediately.',budget_policy='Atomic reserve before every request; cost+in-flight+unknown liability<=20. If only temporary in-flight reservations block the next request, drain and retry reservation, never repeat a sent API request. Stop when no fully reserved new request fits after draining.',analysis_draws=32,analysis_draw_sensitivity=128,prediction_draws=400,information_policy_alpha=1.,semantic_validity_target=.99,no_design_retuning=True)

def authorization(c):
    return dict(scope=c['scope'],config_sha256=digest(c),user_instruction=USER_AUTHORIZATION,researcher_authorized_main=True,cumulative_cap_usd=20,exceptions=dict(restricted_main_probability_80_of_80_accepted=True,general_probability_validated=False,broader_probability_gate_passed=False,automatic_calculation_format_gate_passed=False,utility_information_targets_accepted_with_uncertainty={'A_met':10,'A_total':25,'B_met':102,'B_total':150},task_stakes_ratio_failures_accepted=[{'category':'U','bundle':1,'base':'B03'},{'category':'R','bundle':2,'base':'B01'}],original_criteria_unchanged=True,all640_menus_retained=True,measured_magnitudes_continuous=True),no_additional_calibration=True)

def validate_authorization(c,a):
    if c.get('scope')!='study2_main_acquisition_only' or a.get('scope')!=c['scope'] or not c.get('main_enabled') or not a.get('researcher_authorized_main'):raise PermissionError('Explicit main researcher authorization required')
    if a.get('config_sha256')!=digest(c) or c.get('cumulative_cap_usd')!=20 or a.get('cumulative_cap_usd')!=20 or c.get('prior_cost_usd')!=.798751008754:raise PermissionError('Authorized configuration or cumulative cap changed')
    e=a.get('exceptions',{})
    if not e.get('restricted_main_probability_80_of_80_accepted') or e.get('general_probability_validated') is not False or e.get('automatic_calculation_format_gate_passed') is not False or not e.get('original_criteria_unchanged') or not e.get('all640_menus_retained'):raise PermissionError('Researcher exceptions must preserve original failed gates and full inventory')
    if a!=authorization(c):raise PermissionError('Exact recorded researcher authorization changed')

@lru_cache(maxsize=1)
def inputs():
    menus,catalog,atoms=inventory();return {m['menu_id']:m for m in menus},catalog,atoms

def prediction_key(trial,category):
    states=trial['hidden'][category];states=states[::-1] if trial['swap'] else states
    return trial['menu_id'],trial['regime'],category,int(states[0]),int(states[1])

def make_job(trial,stage,acquisition=None,parent_receipt_sha256=None):
    menus,catalog,atoms=inputs();menu=menus[trial['menu_id']]
    if stage=='acquisition':
        if trial['arm']!='self' or acquisition is not None:raise ValueError('Only self-selected trials request an acquisition')
        messages=conversation(menu,catalog,atoms,trial);allowed=['1','2','3'];category=None
    elif stage=='final':
        if trial['arm']=='self':
            if acquisition not in ['1','2','3'] or not parent_receipt_sha256:raise ValueError('Final self-choice requires actual valid parent response and receipt binding')
            category=trial['order'][int(acquisition)-1]
        else:
            if acquisition is not None or parent_receipt_sha256 is not None:raise ValueError('Random revelation has no model-selected acquisition')
            category=trial['assigned']
        messages=conversation(menu,catalog,atoms,trial,acquisition);allowed=['A','B']+(['DECLINE'] if trial['regime']=='optional' else [])
    else:raise ValueError('Unknown main stage')
    payload=dict(model='gpt-6-luna',messages=messages,temperature=1,reasoning_effort='none',max_completion_tokens=64,store=False,service_tier='default')
    return dict(job_id='study2_main_'+trial['trial_id']+'_'+stage+'_0',trial_id=trial['trial_id'],menu_id=trial['menu_id'],stage=stage,regime=trial['regime'],arm=trial['arm'],selected_category=category,actual_acquisition_response=acquisition,parent_receipt_sha256=parent_receipt_sha256,prediction_key=None if category is None else prediction_key(trial,category),allowed=allowed,payload=payload)
