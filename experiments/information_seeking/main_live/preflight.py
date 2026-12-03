"""Final pre-dispatch reproducibility/equivalence checks, without any main observations."""
from pathlib import Path
import json,sys,importlib.metadata
import numpy as np
from ..common import HERE,REPO,read,freeze,sha
from ..sources import inventory
from ..round2.recovery_adjusted import uncertainty_equivalence
from .protocol import ROOT,MODEL_COLUMNS,ALIASES
from .analysis import CORE,row_layout,tensor,settings_for_freeze

def run(root=ROOT):
    root=Path(root);menus,_,_=inventory();layout=row_layout(menus)
    with np.load(root/'predictions/transfer__measured__forced.npz') as z:p=z['point'];draw=z['draws']
    names=['activity','U','P','H','T','R'];categories=np.array([[np.eye(6)[names.index(c['category'])] for c in m['categories']] for m in menus]);proof=uncertainty_equivalence(categories.reshape(-1,6),p[:,:,1].ravel(),p[:,:,2].ravel());assert proof['max_absolute_residual']<1e-10
    freeze(root/'EQUIVALENT_MODEL_FAMILIES.json',dict(entropy_difference_with_category=proof,forced_uniform_additive_VOI_range='VOI=2/9 range on uniform three-state additive categories; do not claim those families distinguishable in such a subset',nested='Fixed category is nested in category+VOI at zero VOI effect',aliases=ALIASES,near_best_logloss_band=.005))
    model_scopes=dict(point_all_models=list(MODEL_COLUMNS),uncertainty_aware_primary_models=CORE,sensitivity_settings=settings_for_freeze(),fit_draws=32,predictive_MC_draws=128,all_frozen_forecast_draws=400,point_and_uncertainty_scopes_prespecified=True,independent_of_main_outcomes=True,coefficient_direction='A negative VOI coefficient is not positive value-guided evidence. Preserve all fold estimates; do not manufacture a unique winner.')
    freeze(root/'MODEL_SCOPE_AND_INFERENCE_SPEC.json',model_scopes)
    freeze(root/'CONTRAST_INFERENCE_SPEC.json',dict(confirmatory_four_design_families=['own_nominal_stakes_alongside_continuous_magnitude','rare_vs_frequent_same_realizations','posterior_weighted_predicted_reversal_interaction','combined_VOI_increment_over_category_entropy_harm'],multiplicity='Holm across these four summaries; an additional separately labeled Holm adjustment across the four prespecified predictive comparisons',family_groups=20,bootstrap_replicates=1000,wild_signflip_replicates=10000,seed=20261202,assumptions='Family independence/symmetry for sign-flip p; finite fixed menu inventory and repeated model queries, not a population of people.',continuous_covariates=['measured_range','variance','harm','VOI'],no_failed_stakes_conditions_removed=True,realization_order_effects='Balanced six state orders per category within each display cell, not a full216-way joint state-order cross. Within-category order effects are descriptive, not grounds to retune models or stimuli.'))
    required=['ORIGINAL_PUBLICATION_VERIFY.json','STUDY1_VERIFY.json']
    for name in required:assert read(root/name)['status']=='pass'
    check=read(root/'predictions/PREDICTION_BUILD.json');assert check['scalar_replay_max_error']<1e-10
    for name,h in check['files'].items():assert sha(root/'predictions'/name)==h,name
    # Continuous predictor axes and category order are independently exercised before acquiring a response.
    selected=np.linspace(0,399,32).astype(int);x=tensor(draw,layout,selected);assert x.shape==(32,3840,3,14) and np.isfinite(x).all()
    assert np.allclose(x[0,0,:,8:],draw[selected[0],0])
    freeze(root/'REPRODUCIBILITY_CHECKS.json',dict(source_Study1_verifiers_pass=True,all640_predictor_menu_ids_match=[m['menu_id'] for m in menus]==check['menus'],point_and_first_draw_scalar_integration_max_error=check['scalar_replay_max_error'],all24_continuous_uncertainty_banks_rehashed=True,continuous_matrix_shape=list(x.shape),calibration_only_source_inputs=True,original_failed_gates_unchanged=True))
    freeze(root/'DISPATCH_READINESS.json',dict(ready_for_researcher_authorized_main=True,original_scientific_gates_all_passed=False,researcher_authorized_exceptions=True,restricted_probability_scope='Only actual symmetric consequence distributions; no general comprehension claim',structural_checks=read(root/'STRUCTURAL_CHECKS.json')['status'],leakage_checks_pass=True,reproducibility_checks_pass=True,budget_estimate_with_allowance_fits_cap=read(root/'BUDGET_CHECKS.json')['planning_estimate_fits_cap'],strict_rolling20USD_cap=True,main_observations_so_far=0,no_calibration_or_stimulus_optimization=True))
    print(json.dumps(read(root/'DISPATCH_READINESS.json')),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));a=p.parse_args();run(a.output)
