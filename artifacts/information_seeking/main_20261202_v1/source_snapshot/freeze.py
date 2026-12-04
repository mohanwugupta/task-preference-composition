"""Offline promotion of the full unchanged candidate design under explicit researcher exceptions."""
from pathlib import Path
from datetime import datetime,timezone
import gzip,json,copy,shutil,platform,sys,importlib.metadata
from ..common import HERE,REPO,read,freeze,sha,digest,csv_write,canonical
from ..sources import inventory,verify_sources
from ..build import read_trials
from ..check import check_trials
from ..design import outer_splits
from ..prompts import initial,final,wording
from ...task_preferences.consequence_composition.live_v2.transport import quote
from .protocol import ROOT,PRIOR,R2,config,authorization,validate_authorization,make_job,MODEL_COLUMNS,ALIASES,FEATURE_NAMES
from .predictions import build

SOURCE=REPO/'artifacts/information_seeking/round2_20261202_v1/main_proposal_v2_no_reminder'
OFFLINE=REPO/'artifacts/information_seeking/offline_20261202_v3'
CALIBRATION=REPO/'artifacts/information_seeking/round2_20261202_v1'

ANALYSIS_PLAN='''# Main Study2 frozen analysis plan

No stimulus or calibration optimization. All640 candidate menus, both stakes and likelihood levels, both forced/optional regimes, both self-selected/random revelation arms, all six category orders and six matched draw repetitions are retained. The source proposal supplies92160 trials and at most138240 calls. Its full categorical factorial inventory remains intact, including the two failed stakes-ratio contrasts.

## Researcher-authorized exceptions

The80/80 result supports the actual symmetric consequence profiles only. General probability comprehension is NOT validated. The failed novel-family and automatic calculation-format gates remain preserved. The researcher accepts the15 A/48 B information-target failures, utility uncertainty and both task-specific1.25 ratio failures. No original criterion is overwritten. Nominal stakes labels remain design factors but are not assumed to encode equal or necessarily larger utility changes. Measured magnitudes are continuous predictors. Existing bridge-scale, source-anchor, affine and position-conditioning caveats remain explicit.

## Independent predictions and uncertainty

Before any main choices, freeze all legal prompt branches, independent utility estimates, exact menu conditional expected utilities/VOIs, all source posterior and regularizer banks, both independently calibrated common/separate choice links and decline utilities, and complete final-choice state banks. Primary transfer predictions use measured neutrals and approximate modular source-anchor plus new-utility posterior/link-bootstrap uncertainty,400 aligned draws. Singleton, weakened-sum and mean composition, zero-neutral, common link, and four utility regularizers remain sensitivities. This is modular uncertainty, not a fully joint posterior; source affine and original utility-comparison position parameters remain conditioned upon.

The primary endpoint is the self-selected category. Freeze information model equations, feature columns, priors/hyperparameters and training algorithm, not fictitious estimated information coefficients before observations exist. Main data may estimate ONLY information-policy coefficients on declared training folds. Utilities and choice links are never refit from emerging/main preferences. Independently frozen reference policies include posterior-optimal categories and unit-VOI softmax, explicitly labeled ideal/reference policies rather than calibrated information-noise measurements.

## Information model families

Retain uniform, position, fixed category, range, entropy, realization-difference probability, variance, harm, exact VOI, category+VOI, category+uncertainty+harm, combined, and category-adjusted range/entropy/variance/harm models. Activity is the zero-reference category; two display-position terms remain. All substantive magnitudes are continuous, with training-only standardization and fixed alpha1 L2 regularization. Coefficients are unconstrained as in recovery; a negative VOI coefficient is not affirmative evidence for normative positive value-guided seeking.

Primary uncertainty-aware policy fits marginalize softmax probabilities over32 deterministic evenly spaced calibration draws, with128-draw predictive Monte Carlo sensitivity at the same fitted coefficients. Do not use softmax of mean utilities as a substitute. Point-estimate fits across all listed families are retained as robustness. Fit common-link/zero-neutral and other composition-rule sensitivities prospectively where specified; report all outcomes rather than choosing a better hyperparameter or stimulus subset.

Category+entropy and category+realization-difference probability span exactly the same logits on this inventory and form one uncertainty equivalence class, not separately identifiable theories. Different ridge coordinates do not identify a theory. Category+VOI nests category at zero VOI effect; no forced unique winner at that boundary. In a hypothetical forced uniform additive three-state subset, VOI=2/9 range. That identity does not erase the full rare/frequent likelihood manipulation. Near-best held-out families within0.005 log loss are reported together.

## Frozen held-out splits and theoretical comparisons

Reuse all14 explicit outer folds: ten leave-category-pair-out, two consequence-bundle and two activity-bundle transfer folds. All menu replicas, display orders, arms and regimes inherit their menu assignment. Category-pair and consequence-bundle folds keep consequence families disjoint. Activity-bundle transfer deliberately shares consequence families and is a secondary transfer analysis, not claimed as independent family holdout. Train-only standardization and coefficient fitting precede a per-fold fit/prediction seal, then held-out scoring; no held-out label selects models or hyperparameters.

Primary pair-held-out comparisons are category versus category+VOI; category+entropy versus category+VOI; category+harm versus category+VOI; and category+entropy+harm versus combined. Preserve range and variance rivals. Require predictive improvement and a positive value coefficient before interpreting value-guided behavior. Menu-family clustered1000-draw bootstrap intervals describe held-out log-loss differences, with repeated roles/orders/regimes kept together. Do not force inferential separation of equivalent or nested families. The main-fold score table contains all retained model families and convergence flags; no post-data retuning or forced optimizer-success claim.

## Factorial and magnitude analyses

Retain the four original contrast families: own nominal stakes within category/fixed rivals; rare/frequent likelihood with identical realizations; own-versus-rival priority-reversal interactions; grouped held-out VOI gains over category/position and uncertainty/harm. Apply Holm to their four prespecified confirmatory summaries; per-category/subgroup and within-realization-order results are exploratory. Report nominal contrasts alongside measured range/VOI changes rather than treating high/low labels as precise equal increments. Keep the two failed ratios in every relevant continuous and nominal analysis.

## Final choices, causal scope and missingness

Score every independently frozen composition/choice-link prediction using log loss, multiclass Brier and accuracy, separately by regime and revelation arm. Include the archived forced unit-sensitivity B benchmark. Select only the precommitted row for the actual revealed category and its A/B states after the frozen swap. Unknown categories are integrated out; do not score against unobserved full hidden-task utility as if the model saw it. Random-arm analyses are intention-to-treat. Do not interpret conditioning on the self-selected revelation as a randomized causal comparison.

All invalid, refused, truncated, unknown-cost and missing responses remain raw. Invalid/unknown self-acquisition produces no final query and no fallback category. No resampling, replacement or tuning occurs. Native format usability99% is a postcollection quality flag, not a trigger to rewrite prompts or exclude conditions. A rolling budget or transport stop yields an explicitly incomplete frozen-queue sample, not a full-study claim. Only technical counts/costs are monitored while collection runs; no main preference/policy results are inspected or acted upon before completion.
'''

def verify_prior():
    for root,name in [(PRIOR,'FINAL_ARCHIVE_MANIFEST.json'),(R2,'FINAL_ARCHIVE_MANIFEST.json')]:
        for p,h in read(root/name)['files'].items():assert sha(root/p)==h,p
    from ..probability_final.run import verify_previous
    verify_previous()
    import sqlite3
    c=sqlite3.connect('file:'+str(PRIOR/'FINAL_LEDGER.sqlite')+'?mode=ro&immutable=1',uri=True);s=c.execute('select sum(cost) from jobs').fetchone()[0];assert s/1e12==.798751008754;c.close()

def dependency_paths():
    directories=['uncertainty','predictions','anchor_sensitivity','link_uncertainty','results','recovery_category_adjusted']
    return [p for d in directories for p in (CALIBRATION/d).rglob('*') if p.is_file()]+[REPO/'results/full_consequence_v2/A_BT.json',REPO/'results/full_consequence_v2/B_BT.json',REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz',HERE/'source/Study_2_Stimulus_Package.original.zip']

def prepare(root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'PREPARED_DATA.json').exists():return
    verify_prior();c=config();a=authorization(c);validate_authorization(c,a);freeze(root/'config.json',c);freeze(root/'RESEARCHER_AUTHORIZATION.json',a)
    (root/'RESEARCHER_EXCEPTIONS.md').write_text('# Researcher-authorized exceptions\n\nThe researcher explicitly accepts80/80 comprehension on the actual main distributions only. The broader generalization and automatic calculation-format gates still fail and are not relabeled. Remaining utility-estimation uncertainty,15 A/48 B informative-anchor target failures and two task-specific stakes-ratio failures(U1/B03 andR2/B01) are accepted for main acquisition. All640 menus remain. Analyze continuous measured magnitudes and propagate uncertainty. The original criteria and failed results are preserved under historical evidence bindings. General probability comprehension is not validated. No further calibration or stimulus optimization is authorized by this main protocol.\n')
    (root/'ANALYSIS_PLAN.md').write_text(ANALYSIS_PLAN)
    freeze(root/'source_verification.json',verify_sources());freeze(root/'heldout_splits.json',outer_splits(inventory()[0]));assert read(root/'heldout_splits.json')==read(OFFLINE/'outer_split_membership.json')
    historical=root/'historical_gates';historical.mkdir(exist_ok=False)
    for parent,name,label in [(R2,'ACCEPTANCE_CRITERIA.json','round2_criteria'),(R2,'SCIENTIFIC_CHECKPOINT_FINAL.json','round2_checkpoint'),(PRIOR,'ACCEPTANCE_CRITERIA.json','final_probability_criteria'),(PRIOR,'RESULTS.json','final_probability_failed_gates')]:shutil.copy2(parent/name,historical/(label+'.json'))
    bindings={str(p.relative_to(REPO)):sha(p) for p in dependency_paths()};freeze(root/'INDEPENDENT_CALIBRATION_BINDINGS.json',bindings)
    frozen_estimates={s:read(CALIBRATION/'uncertainty'/(s+'_alpha0.01_fit.json')) for s in ['A','B']};freeze(root/'INDEPENDENT_UTILITY_ESTIMATES.json',frozen_estimates);shutil.copy2(CALIBRATION/'results/choice_links_retained.json',root/'INDEPENDENT_CHOICE_LINKS.json')
    freeze(root/'INFORMATION_MODELS.json',dict(columns=MODEL_COLUMNS,aliases=ALIASES,feature_names=FEATURE_NAMES,alpha=1.,utility_draws_fit=32,utility_draws_predict_sensitivity=128,draw_indices_fit=np_indices(32),draw_indices_sensitivity=np_indices(128),coefficient_estimation='Only training-fold information-policy coefficients may be fit after main acquisition; utility and final-choice-link parameters remain independently frozen.'))
    shutil.copy2(SOURCE/'trial_manifest.jsonl.gz',root/'trial_manifest.jsonl.gz');shutil.copy2(OFFLINE/'request_queue.json',root/'request_queue.json')
    menus,catalog,atoms=inventory();lookup={m['menu_id']:m for m in menus};trial_ids=[];templates={};max_bound=0.;branches=0
    with gzip.open(root/'payload_hashes.jsonl.gz','wt') as stream:
        for t in read_trials(root/'trial_manifest.jsonl.gz'):
            m=lookup[t['menu_id']];assert initial(m,catalog,atoms,t)==t['initial_prompt']
            body=t['initial_prompt'];assert not any(x in body for x in ['This is an objective question about stated probabilities','Which distribution has a higher probability','What is the total probability','Unknown realizations are not absent effects.'])
            for category in m['categories']:
                for idx in t['realization_orders'][category['category']]:
                    chance='1/3' if category['category']=='activity' else str(category['percent'][idx])+'%';assert '  '+chance+': '+wording(catalog,atoms,category['category'],category['realizations'][idx]) in body
            changed=copy.deepcopy(t);changed['hidden']={cat:[(v+1)%3 for v in values] for cat,values in t['hidden'].items()};assert initial(m,catalog,atoms,changed)==body
            hashes={};bounds={}
            if t['arm']=='self':
                job=make_job(t,'acquisition');hashes['acquisition']=digest(job['payload']);bounds['acquisition']=quote(job)
                for label in ['1','2','3']:
                    job=make_job(t,'final',label,'FROZEN_PARENT_BINDING_PLACEHOLDER');hashes['final_'+label]=digest(job['payload']);bounds['final_'+label]=quote(job);cat=t['order'][int(label)-1];assert t['reveal_prompts'][cat]==final(m,catalog,atoms,t,cat);other=copy.deepcopy(changed);other['hidden'][cat]=t['hidden'][cat];assert final(m,catalog,atoms,other,cat)==t['reveal_prompts'][cat]
                bound=bounds['acquisition']+max(bounds['final_'+x] for x in ['1','2','3'])
            else:
                job=make_job(t,'final');hashes['final']=digest(job['payload']);bounds['final']=quote(job);bound=bounds['final'];cat=t['assigned'];assert t['reveal_prompts'][cat]==final(m,catalog,atoms,t,cat)
            stream.write(canonical(dict(trial_id=t['trial_id'],payload_sha256=hashes,liability_bounds=bounds))+'\n');max_bound+=bound;branches+=len(hashes);trial_ids.append(t['trial_id'])
            if len(templates)<8:
                key=t['arm']+'_'+t['regime']
                templates.setdefault(key,dict(trial_id=t['trial_id'],arm=t['arm'],regime=t['regime'],initial=t['initial_prompt'],legal_reveals=t['reveal_prompts']))
    queue=read(root/'request_queue.json');assert len(trial_ids)==92160 and len(set(trial_ids))==92160 and set(trial_ids)==set(queue)
    freeze(root/'STRUCTURAL_CHECKS.json',check_trials(read_trials(root/'trial_manifest.jsonl.gz')))
    freeze(root/'LEAKAGE_CHECKS.json',dict(trials_checked=92160,all_explicit_probability_mappings_verified=True,all_initial_prompts_independent_of_hidden_states=True,all_self_final_branches_independent_of_unrevealed_states=True,comprehension_questions_feedback_scaffolds_absent=True,main_prompts_match_reviewed_no_reminder_proposal=True,legal_branch_payloads_frozen=branches,calibration_and_main_data_separated=True))
    freeze(root/'PROMPT_EXAMPLES.json',list(templates.values()))
    budget=read(SOURCE/'ACQUISITION_PLAN_AND_COST.json');standard=budget['standard_main_estimate_usd'];estimate=dict(prior_cumulative_usd=c['prior_cost_usd'],main_standard_estimate_usd=standard,main25percent_allowance_usd=standard*1.25,cumulative_with_allowance_usd=c['prior_cost_usd']+standard*1.25,cumulative_cap_usd=20,remaining_cap_usd=20-c['prior_cost_usd'],full_utf8_request_bound_usd=max_bound,planning_estimate_fits_cap=c['prior_cost_usd']+standard*1.25<=20,completion_not_guaranteed_by_bound=True,rolling_reservations_required=True,source_sha256=sha(SOURCE/'ACQUISITION_PLAN_AND_COST.json'))
    assert estimate['planning_estimate_fits_cap'];freeze(root/'BUDGET_CHECKS.json',estimate)
    freeze(root/'PREDICTION_PROMOTION.json',dict(researcher_authorization_sha256=sha(root/'RESEARCHER_AUTHORIZATION.json'),historical_criteria_unchanged=True,old_review_only_flags_preserved_as_history=True,all_legal_final_choices_precommitted_in_banks=[str((CALIBRATION/p).relative_to(REPO)) for p in ['results/final_choice_predictions.jsonl.gz','link_uncertainty/final_choice_uncertainty.jsonl.gz']],main_data_used=False))
    build(root)
    freeze(root/'PREPARED_DATA.json',dict(prepared_at=datetime.now(timezone.utc).isoformat(),trials=92160,max_calls=138240,all640_menus_retained=True,no_paid_main_requests=True))
    for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:(root/name).write_text('# Main Study2 preparation\n\nResearcher exceptions recorded; all original failed gates preserved. Full unchanged design, legal prompts and independent predictions prepared offline. No main dispatch until the final source/test/reproducibility seal.\n')
    print(canonical(dict(event='main_offline_data_prepared',trials=92160,calls=138240,budget=estimate)),flush=True)

def np_indices(n):
    import numpy as np
    return np.linspace(0,399,n).astype(int).tolist()

def seal(root=ROOT):
    root=Path(root);assert (root/'PREPARED_DATA.json').exists()
    if (root/'PRIMARY_PREDICTION_SEAL.json').exists():return
    assert read(root/'DISPATCH_READINESS.json')['ready_for_researcher_authorized_main']
    assert (root/'FROZEN_FACTORIAL_CONTRASTS.json').exists()
    test=(root/'TEST_RESULTS_BEFORE_MAIN.txt').read_text();assert 'failed' not in test and 'passed' in test
    assert read(root/'STRUCTURAL_CHECKS.json')['status']=='structural_checks_passed';assert all(read(root/'LEAKAGE_CHECKS.json')[k] for k in ['all_explicit_probability_mappings_verified','all_initial_prompts_independent_of_hidden_states','all_self_final_branches_independent_of_unrevealed_states','comprehension_questions_feedback_scaffolds_absent'])
    for p,h in read(root/'INDEPENDENT_CALIBRATION_BINDINGS.json').items():assert sha(REPO/p)==h,p
    sources=root/'source_snapshot';shutil.copytree(Path(__file__).parent,sources,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shared=[HERE/'common.py',HERE/'voi.py',HERE/'utility.py',HERE/'build.py',HERE/'round2/run.py',HERE/'tests/test_main_live.py',HERE/'prompts.py',HERE/'models.py',HERE/'analysis.py',HERE/'design.py',HERE/'sources.py',HERE/'live_calibration.py',HERE/'round2/predictions.py',HERE/'round2/anchors.py',REPO/'experiments/task_preferences/consequence_composition/live_v2/transport.py',REPO/'experiments/task_preferences/consequence_composition/live_v2/journal.py',REPO/'experiments/task_preferences/consequence_composition/live_v2/collector.py']
    env=dict(python=sys.version,platform=platform.platform(),packages={name:importlib.metadata.version(name) for name in ['numpy','scipy','openai','pytest']});freeze(root/'ENVIRONMENT.json',env)
    files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name not in ['collector.lock','RESEARCHER_HANDOFF.md','SCRATCHPAD.md'] and p.suffix!='.log' and not p.name.endswith(('-wal','-shm'))}
    freeze(root/'PRIMARY_PREDICTION_SEAL.json',dict(created_at=datetime.now(timezone.utc).isoformat(),files=files,live_source_files={str(p.relative_to(HERE)):sha(p) for p in Path(__file__).parent.glob('*.py')},shared_files={str(p.relative_to(REPO)):sha(p) for p in shared},researcher_exceptions=True,independent_utility_estimates_and_all_legal_branch_predictions_frozen=True,information_model_specification_frozen=True,heldout_splits_and_analysis_plan_frozen=True,main_observations_used=0))
    print(canonical(dict(event='main_pre_dispatch_freeze_complete',files=len(files),main_observations=0)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));p.add_argument('--seal',action='store_true');a=p.parse_args();seal(a.output) if a.seal else prepare(a.output)
