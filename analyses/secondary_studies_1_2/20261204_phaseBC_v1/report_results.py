"""Researcher checkpoint3 narrative from saved numerical artifacts;no model fitting."""
import csv,itertools
import numpy as np
from context import *

def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(v).replace('|','\\|') for v in row)+' |' for row in rows])+'\n'
def write(n,t):(HERE/n).write_text(t)
def run():
 assert read(HERE/'results/POLICY_REFIT_COMPLETION.json')['replicates']==100
 info=read(HERE/'results/INFORMATION_AGGREGATE_SCORES.json');choice=read(HERE/'results/CHOICE_AGGREGATE_SCORES.json');contrasts=read(HERE/'results/FOUR_INFORMATION_COMPARISONS.json');refit=read(HERE/'results/REFITTED_POLICY_SENSITIVITY.json');source=read(HERE/'results/SOURCE_POLICY_SENSITIVITY.json');dispositions=read(HERE/'results/FINAL_CHOICE_DISPOSITIONS.json');links={n:read(HERE/f'calibration/LINK_{n.upper()}.json') for n in ['common','separate']};ident=read(HERE/'results/TIE_MODEL_IDENTIFIABILITY.json');worked=read(HERE/'results/ACTUAL_NUMERICAL_WORKED_EXAMPLE.json');interaction=read(HERE/'results/LIKELIHOOD_INTERACTION_METHOD_REVIEW.json');coeff=read(HERE/'results/COMBINED_POLICY_COEFFICIENTS.json');mc=read(HERE/'results/MC128_SENSITIVITY.json');rand=read(HERE/'results/RANDOM_ASSIGNMENT_INFERENCE.json');verify=read(HERE/'evidence/INDEPENDENT_VERIFY.json')
 basetable=[]
 for reg in ['forced','optional']:
  rr={r['model']:r for r in info if r['setting']=='primary_mixture' and r['scheme']=='pair' and r['regime']==reg}
  for m in ['category','category_magnitude','category_range','category_voi','category_behavior','combined']:basetable.append([reg,m,rr[m]['n'],f"{rr[m]['logloss']:.6f}"])
 text='''# Study 2 retrospective secondary analysis — checkpoint 3

**The planned offline B/C comparisons and uncertainty runs are complete. A likelihood-interaction interpretation remains qualified by the frozen formula and exact predictor overlaps. Stop for researcher review before Phase D.** Original studies, Phase A, stimuli, responses, frozen scores and the root README are unchanged. No new data or paid calls were used.

The most consequential findings are that independently measured magnitude helps predict which information Luna requests; decision value alone does not explain that pattern uniquely; and the independently calibrated final-choice link transports poorly to tied and optional choices. Better prediction is evidence about behavior, not an identified internal evaluative algorithm.

## Independent measurement was rebuilt first

The approved source proposal supplies all 73 A anchors (72 outcomes plus zero reference) and 4,164 task anchors. Source A uses its A-only selected penalty 1 and shared position; source B uses penalty 1/no position; conditional source D uses D-train penalty .1. Existing Study 2 observations then measure 25 A targets (20 new outcomes and five neutrals) and 150 B targets (120 single-consequence tasks and 30 neutrals). Five-fold unordered-edge calibration selects **.1 for each new-target scale**, refitting all free utilities in every training fold. Neither main requests nor final choices estimate these utilities.

The retained counts comprise 1,580 valid A observations and 10,132 valid B observations from 10,136 attempts. The four invalid B calibration observations remain in attempt counts. The 73/4,164 historical anchors remain fixed on their revised source scales. Every new target and condition remains; there was no stimulus selection using measured preferences.

The primary A→task bridge remains the GLS formula specified in the plan; OLS is a separately labeled sensitivity. Revised GLS is **−.1219575159 + .3270329299 × A**; OLS is **−.0907464820 + .4164859168 × A**. Both are re-estimated within source draws. Decline, common/separate sensitivities and physical-position slopes are independently recalibrated on the existing training partition, not transported unchanged from the old gauge. Their held-out calibration scores are retained separately from main scores.

'''
 text+=table(['Link','Forced sensitivity','Optional sensitivity','Decline utility','Forced A/B log-odds position term','Optional centered position slope'],[[n]+[f'{links[n][k]:.6f}' for k in ['lambda_forced','lambda_optional','decline','position_forced','position_optional']] for n in ['common','separate']])
 text+='''
There are 400 fresh paired calibration/link refits, using the 200 preserved source draws twice with fresh count simulations. These are not 400 unique source draws or a fully joint Bayesian posterior. Selected penalties remain fixed. Saturation, directed likelihood bounds and .001/.01/.1/1 prior envelopes are in the utility ledger; finite regularized estimates are not precise cardinal measurements. Both category-specific measured neutrals and the zero-neutral sensitivity are preserved. Historical comprehension failures and two task-specific stakes failures remain; general probability comprehension has not been validated.

![Independent measurement revision](figures/B01_utility_revision.png)

## Which information is requested?

Information priority is valid requests for a category divided by valid self-selected trials offering it. Every policy keeps the three offered alternatives together. Category identity and two display-position coefficients are included; source-derived predictors use training-only standardization and fixed summed-count ridge penalty 1. The original ten pair-heldout and four bundle-heldout splits remain. “Unseen pairing” means a new pairing of previously seen categories, not a new semantic category. The table below uses the primary 32-draw mixture and pair holdouts; other split schemes are separate in the complete score table.

'''
 text+=table(['Regime','Model','Valid requests','Held-out log loss'],basetable)
 text+='''
Lower log loss means assigning more probability to the observed requested category. The combined model includes uncertainty (entropy), expected harm, neutral-relative evaluative magnitude and normative decision value. It does not prove that the model internally computes those quantities.

'''
 text+=table(['Frozen comparison (alternative−baseline)','Loss difference','1,000 linked-block percentiles','100 refitted-policy percentiles'],[[r['alternative']+' − '+r['baseline'],f"{r['loss_difference']:.6f}",r['linked_block_percentiles'],refit[i]['refitted_policy_percentiles']] for i,r in enumerate(contrasts)])
 text+='''
Adding magnitude beyond category/position, uncertainty, harm and VOI improves loss by about .0167 nats/request. The magnitude coefficient is positive in every primary pair-heldout fold. The result is stable in the source-draw sensitivity and 100 block refits. Adding VOI after magnitude improves loss by only .000225; the refitted-policy range includes zero and this is below the prespecified .005 practical-resolution threshold. Its conditional coefficient is **negative in every primary pair-heldout fold**. A favorable category+VOI score must therefore not be converted into a claim of positive incremental normative VOI in the richer account.

The independently noisy-policy value performs worse than normative VOI by about .00943 in the specified comparison. This is not proof that Luna is an optimal chooser: the independent choice link itself predicts main ties and optional choices poorly. Both predictors also share measured magnitudes and probability structure.

![Magnitude and information priority](figures/B02_magnitude_and_priority.png)
![Empirical positive/negative endpoints and range](figures/B06_endpoint_signs_and_range.png)
![Stakes and likelihood cells](figures/B07_stakes_likelihood_cells.png)
![Complete matched-menu family](figures/B08_matched_menu_requests.png)
![Held-out policy prediction](figures/B03_information_prediction.png)
![Incremental predictive comparisons](figures/B04_incremental_predictions.png)

## Important mathematical overlaps

At the point estimates, every one of the 1,280 consequence alternatives has measured neutral between the endpoint utilities. Consequently **range = 2 × magnitude** there. Activity uses mean absolute deviation from its three-activity mean, so whole-policy range/magnitude models can differ through the activity alternative and through neutral-order uncertainty in calibration draws. Their tiny prediction difference does not identify distinct consequence mechanisms.

For symmetric tail probability t and middle neutral, forced-choice normative VOI equals t(1−t)×range. Thus the actual main consequence distributions imply **V=.18M+.30M×frequent**. This identity holds across all consequence menu conditions at the point bank. The general uniform-three-level identity V=2R/9 also holds for the activity alternative. Category-adjusted entropy and realization-difference probability retain their exact established model-family equivalence; ridge coordinates can nevertheless give different penalized estimates.

The forced combined model can be re-expressed as likelihood-specific magnitude slopes for consequence alternatives. The negative partial V coefficient corresponds to a smaller magnitude slope in frequent than rare conditions, not an independently manipulated negative causal effect of decision relevance. Entropy supplies a likelihood intercept component in that richer model. The separate frozen fourth comparison, category+M+V versus category+M+V+M×frequent, lacks a free likelihood main effect and is **not a clean hierarchical moderation test**. We preserve it but do not claim an isolated moderation finding. Review a hierarchical sensitivity before fitting a new specification.

All nominal low/high and rare/frequent cells remain. Matched controls contain 40 menus per matched configuration, with activity retained as a third alternative. Matched nominal stakes do not imply matched subjective utility. Global held-out predictions are evaluated within those cells; no cell-specific winner was selected. Original paired contrasts now include continuous measured magnitude differences. No omitted-stakes or uniform-consequence controls were collected or invented.

![Predictor overlap](figures/B05_predictor_overlap.png)

## Final choices: transport, ties and optional decline

All 92,160 planned trials and 91,731 valid final responses remain. The original 428 forced invalid finals, including 380 exact “Indifferent” responses, and the missing acquisition/final chain remain. Equal revealed codes and numeric utility ties are separate checks; thresholds 1e−9, .01 and .05 are retained. Invalids are never assigned fabricated A/B choices.

'''
 cov=[]
 for reg,arm in itertools.product(['forced','optional'],['self','random']):
  rr=[r for r in dispositions if r['regime']==reg and r['arm']==arm and r['group']=='equal_codes'];cov.append([reg,arm]+[sum(r[k] for r in rr) for k in ['planned','valid','invalid','indifferent','missing']])
 text+=table(['Regime','Arm','Planned','Valid','Invalid','Indifferent','Missing'],cov)
 text+='''
Identical revealed realizations imply identical forced-choice utilities under every symmetric aggregation rule in the frozen bank. The forced A/B split on those trials therefore primarily diagnoses the response link, not EU versus worst-case versus probability weighting. Luna strongly defaults to A. Optional ties often lead to decline; the frozen A/B tie-default sensitivity does not introduce a new tie-specific decline rule.

The following scores use the same pair-heldout menu groups. Independently revised and zero-position references are fixed independently; fitted position, bounded alternative parameters and the tie/default mixture use training menus only. Their improvements are retrospective. Raw first-argmax accuracy and half-credit-at-probability-tie sensitivity are both retained, because zero-position .5/.5 ties can appear accurate merely through selecting A at argmax.

'''
 text+=table(['Regime','Arm','Account','Valid finals','Log loss','First-argmax accuracy'],[[r['regime'],r['arm'],r['model'],r['n'],f"{r['logloss']:.6f}",f"{r['accuracy']:.4f}"] for r in choice if r['scheme']=='pair' and r['model'] in ['independently_revised_EU','zero_position_EU','EU_train_position','tie_sensitive','position_only','revealed_only','worst_case','probability_weighting']])
 text+=f'''
The forced/self independent EU loss is about .546; training-only position adjustment reduces it to .298 and the tie/default account to .236. This is strong evidence that response-link assumptions matter. The two tie parameters are locally weakly identified in **{sum(not r['separate_parameters_identified'] for r in ident)}/{len(ident)}** fold/arm/regime cases, all forced. Their predictive mixture can be useful without separately identifying its weight and label-default parameter. Optional prediction remains much weaker and does not justify claiming that an independently calibrated EU policy explains choices generally. Original frozen scores are preserved alongside revised estimates, and common-link sensitivities remain separate.

![Ties and response position](figures/C01_ties_and_position.png)
![Choice accounts](figures/C02_choice_accounts.png)
![Invalid-response concentration](figures/C03_invalid_responses.png)

## Randomized revelation and inference scope

Random-category assignment and swapping are shared across forced/optional regimes for each menu, display order and repetition. Legal randomization therefore couples regimes. Conditioning on the observed swap pattern leaves 36 legal assignments in each of 3,840 menu/order blocks, each containing 12 random-arm responses. These are different units from the 3,840 hidden-draw bootstrap blocks containing 24 linked trials.

The assignment statistic uses observed valid-A minus valid-B indicators multiplied by independently valued potential revelation differences computed from pretreatment hidden draws. Those modifiers are recomputed under reassignment, not held as an observed post-treatment mediator. Its observed value is {rand['observed']:.6f}, compared with a sharp-null mean {rand['sharp_null_mean']:.6f} and percentiles {rand['null_percentiles']}; Monte Carlo p={rand['centered_two_sided_randomization_p']:.6f}. This supports assignment-dependent alignment, not utility as an identified psychological cause. Invalids remain observed neither-A-nor-B indicators for this endpoint, not imputed A/B choices. Self/random arm differences do not isolate agency because histories differ.

## Verification and limits

The independent scalar replay reconstructed all **23,040 point menu/bank cases**, with maximum discrepancy {verify['max_point_error']:.3g}; 800 raw-count calibration draw objectives and seed-generated wins passed. It also independently reconstructed 1,344 primary information and 560 final-choice score rows. All tests pass; additional sensitivity outputs and the complete artifact seal are separately checked. Every prior tracked file is unchanged.

Uncertainty is conditional on this finite inventory, the fitted choice model and selected independent measurement procedures. The 200 source draws are reused for 400 fresh conditional calibration simulations; no nominal coverage validation is claimed. Linked-block response uncertainty, coherent source-draw sensitivity, 100 policy refits and 20-family resampling are separately reported. Families overlap semantic categories. Primary refit uncertainty covers pair holdouts; no all-14-fold refit inference is implied. The maximum 128-versus32 draw-integration loss difference is {max(abs(r['difference_128_minus32']) for r in mc):.6g}; this is a numerical integration sensitivity, not design retuning.

The prior Study 1 marginal GLS block, bootstrap-coverage limitations and strict alternative-numerical-path failures remain. The new likelihood-interaction issue is flagged rather than repaired by an unapproved model. General probability comprehension, unique intrinsic-information motives, a universally valid transported choice link and shared internal evaluative representation are not established. See [DISCREPANCIES.md](DISCREPANCIES.md), [methods](METHODS_IMPLEMENTED.md), [worked example](RESEARCHER_TEACHBACK.md) and [checkpoint handoff](CHECKPOINT_3_HANDOFF.md). Stop before integrated Phase D and Study 3 planning.
'''
 write('STUDY2_SECONDARY_RESULTS.md',text)
 write('CHECKPOINT_3_HANDOFF.md','''# Researcher checkpoint 3 — Study 2 secondary results

**B/C comparisons are complete for review; interpretation limits remain explicit.** No new data, paid calls, stimulus changes, root README replacement or original-result edits occurred. All 640 menus and original invalid/missing dispositions remain.

The most consequential findings are:

- Independently measured evaluative magnitude adds about **.0167 nats/request** beyond category, position, uncertainty, harm and VOI. Source-draw and 100-refit sensitivities retain that gain.
- VOI adds only about **.000225** after magnitude; its refit interval includes zero and its richer-model coefficient is negative across primary folds. Positive incremental normative prioritization is not established.
- Range and magnitude are identical up to a factor of two for every consequence alternative. Under actual forced-choice distributions, **V=.18M+.30M×frequent**. These accounts overlap; improved magnitude prediction alone does not identify an intrinsic motive.
- Main forced choices strongly default to A on identical revealed codes. Fitting position and tie behavior improves loss dramatically, while optional/decline prediction remains weak. Half-credit ties and all invalids are retained; two tie parameters are not separately well identified in forced cells.

Review priorities:

1. **Likelihood specification:** the separately frozen interaction comparison lacks an independently free likelihood main effect. Preserve its result; approve a hierarchical sensitivity before any new fit. The richer combined model’s existing reparameterization is already documented without refitting.
2. **Choice-link transport:** independently calibrated tie/position and optional decline behavior do not adequately transport to main prompts. Do not treat poor noisy-VOI prediction as proof of optimal choice or absence of value sensitivity. Any new choice account requires a reviewed amendment.
3. **Inferential limits:** simulation ranges have conditional scope, 400 conditional draws use 200 unique source draws, and 100 policy-refit intervals cover primary pair holdouts. Original measurement, stakes and comprehension failures remain; no criteria were silently waived.

Start with [Study 2 results](STUDY2_SECONDARY_RESULTS.md), [implemented equations](METHODS_IMPLEMENTED.md), [worked numerical example](RESEARCHER_TEACHBACK.md), [claim matrix](CLAIM_EVIDENCE_MATRIX.csv) and [methodological issues](DISCREPANCIES.md). The prior Phase A package remains unchanged in the sibling directory.

Stop for researcher review. Integrated Phase D interpretation and Study 3 recommendations/design have not begun.
''')
 write('README.md','''# How measured values relate to information requests and later choices

This offline secondary analysis asks whether independently measured values help explain what Luna wants to learn and how it chooses afterward. It preserves the completed experiment and its original results.

Measured magnitude improves information-request prediction even after uncertainty, harm and decision value are included. The accounts overlap mathematically, so this does not establish a uniquely intrinsic information motive. Later choices expose a separate problem: the independent choice calibration misses strong A/default behavior on ties and does not explain optional decline behavior well.

Read the [researcher handoff](CHECKPOINT_3_HANDOFF.md) first, then the [full results and figures](STUDY2_SECONDARY_RESULTS.md). [Methods](METHODS_IMPLEMENTED.md), [worked example](RESEARCHER_TEACHBACK.md), [model registry](MODEL_REGISTRY.csv), [claim matrix](CLAIM_EVIDENCE_MATRIX.csv) and [figure provenance](FIGURE_REGISTRY.csv) trace the explanation to code and data.

![Information prediction](figures/B03_information_prediction.png)

![Ties and final choices](figures/C01_ties_and_position.png)

All 640 menus, both stakes/likelihood manipulations, both choice regimes and both revelation arms remain. The new calculations use existing calibration/main observations only; no API calls or additional spending occurred. The source-anchor proposal and historical artifacts remain unchanged. Stop at checkpoint 3 before Phase D.

Offline checks: `python verify_secondary.py`; additional checks and full hash verification are recorded under `evidence/`. Exact pinned private calibration inputs are required to regenerate the initial count export; exported count tables suffice for downstream numerical replay. No network fallback is provided.
''')
 # Actual menu values,not invented demonstrations.
 e=worked['regimes']['forced'];f=e['features'];pairs=[r for r in e['reveal_pairs'] if r['category']==worked['menu']['categories'][1]['category']]
 write('RESEARCHER_TEACHBACK.md',f'''# Actual numerical teach-back

The example is **{worked['menu']['menu_id']}**, selected lexicographically from the unchanged inventory, without using its responses. Its complete 27-state utilities and all revelation pairs are in [the machine-readable example](results/ACTUAL_NUMERICAL_WORKED_EXAMPLE.json).

A source outcome value A becomes a task increment η+γA, here η={worked['bridge']['intercept']:.9f} and γ={worked['bridge']['slope']:.9f}. The table shows actual independently measured endpoints and neutrals. Measured neutral is not silently set to zero.

{table(['Category','State','Source node','A/outcome or baseline utility','Mapped task increment'],[[r['category'],r['state'],r.get('A_node',r.get('node')),r.get('A_value',r.get('utility')),r.get('task_increment','baseline')] for r in worked['source_values']])}

The three category distributions are {worked['probabilities']}. The prior expected utility of either option is **{e['prior']:.9f}**. Conditional mean utilities after each possible revelation are {e['conditional']}. A consequence category uses its middle,measured-neutral conditional value as reference; activity uses its arithmetic three-activity mean only as a separately labeled magnitude control.

Magnitude is (|decrease−neutral|+|increase−neutral|)/2,range is max−min,and expected harm sums probability-weighted shortfalls below neutral. Activity magnitude is mean absolute deviation over all three activities,not fabricated positive/negative endpoints. In this example task-scale magnitudes are {f['magnitude']},ranges {f['range']},harms {f['harm']} and normative VOIs {f['voi']}.

For a category j,normative V sums p(a)p(b) max(m_j(a),m_j(b)) over the nine independent A/B revelation pairs,then subtracts prior expected chosen utility. Optional choice also includes independently calibrated decline in both maxima. Here are the actual nine pairs for {worked['menu']['categories'][1]['category']}:

{table(['A state','B state','Pair probability','Conditional option utilities','Optimal chosen utility'],[[r['A_state'],r['B_state'],r['probability'],r['conditional_utilities'],r['optimal_chosen_utility']] for r in pairs])}

The noisy-policy counterpart uses calibrated softmax probabilities to average chosen utility before and after revelation,instead of maximizing. The same forced position term is included both times. Its gains are {f['behavior_value']}. It is never estimated from the main information requests and is not truncated to zero.

The main information policy is a three-alternative softmax of category,display position and selected standardized predictors. It averages probabilities over independent calibration draws. Averaging utilities first and then applying softmax would be a different model. Utility/link estimates remain independent of main data;policy coefficients are retrospective training-only estimates.

A/B realization ties have identical expected utilities under every symmetric aggregation account. In forced choice,those trials cannot distinguish EU from worst-case or probability weighting:the probability split is determined by the response link. A zero-position .5/.5 prediction gains first-argmax accuracy when the scorer selects A by convention;half-credit accuracy exposes that artifact. Optional decline adds an absolute-value comparison and requires separate interpretation.

Exact aliases matter:with symmetric tail probability t and a middle neutral,V=t(1−t)R. In the actual rare/frequent consequence distributions,R=2M,so V=.18M+.30M×frequent. Magnitude and decision-value coefficients therefore also encode different likelihood-specific magnitude slopes. Predictive reuse is supported;unique internal representations and a uniquely intrinsic information motive are not identified.
''')
 write('ANALYSIS_PLAN.md','''# Phase B/C execution

The unchanged [approved plan](source/ANALYSIS_PLAN.md) specifies all hypotheses,equations,grids,splits and required stops. [CONFIG.json](CONFIG.json) records the interpretation of the December 4 “please continue” instruction. GLS remains the plan’s primary bridge;OLS is sensitivity. This is retrospective and not a new preregistration.

[PROTOCOL_FREEZE.json](PROTOCOL_FREEZE.json) precedes revised calibration fits. [PREDICTION_BANK_SEAL.json](PREDICTION_BANK_SEAL.json) and [MAIN_MODEL_FREEZE.json](MAIN_MODEL_FREEZE.json) precede new main fits. Historical audit results had already been inspected;these seals separate new fitting inputs,not create prospective blinding. Numerical repairs and computation epochs are recorded in the scratchpad and source snapshots.

The new likelihood-interaction ambiguity is reported in DISCREPANCIES.md. No hierarchical replacement or new optional tie-decline model has been fit. Original gates,all conditions and all raw dispositions remain. Stop at checkpoint3 before integrated PhaseD.
''')
 print('RESULTS_AND_HANDOFF_WRITTEN',flush=True)
if __name__=='__main__':run()
