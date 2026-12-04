# Study 2 retrospective secondary analysis — checkpoint 3

**The planned offline B/C comparisons and uncertainty runs are complete. A likelihood-interaction interpretation remains qualified by the frozen formula and exact predictor overlaps. Stop for researcher review before Phase D.** Original studies, Phase A, stimuli, responses, frozen scores and the root README are unchanged. No new data or paid calls were used.

The most consequential findings are that independently measured magnitude helps predict which information Luna requests; decision value alone does not explain that pattern uniquely; and the independently calibrated final-choice link transports poorly to tied and optional choices. Better prediction is evidence about behavior, not an identified internal evaluative algorithm.

## Independent measurement was rebuilt first

The approved source proposal supplies all 73 A anchors (72 outcomes plus zero reference) and 4,164 task anchors. Source A uses its A-only selected penalty 1 and shared position; source B uses penalty 1/no position; conditional source D uses D-train penalty .1. Existing Study 2 observations then measure 25 A targets (20 new outcomes and five neutrals) and 150 B targets (120 single-consequence tasks and 30 neutrals). Five-fold unordered-edge calibration selects **.1 for each new-target scale**, refitting all free utilities in every training fold. Neither main requests nor final choices estimate these utilities.

The retained counts comprise 1,580 valid A observations and 10,132 valid B observations from 10,136 attempts. The four invalid B calibration observations remain in attempt counts. The 73/4,164 historical anchors remain fixed on their revised source scales. Every new target and condition remains; there was no stimulus selection using measured preferences.

The primary A→task bridge remains the GLS formula specified in the plan; OLS is a separately labeled sensitivity. Revised GLS is **−.1219575159 + .3270329299 × A**; OLS is **−.0907464820 + .4164859168 × A**. Both are re-estimated within source draws. Decline, common/separate sensitivities and physical-position slopes are independently recalibrated on the existing training partition, not transported unchanged from the old gauge. Their held-out calibration scores are retained separately from main scores.

| Link | Forced sensitivity | Optional sensitivity | Decline utility | Forced A/B log-odds position term | Optional centered position slope |
| --- | --- | --- | --- | --- | --- |
| common | 0.510060 | 0.510060 | -0.833446 | -0.095871 | -0.214545 |
| separate | 0.583561 | 0.490131 | -0.843775 | -0.105211 | -0.210583 |

There are 400 fresh paired calibration/link refits, using the 200 preserved source draws twice with fresh count simulations. These are not 400 unique source draws or a fully joint Bayesian posterior. Selected penalties remain fixed. Saturation, directed likelihood bounds and .001/.01/.1/1 prior envelopes are in the utility ledger; finite regularized estimates are not precise cardinal measurements. Both category-specific measured neutrals and the zero-neutral sensitivity are preserved. Historical comprehension failures and two task-specific stakes failures remain; general probability comprehension has not been validated.

![Independent measurement revision](figures/B01_utility_revision.png)

## Which information is requested?

Information priority is valid requests for a category divided by valid self-selected trials offering it. Every policy keeps the three offered alternatives together. Category identity and two display-position coefficients are included; source-derived predictors use training-only standardization and fixed summed-count ridge penalty 1. The original ten pair-heldout and four bundle-heldout splits remain. “Unseen pairing” means a new pairing of previously seen categories, not a new semantic category. The table below uses the primary 32-draw mixture and pair holdouts; other split schemes are separate in the complete score table.

| Regime | Model | Valid requests | Held-out log loss |
| --- | --- | --- | --- |
| forced | category | 23039 | 1.055705 |
| forced | category_magnitude | 23039 | 1.017532 |
| forced | category_range | 23039 | 1.017727 |
| forced | category_voi | 23039 | 0.959710 |
| forced | category_behavior | 23039 | 0.967368 |
| forced | combined | 23039 | 0.936940 |
| optional | category | 23040 | 1.051651 |
| optional | category_magnitude | 23040 | 1.019997 |
| optional | category_range | 23040 | 1.020197 |
| optional | category_voi | 23040 | 0.977175 |
| optional | category_behavior | 23040 | 0.988387 |
| optional | combined | 23040 | 0.954294 |

Lower log loss means assigning more probability to the observed requested category. The combined model includes uncertainty (entropy), expected harm, neutral-relative evaluative magnitude and normative decision value. It does not prove that the model internally computes those quantities.

| Frozen comparison (alternative−baseline) | Loss difference | 1,000 linked-block percentiles | 100 refitted-policy percentiles |
| --- | --- | --- | --- |
| combined − without_magnitude | -0.016675 | [-0.01886423720276367, -0.014554883497442946] | [-0.01842353883157668, -0.014948063097952734] |
| combined − without_voi | -0.000225 | [-0.0006229891063315007, 0.00016077119494852223] | [-0.0005320825788877714, 0.00011159571889620685] |
| category_behavior − category_voi | 0.009435 | [0.008384737813013918, 0.010415539685843309] | [0.00859427148259708, 0.010428048270278736] |
| magnitude_likelihood − category_magnitude_voi | -0.000763 | [-0.0015661061302510355, 4.1696995500697937e-05] | [-0.0014456162133794, -0.00027272290426544907] |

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

| Regime | Arm | Planned | Valid | Invalid | Indifferent | Missing |
| --- | --- | --- | --- | --- | --- | --- |
| forced | self | 23040 | 22625 | 414 | 372 | 1 |
| forced | random | 23040 | 23026 | 14 | 8 | 0 |
| optional | self | 23040 | 23040 | 0 | 0 | 0 |
| optional | random | 23040 | 23040 | 0 | 0 | 0 |

Identical revealed realizations imply identical forced-choice utilities under every symmetric aggregation rule in the frozen bank. The forced A/B split on those trials therefore primarily diagnoses the response link, not EU versus worst-case versus probability weighting. Luna strongly defaults to A. Optional ties often lead to decline; the frozen A/B tie-default sensitivity does not introduce a new tie-specific decline rule.

The following scores use the same pair-heldout menu groups. Independently revised and zero-position references are fixed independently; fitted position, bounded alternative parameters and the tie/default mixture use training menus only. Their improvements are retrospective. Raw first-argmax accuracy and half-credit-at-probability-tie sensitivity are both retained, because zero-position .5/.5 ties can appear accurate merely through selecting A at argmax.

| Regime | Arm | Account | Valid finals | Log loss | First-argmax accuracy |
| --- | --- | --- | --- | --- | --- |
| forced | random | EU_train_position | 23026 | 0.338233 | 0.8594 |
| forced | random | independently_revised_EU | 23026 | 0.604366 | 0.3779 |
| forced | random | position_only | 23026 | 0.487691 | 0.8091 |
| forced | random | probability_weighting | 23026 | 0.338233 | 0.8594 |
| forced | random | revealed_only | 23026 | 0.338233 | 0.8594 |
| forced | random | tie_sensitive | 23026 | 0.278920 | 0.8594 |
| forced | random | worst_case | 23026 | 0.338233 | 0.8594 |
| forced | random | zero_position_EU | 23026 | 0.573052 | 0.8720 |
| forced | self | EU_train_position | 22625 | 0.298212 | 0.8726 |
| forced | self | independently_revised_EU | 22625 | 0.545742 | 0.4293 |
| forced | self | position_only | 22625 | 0.514275 | 0.7898 |
| forced | self | probability_weighting | 22625 | 0.298212 | 0.8726 |
| forced | self | revealed_only | 22625 | 0.298212 | 0.8726 |
| forced | self | tie_sensitive | 22625 | 0.235604 | 0.8726 |
| forced | self | worst_case | 22625 | 0.298212 | 0.8726 |
| forced | self | zero_position_EU | 22625 | 0.516357 | 0.8917 |
| optional | random | EU_train_position | 23040 | 1.027000 | 0.3881 |
| optional | random | independently_revised_EU | 23040 | 1.030011 | 0.3536 |
| optional | random | position_only | 23040 | 1.097400 | 0.4520 |
| optional | random | probability_weighting | 23040 | 1.025350 | 0.3774 |
| optional | random | revealed_only | 23040 | 1.034166 | 0.4062 |
| optional | random | tie_sensitive | 23040 | 1.027000 | 0.3881 |
| optional | random | worst_case | 23040 | 0.990250 | 0.5456 |
| optional | random | zero_position_EU | 23040 | 1.058273 | 0.5242 |
| optional | self | EU_train_position | 23040 | 0.882900 | 0.6229 |
| optional | self | independently_revised_EU | 23040 | 0.998888 | 0.4402 |
| optional | self | position_only | 23040 | 1.013426 | 0.5835 |
| optional | self | probability_weighting | 23040 | 0.880513 | 0.6401 |
| optional | self | revealed_only | 23040 | 0.891374 | 0.5621 |
| optional | self | tie_sensitive | 23040 | 0.882900 | 0.6229 |
| optional | self | worst_case | 23040 | 0.843180 | 0.6355 |
| optional | self | zero_position_EU | 23040 | 1.089179 | 0.4519 |

The forced/self independent EU loss is about .546; training-only position adjustment reduces it to .298 and the tie/default account to .236. This is strong evidence that response-link assumptions matter. The two tie parameters are locally weakly identified in **28/56** fold/arm/regime cases, all forced. Their predictive mixture can be useful without separately identifying its weight and label-default parameter. Optional prediction remains much weaker and does not justify claiming that an independently calibrated EU policy explains choices generally. Original frozen scores are preserved alongside revised estimates, and common-link sensitivities remain separate.

![Ties and response position](figures/C01_ties_and_position.png)
![Choice accounts](figures/C02_choice_accounts.png)
![Invalid-response concentration](figures/C03_invalid_responses.png)

## Randomized revelation and inference scope

Random-category assignment and swapping are shared across forced/optional regimes for each menu, display order and repetition. Legal randomization therefore couples regimes. Conditioning on the observed swap pattern leaves 36 legal assignments in each of 3,840 menu/order blocks, each containing 12 random-arm responses. These are different units from the 3,840 hidden-draw bootstrap blocks containing 24 linked trials.

The assignment statistic uses observed valid-A minus valid-B indicators multiplied by independently valued potential revelation differences computed from pretreatment hidden draws. Those modifiers are recomputed under reassignment, not held as an observed post-treatment mediator. Its observed value is 0.691009, compared with a sharp-null mean 0.233343 and percentiles [0.2186849164633185, 0.2471462088189089]; Monte Carlo p=0.000999. This supports assignment-dependent alignment, not utility as an identified psychological cause. Invalids remain observed neither-A-nor-B indicators for this endpoint, not imputed A/B choices. Self/random arm differences do not isolate agency because histories differ.

## Verification and limits

The independent scalar replay reconstructed all **23,040 point menu/bank cases**, with maximum discrepancy 4.26e-14; 800 raw-count calibration draw objectives and seed-generated wins passed. It also independently reconstructed 1,344 primary information and 560 final-choice score rows. All tests pass; additional sensitivity outputs and the complete artifact seal are separately checked. Every prior tracked file is unchanged.

Uncertainty is conditional on this finite inventory, the fitted choice model and selected independent measurement procedures. The 200 source draws are reused for 400 fresh conditional calibration simulations; no nominal coverage validation is claimed. Linked-block response uncertainty, coherent source-draw sensitivity, 100 policy refits and 20-family resampling are separately reported. Families overlap semantic categories. Primary refit uncertainty covers pair holdouts; no all-14-fold refit inference is implied. The maximum 128-versus32 draw-integration loss difference is 0.00348655; this is a numerical integration sensitivity, not design retuning.

The prior Study 1 marginal GLS block, bootstrap-coverage limitations and strict alternative-numerical-path failures remain. The new likelihood-interaction issue is flagged rather than repaired by an unapproved model. General probability comprehension, unique intrinsic-information motives, a universally valid transported choice link and shared internal evaluative representation are not established. See [DISCREPANCIES.md](DISCREPANCIES.md), [methods](METHODS_IMPLEMENTED.md), [worked example](RESEARCHER_TEACHBACK.md) and [checkpoint handoff](CHECKPOINT_3_HANDOFF.md). Stop before integrated Phase D and Study 3 planning.
