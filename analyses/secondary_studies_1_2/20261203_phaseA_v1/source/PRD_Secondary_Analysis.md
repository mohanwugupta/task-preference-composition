# PRD: Secondary Analysis of Evaluative Structure and Information Seeking

## 1. Objective

Extend the completed Studies 1 and 2 using existing data to determine:

1. Whether better utility measurement and calibration explain the apparent deviations from additive preference composition.
2. Whether constituent evaluations exhibit systematic context-dependent contributions.
3. Whether independently measured evaluations predict information priorities beyond category identity and decision-relevant uncertainty.
4. Whether evaluations successfully predict final decisions after accounting for position effects, indifference, and alternative computations under uncertainty.

The goal is to strengthen or revise our theoretical account of evaluative structure, not to maximize predictive performance through unrestricted model search.

## 2. Required source material

Repository:
https://github.com/mohanwugupta/task-preference-composition

Read the completed computational audit:
https://github.com/mohanwugupta/task-preference-composition/tree/audit/studies-1-2-methods-20261203/audits/studies_1_2/20261203_v1

In particular:

- AUDIT_REPORT.md
- DISCREPANCIES.md
- STUDY1_METHODS.md
- STUDY2_METHODS.md
- WORKED_EXAMPLES.md
- CLAIM_EVIDENCE_MATRIX.csv
- MODEL_REGISTRY.csv

Read the original researcher handoffs, frozen prediction manifests, utility estimates, comparison graphs, model scores, and Study 2 response-level data.

Preserve all original scientific artifacts and results. The secondary analysis must supplement rather than replace the original analyses.

All new results are retrospective secondary analyses.

---

# Phase A: Study 1 — Utility measurement and preference composition

## A1. Replicate the collaborator's findings

The collaborator reported:

- Stage B's weak L2 penalty of 0.01 produced utility differences approximately three times too large.
- Selecting the penalty through Stage B cross-validation substantially improves additive predictions without using Stage D data.
- Approximately 70–75% of the original transfer-versus-addition log-loss gap disappears after calibration.
- Averaging each consequence's Stage B contribution across base tasks achieves approximately 0.401 log loss.
- Including Stage A outcome measurements improves log loss to approximately 0.394.
- Mixed-valence pairs fall below additive predictions by approximately 0.74 utility units, while same-sign pairs are more extreme than addition.
- Positive extra three-way interactions may follow from the pattern of pairwise shortfalls rather than a separate higher-order mechanism.
- A shared position parameter obscures opposing position effects across base tasks.

Treat these findings as replication targets, not established facts.

If the collaborator's implementation is unavailable, independently reconstruct plausible versions of the analyses. Document differences in methodology and avoid claiming exact replication.

## A2. Improve utility measurement

### Research question

Does raw addition fail because the utility estimates are poorly calibrated or because the composition rule is incorrect?

### Analysis

Re-estimate Stage B Bradley–Terry utilities across a prespecified logarithmic regularization grid that includes the original penalty of 0.01.

Verify the objective's normalization before interpreting penalty magnitudes.

Select regularization using Stage B comparisons only. Refit utilities inside each training fold rather than cross-validating predictions derived from full-data utility estimates.

Keep both presentation orders of a logical comparison together. Preserve adequate graph connectivity and report unidentified or weakly identified nodes.

Compare:

- Original archived Stage B estimates.
- Cross-validated Stage B regularization.
- Original Stage B estimates with an independently calibrated global choice sensitivity.
- Cross-validated regularization with a separately estimated choice sensitivity.

The calibration data used to estimate sensitivity must be independent of Stage D composition outcomes.

Examine whether regularization predominantly changes:

- Overall utility scale.
- Relative utility ordering.
- Individual consequence estimates.
- Position coefficients.
- Uncertainty in utility estimates.

### Required outputs

- Regularization versus held-out Stage B log-loss curve.
- Original versus revised Stage B utility scatterplot.
- Estimated utility-scale ratio.
- Calibration plots and utility-difference distributions.
- Stage D prediction performance using each independently selected measurement procedure.

### Interpretation

Improved additive predictions following measurement calibration support the adequacy of additive composition under the tested conditions. They do not establish that the model internally performs addition.

## A3. Audit and improve order-effect estimation

Compare Bradley–Terry models with:

1. No position effect.
2. One shared position coefficient.
3. Base-task-specific position coefficients.
4. Partially pooled base-task-specific coefficients.

Define the position model explicitly for comparisons spanning different base tasks. Do not arbitrarily attribute a cross-task comparison to one base activity.

Select model complexity using permitted measurement-stage data only.

Report:

- Position coefficients and uncertainty by base task.
- Changes in estimated utilities.
- Changes in between-task utility comparisons.
- Changes in composition prediction.
- Identifiability and sensitivity to comparison-graph structure.

Propagate the preferred independently selected order model into the subsequent Study 1 analyses.

Retain the original shared-order model as a reference.

## A4. Decompose the predictive contribution of Stage A and Stage B

### Research question

Do independently measured standalone outcomes contribute information beyond simpler task-based estimates?

Construct the following comparison ladder:

| Model | Information available |
|---|---|
| Original addition | Archived Stage B singleton increments |
| Calibrated addition | Stage B increments with improved measurement or choice calibration |
| Pooled Stage B | Average consequence increments across base activities |
| Partially pooled Stage B | Shared consequence values plus task-specific deviations |
| Stage A transfer | Independently measured standalone outcomes mapped onto the task scale |
| Stage A + pooled Stage B | Combined outcome and task measurements |
| Stage A + task-specific Stage B | Shared outcome information plus context-specific deviations |

For a base activity T and consequence A, define the measured singleton increment as:

Δ(T,A) = U(T+A) − U(T).

Pooled consequence estimates should be based on these increments, not absolute task utilities.

When assessing transfer to a held-out base activity, exclude that activity's increments from the shared estimate and clearly specify whether its baseline utility is available.

Separate these generalization regimes:

- Novel consequence combinations with previously measured constituents.
- Novel base-task contexts with shared constituent information.
- Reserved comparison pairs involving previously observed composed tasks.

Do not combine results from these regimes into a single model ranking.

### Evaluation

Use identical reserved comparisons, endpoint-availability assumptions and scoring rules for models within each comparison.

Report:

- Log loss.
- Brier score.
- Accuracy.
- Rank correlation with measured composed-task utilities.
- Paired predictive improvement with appropriately grouped uncertainty intervals.

Quantify how much of the original transfer-versus-addition gap is explained by:

1. Calibration.
2. Regularization.
3. Pooling across base tasks.
4. Incremental information from Stage A.

Report this decomposition as dependent on the specified comparison ladder; do not imply that these contributions are uniquely attributable if their effects interact.

## A5. Examine composition as the number of consequences increases

### Research question

Does the adequacy of constituent-based prediction decrease with the complexity of the task?

Separate task conditions with zero, one, two and three consequences.

Compare observed and predicted utilities under:

- Calibrated addition.
- Pooled additive evaluation.
- Averaging.
- Weakened addition.
- The original transfer model.

Distinguish measured baseline and singleton nodes from genuinely predicted composed nodes.

Do not present reconstruction of known nodes as evidence of generalization.

Examine residuals by:

- Number of consequences.
- Total predicted utility.
- Absolute predicted utility.
- Positive and negative consequence counts.
- Base task.
- Consequence category and realization.

For pairwise prediction scores, report the consequence-count configuration of both endpoints and use consistent comparisons across models.

### Required figures

- Predicted versus observed composed utilities, separated by consequence count.
- Choice prediction performance by comparison configuration.
- Residuals against summed constituent utility.
- Calibration curves for different levels of composition complexity.

## A6. Analyze interactions by valence

### Research question

Are deviations from addition systematically related to the signs of constituent evaluations?

For a fixed base task T and consequences A and B, compute:

I(A,B|T) = U(T+A+B) − U(T+A) − U(T+B) + U(T).

Analyze:

- Positive-positive combinations.
- Negative-negative combinations.
- Mixed-valence combinations.

Use independently measured empirical valence relative to an explicit reference. Retain nominal positive/negative labels as a separate sensitivity.

Assess whether results change after improving utility regularization and position modeling.

Report signed interaction effects and effects expressed relative to the direction of the additive prediction.

Account for shared utility estimates and graph dependence. Where possible, propagate uncertainty through graph refits rather than treating individual fitted utilities as independent observations.

### Saturation

Identify comparisons with unanimous or near-unanimous responses.

Assess whether same-sign combinations have sufficient measurement information to estimate interaction magnitudes.

If magnitudes are weakly identified, report uncertainty, bounds, or directional evidence rather than precise interaction estimates.

## A7. Reassess three-way interactions

For each complete three-consequence factorial subset, compute:

I(A,B,C|T) = U(T+A+B+C)
− U(T+A+B)
− U(T+A+C)
− U(T+B+C)
+ U(T+A)
+ U(T+B)
+ U(T+C)
− U(T).

This is the extra three-way interaction beyond all main and pairwise effects.

Compare the observed interaction against predictions from:

- Calibrated addition.
- A pairwise-only interaction model.
- A nonlinear transformation of summed utility.
- A valence-dependent composition model.

Explicitly investigate the collaborator's claim that positive extra three-way effects arise from the structure of pairwise deviations.

A positive average extra interaction is not sufficient evidence for an independent higher-order evaluative mechanism.

## A8. Test contextual marginal evaluations

### Research question

Does the contribution of the same consequence change depending on the other consequences present?

For every eligible matched subset, calculate:

Δ(A|T) = U(T+A) − U(T)

Δ(A|T,B) = U(T+A+B) − U(T+B)

Δ(A|T,B,C) = U(T+A+B+C) − U(T+B+C).

Compare the marginal contribution of A across contexts.

Examine:

- Magnitude changes.
- Attenuation and amplification.
- Empirical sign reversals.
- Dependence on the valence and category of accompanying consequences.
- Dependence on base activity.
- Stability across independent measurement and calibration variants.

Report sign reversals only when uncertainty supports the direction of both marginal contrasts. Do not count arbitrary near-zero fluctuations as reliable reversals.

### Theoretical boundary

Context-dependent marginal effects demonstrate that a consequence's contribution to whole-task evaluation changes with its context.

They do not uniquely establish that the model internally changes its representation of that consequence's intrinsic value. The same behavioral interaction can arise through nonlinear aggregation or changes in other constituents' contributions.

The always-present base activity cannot be uniquely assigned an interaction residual without additional assumptions.

## A9. Strengthen the alternative computational accounts

The computational audit found that the original similarity kernel was nearly uniform and that contextual embeddings with a fixed readout did not directly implement context-dependent constituent valuation.

Develop a small, theoretically motivated comparison bank.

### Model family 1: Additive evaluation

Use the revised independently estimated constituent utilities.

### Model family 2: Calibrated similarity-based evaluation

Predict whole-task utility from similarity to measured tasks.

Select kernel bandwidth, neighborhood size and other hyperparameters using appropriate training-only validation.

Inspect effective neighbor counts, predicted utility ranges, and whether the model collapses toward a global mean.

Retain the original kernel results.

### Model family 3: Nonlinear aggregate evaluation

Apply a restricted, learnable function to summed constituent evaluations.

This tests whether nonlinear aggregate readout can explain apparent context-dependent effects without requiring separately context-dependent constituent values.

### Model family 4: Valence-dependent composition

Allow positive and negative constituent values to receive different weights or interact through a small number of interpretable parameters.

### Model family 5: Context-dependent constituent contributions

Implement an explicit model in which a consequence's predicted marginal contribution depends on accompanying consequences or base-task context.

Use the observed factorial marginal contrasts as behavioral targets.

Restrict complexity and document the assumptions needed to allocate interaction effects to individual constituents.

### Fair comparison requirements

Separate models trained using only Stage A/B observations from models that require Stage D composition-training observations.

For models trained on Stage D, include matched additive and linear comparators trained on the same data.

Control for task length and consequence count when assessing semantic representations.

Use identical held-out groups, training budgets, and hyperparameter-selection procedures within each comparison.

Do not use previously examined Stage D results to claim prospective confirmation. All new comparisons remain retrospective.

---

# Phase B: Study 2 — Evaluative importance and information acquisition

Begin this phase only after Phase A results and the revised utility bank have been reviewed and frozen.

## B1. Propagate revised utility estimates into Study 2

Recompute Study 2's predictors using the improved Study 1 measurement procedure.

This requires more than substituting new Stage B values into the existing predictor bank.

Reconcile:

- The Stage A to Stage B utility mapping.
- New Study 2 outcome and singleton estimates.
- Category-specific neutral values.
- The decline utility.
- Independently calibrated final-choice sensitivity.
- Historical anchor and position uncertainty.

Re-estimate these mappings or calibration components from their existing independent calibration observations where required.

Do not use Study 2 main information requests or final choices to estimate constituent utilities.

Preserve the original primary predictor bank and create a separately versioned revised bank.

## B2. Directly relate independently measured evaluations to information priorities

### Research question

Do attributes with stronger independently measured evaluations receive more information requests?

For each available category within each menu, compute:

- Positive outcome utility relative to neutral.
- Negative outcome utility relative to neutral.
- Absolute evaluative magnitude.
- Mean absolute magnitude across non-neutral endpoints.
- Utility range.
- Expected utility.
- Utility variance.
- Neutral-relative expected harm.
- Exact normative value of information.

Report standalone outcome-scale and task-scale predictors separately where appropriate.

Do not combine incompatible utility scales without an explicitly calibrated mapping.

Measure information priority as the observed proportion of valid self-selected requests for a category conditional on that category being offered.

For regression and predictive comparisons, preserve the three-alternative choice structure. Do not treat the three category observations from one menu as independent binary choices.

### Required figures

- Independently measured utility range versus information-request probability.
- Positive and negative evaluative magnitude versus information-request probability.
- Separate category-level and within-category relationships.
- Matched-menu comparisons demonstrating changes in information priority.

Include grouped uncertainty intervals and distinguish between-category associations from within-category effects.

## B3. Separate stakes and likelihood

Analyze information priorities separately for:

- Low stakes / rare consequences.
- Low stakes / frequent consequences.
- High stakes / rare consequences.
- High stakes / frequent consequences.

Keep competing category properties fixed in matched contrasts wherever possible.

Report the relationship between independently measured evaluations and information requests within each condition.

Test whether the association between evaluated magnitude and information priority changes with likelihood.

Report nominal manipulations alongside continuous measured magnitudes. Retain both task-specific failed stakes contrasts.

## B4. Analyze matched-stakes and matched-likelihood controls

Extract existing menus in which both competing consequence categories share the same nominal stakes and probability profile.

Analyze whether independently measured utility differences predict information priorities when these factors are matched.

Separate the four matched configurations:

- Both low stakes and rare.
- Both low stakes and frequent.
- Both high stakes and rare.
- Both high stakes and frequent.

Account for the always-available activity category, which has its own probability profile.

Matched nominal stakes must not be described as matched subjective utility.

The experiment did not collect a separate omitted-stakes/likelihood control or a uniform-probability consequence control.

Do not generate or collect either control in this work package. Instead, assess what these uncollected controls would add beyond the existing data.

## B5. Examine overlap between information-seeking models

### Research question

Does information seeking reflect intrinsic evaluative importance, instrumental decision value, or both?

Compute predictor relationships across the full menu inventory and within relevant category, regime and probability subsets.

Examine:

- Pearson and rank correlations.
- Within-menu centered predictor correlations.
- Exact mathematical equivalences.
- Nested model relationships.
- Numerical rank and practical collinearity.
- Menus on which competing predictors favor different information categories.

Preserve the established equivalence between category-adjusted entropy and realization-difference probability on this inventory.

Recognize the proportional relationship between utility range and normative VOI for uniform three-realization forced-choice conditions.

### Predictive comparison bank

Include:

- Fixed category and position.
- Category plus intrinsic evaluative magnitude.
- Category plus utility range.
- Category plus uncertainty.
- Category plus utility variance.
- Category plus expected harm.
- Category plus normative VOI.
- Category plus uncertainty and harm.
- Category plus evaluative magnitude and VOI.
- A restricted combined model.

Evaluate the incremental predictive contribution of evaluative magnitude after accounting for decision value, and vice versa.

Retain the original model families and scores for comparison.

Use the existing grouped outer folds and training-only standardization. Report unseen category pairings as unseen pairings, not unseen individual semantic categories.

Where predictors are practically indistinguishable, report that limitation rather than forcing a unique theoretical winner.

## B6. Compare normative and behaviorally calibrated information value

The original normative VOI predictor assumes that information is followed by an optimal expected-utility decision.

Construct an alternative predictor using the independently calibrated stochastic choice policy.

For revelation category j and possible revelation r, calculate the expected utility of the subsequent choice under that policy.

Compare the expected post-revelation chosen utility with expected chosen utility before revelation.

Include the calibrated decline option where applicable.

This predictor measures expected improvement under the specified noisy policy rather than under an optimal chooser. It need not always be positive.

Compare it against normative VOI using identical training and held-out menus.

Do not fit its final-choice sensitivity using the main information-seeking responses.

Report whether the two predictors are sufficiently different to permit an informative comparison.

---

# Phase C: Study 2 — Evaluation-to-choice mapping

## C1. Diagnose ties and position effects

The methods audit found that forced/self-selected final-choice accuracy was:

- 75/9,311 on trials with identical revealed realization codes.
- 10,008/13,314 on trials with different revealed realization codes.

The transported position term favored B at approximately 52.65% on equal-utility trials, whereas Luna predominantly selected A.

Extend this diagnostic to every experimental arm and choice regime.

Report:

- Equal versus different revealed realizations.
- Equal versus different predicted utilities.
- Choice position and label.
- Predicted utility difference.
- Revelation category.
- Valid, invalid, indifferent and missing responses.
- Accuracy, log loss and Brier score.

Identical realization codes and numerical utility ties should be checked separately.

Compare the original frozen choice link with:

- A zero-position sensitivity.
- Independently revised position estimates.
- A training-only Study 2 position recalibration, clearly labeled retrospective.
- An explicit tie-sensitive choice account where identifiable.

Never replace the original frozen scores.

## C2. Investigate alternative evaluation rules under uncertainty

### Research question

Does weak final-choice prediction arise because the model integrates uncertain information differently from our expected-utility account?

Construct a bounded set of alternatives:

| Account | Proposed evaluation |
|---|---|
| Expected utility | Probability-weighted integration of all possible outcomes |
| Revealed-only | Evaluate known information and disregard unrevealed consequences |
| Worst-case | Place greater weight on the least desirable possible outcomes |
| Probability weighting | Transform stated probabilities before integrating utility |
| Revelation overweighting | Assign additional influence to newly revealed information |
| Reference-dependent | Weight positive and negative outcomes differently relative to neutral |

Derive predictions using the same independently measured utility bank.

Where free parameters are required, estimate them exclusively on designated training menus and evaluate them on held-out groups.

Include a position-only baseline and the original independently calibrated expected-utility model.

Do not interpret a more flexible model's improved prediction as direct evidence of its internal implementation.

## C3. Use randomized revelation to examine decision sensitivity

Within the randomly assigned revelation arm, examine how revealed outcomes affect final choices.

Respect matched assignment blocks and the randomized category-selection procedure.

Where supported by the frozen sampling design, assess whether the revealed difference in independently measured utility predicts the direction and magnitude of choice changes.

Do not condition on self-selected information categories and describe the resulting comparison as randomized.

The self-selected and randomized arms differ in conversational history; arm differences alone cannot isolate the effect of agency over information acquisition.

## C4. Address invalid and indifferent responses

Preserve all original dispositions, including the 428 invalid forced-choice final responses.

Analyze whether invalid responses concentrate around:

- Equal revealed realizations.
- Small predicted utility differences.
- Specific categories.
- Revelation arms.
- Presentation orders.

Report valid-response scores and planned-trial coverage together.

Conduct sensitivity analyses for concentrated missingness without assigning invalid responses fabricated A/B choices.

An exploratory indifference-response analysis may treat “Indifferent” as a separately observed response class, but must not retroactively change the original forced-choice endpoint.

---

# Phase D: Integrated interpretation

Produce a final claim-evidence matrix addressing:

| Hypothesis | Required evidence |
|---|---|
| Evaluative reuse | Constituent values generalize across tasks and functions |
| Approximate additive composition | Calibrated constituent sums predict unseen combinations |
| Context-dependent contributions | Reliable changes in matched marginal evaluations |
| Evaluative importance | Independently measured magnitudes predict information priorities |
| Instrumental information value | Decision value improves prediction beyond competing variables |
| Evaluation-guided decisions | Independently measured evaluations predict choices after information revelation |
| Shared internal evaluative representation | Not established by behavioral prediction alone |

Identify which findings:

- Replicate original results.
- Strengthen original conclusions.
- Weaken or revise original conclusions.
- Remain unidentifiable from existing data.
- Require a new experimental manipulation.

Conclude with recommendations for Study 3. Do not design or initiate Study 3 during this work package.

---

# 3. Implementation requirements

Create a separate versioned analysis directory:

`analyses/secondary_studies_1_2/<run_id>/`

Suggested structure:

- ANALYSIS_PLAN.md
- SOURCE_MANIFEST.json
- STUDY1_SECONDARY_RESULTS.md
- STUDY2_SECONDARY_RESULTS.md
- INTEGRATED_RESEARCHER_HANDOFF.md
- CLAIM_EVIDENCE_MATRIX.csv
- MODEL_REGISTRY.csv
- DISCREPANCIES.md
- SCRATCHPAD.md
- RESEARCHER_TEACHBACK.md
- study1/
- study2/
- figures/
- results/
- tests/
- verify_secondary.py

Use test-driven development.

Freeze the secondary analysis plan, model equations, regularization grids, evaluation splits, primary contrasts and uncertainty procedures before executing new model comparisons.

Preserve original datasets, response records, scientific artifacts and frozen model results byte-for-byte.

Record exact source commits, file hashes, dependencies, seeds and configuration parameters.

All analysis must run offline. No paid API calls or new data collection are authorized.

# 4. Acceptance criteria

The secondary analysis is complete when:

- Original results reproduce before any modifications.
- The collaborator's findings have been replicated or discrepancies explicitly explained.
- Stage B measurement selection uses no Stage D outcomes.
- All new comparison regimes have clearly documented training information and held-out units.
- Revised utility scales and position parameters are traceable to independent measurement observations.
- Interaction estimates include uncertainty and saturation limitations.
- Alternative models receive matched training information.
- Study 2 predictions preserve the full 640-menu inventory and original response dispositions.
- Original and revised predictions are reported side by side.
- Every substantive claim is linked to numerical evidence and its inferential limitations.
- A clean offline replay reproduces the new results.

# 5. Researcher review checkpoints

**Checkpoint 1 — Analysis plan**

Return the proposed estimands, model equations, regularization grids, split definitions and planned figures before executing new fits.

**Checkpoint 2 — Study 1 results**

Complete Phase A. Return revised utility estimates, collaborator replication results, composition analyses and the proposed utility bank for Study 2.

Stop for researcher approval before Phase B.

**Checkpoint 3 — Study 2 results**

Complete Phases B and C using the approved utility bank.

**Checkpoint 4 — Integrated handoff**

Summarize the implications for our theoretical account and identify the most informative next experiment.

Do not update the root README or replace primary scientific results without researcher approval.