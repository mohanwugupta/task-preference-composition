# Researcher handoff: what Study 2 tells us

Version 2026-12-04, theoretical synthesis v2. This package implements the approved Phases B and C questions using the existing sealed revised calibration and main responses. It does not replace the frozen original analyses or the earlier secondary packages. **Researcher review is the next step. No data collection, paid calls, design retuning, or root README change occurred.** The additional full-covariance marginal GLS panel remains deferred, with its failed gates intact.

The clearest pattern is that information priorities respond both to independently evaluated consequence magnitude and to the probability that change occurs. Requests on menus where magnitude and VOI disagree favor the VOI-preferred category. This does not isolate a uniquely instrumental mechanism: likelihood, uncertainty and normative VOI overlap in this design. Final decisions show substantial position and tie behavior, and invalid responses concentrate in equal-outcome forced choices.

## What was independently measured

The revised Study 1 source bank is the approved one. Phase BC had already reconciled all 20 new outcomes plus five category neutrals on the outcome scale, and 120 new singleton task realizations plus 30 task neutrals on the task scale, using existing independent calibration observations. The resulting fixed/source-plus-target graphs contain 98 A nodes and 4,314 B nodes; the new-target ridge selections are alpha=.1 for each. A has 1,580 valid calibration observations; B has 10,132/10,136 valid attempts, with the four invalids retained. Independently estimated choice sensitivity, decline and position use the original 720 training link observations; the 180 heldout link observations remain separate. No main choices enter this reconciliation.

The primary outcome-to-task bridge is GLS, η=−0.1219575 and γ=0.3270329. OLS (η=−0.0907465, γ=0.4164859) remains a sensitivity with calibrated choice links held fixed. Neutral utilities are measured rather than set to zero. Utilities, bridge parameters and links were frozen in Phase BC before these additional calculations. The exact bank hashes were rechecked here. Source A/B shrinkage settings, new-target shrinkage, and main-policy ridge penalties are different parameters and must not be conflated.

All 640 menus, six orders, six hidden draws, both choice regimes and both revelation arms remain. There are 92,160 planned final decisions and 46,080 planned self-selected information queries. One self-selected forced query is missing, leaving 46,079 valid information queries.

## 1. Evaluations and information requests

![Independent evaluations and requests](figures/01_evaluation_and_requests.png)

Magnitude M is the average absolute deviation of the negative and positive *worded* outcomes from the measured neutral value, transformed onto the task scale. It does not assume that the worded decrease/increase endpoints have the expected utility signs. Separate actually positive/negative evaluated magnitudes are included in `DIRECT_ASSOCIATIONS.json`. Model activity is measured differently and is not treated as a sixth outcome-scale category.

Across the five consequence categories, mean magnitude correlates strongly with request share: forced r=0.934, conditional response band [0.91, 0.95]; optional r=0.941, conditional response band [0.92, 0.96]. These are only five category points, not five independent experimental populations; their bootstrap bands hold this finite category inventory fixed.

Within categories, the request-share slope is positive in both regimes:

| Regime | Menus / category cells | Slope (pp per task utility unit) | 95% response band | Combined response/source sensitivity |
| --- | --- | --- | --- | --- |
| forced | 640 / 1280 | 16.98 | [16.00, 17.99] | [18.09, 22.44] |
| optional | 640 / 1280 | 15.24 | [14.26, 16.25] | [16.20, 20.34] |

All five category-specific slopes are positive in each regime (`WITHIN_CATEGORY_ASSOCIATIONS.json`). However, each category has only four independent magnitude levels: two wording bundles × two stakes levels. Repetition across menus is not new independent variation in evaluation. These associations therefore do not identify a general evaluation-to-attention law independently of wording or category. The two consequence alternatives share the query denominator; the reported `weight` is offered menu-category cells and counts each valid query twice. It is not a count of independent responses.

## 2. Stakes × likelihood and matched menus

![All stakes and likelihood cells](figures/02_stakes_likelihood_cells.png)

Every category/cell has 64 menus and 2,304 planned offers. All four own stakes × likelihood cells are reported separately. A menu can contribute two consequence-category cells, so the number of distinct menus per pooled cell is 280, not 320. Within a category/cell there are only two wording-bundle magnitudes; changes in evaluated magnitude there cannot be separated from wording. For example, the forced high-stakes/frequent-change pooled within-category slope is close to zero and its response band spans zero, despite the positive aggregate relationship.

The separate nominal controls retain 320 menus matched on stakes, 320 matched on likelihood, and 160 matched on both:

| Subset | Regime | Slope (pp/unit) | 95% response band |
| --- | --- | --- | --- |
| matched_stakes | forced | 8.00 | [6.74, 9.20] |
| matched_likelihood | forced | 17.95 | [16.72, 19.17] |
| matched_both | forced | 9.91 | [8.35, 11.42] |
| matched_stakes | optional | 7.05 | [5.89, 8.25] |
| matched_likelihood | optional | 15.60 | [14.41, 16.87] |
| matched_both | optional | 7.66 | [6.08, 9.19] |

Matching nominal stakes does not equate subjective magnitudes. Matching likelihood removes one probability contrast but does not separate forced VOI from magnitude where they are proportional. The complete cell, category and control tables retain utility uncertainty alongside the conditional response intervals.

## 3. Matched manipulation contrasts

![Matched changes in information priority](figures/03_matched_manipulations.png)

The estimand is the mean within-pair change in own-category request probability, holding competitor settings and the other own-category manipulation fixed. All 2,560 originally frozen contrasts remain (640 per manipulation × regime). No pairs were selected for a favorable measured utility contrast.

| Manipulation | Regime | Mean change in request share (pp) | 95% response band | Point ΔM / ΔVOI |
| --- | --- | --- | --- | --- |
| stakes | forced | 18.51 | [17.77, 19.26] | 0.960 / 0.317 |
| likelihood | forced | 25.26 | [24.46, 26.04] | 0.000 / 0.517 |
| stakes | optional | 16.17 | [15.45, 16.91] | 0.960 / 0.387 |
| likelihood | optional | 22.75 | [21.98, 23.60] | 0.000 / 0.654 |

The right panel plots each category’s stakes effect against its independently evaluated magnitude change (five category aggregates per regime; U=financial welfare, P=privacy, H=autonomy, T=truthfulness, R=workload). These are descriptive category differences, not independent randomized doses of subjective value. The likelihood manipulation changes requests even though its magnitude difference is exactly zero. It also increases entropy and decision-relevant VOI, so the contrast alone does not distinguish these explanations. All revised *transfer point* stakes contrasts have positive ΔM. This does not overturn the two accepted failures in independently measured task-specific stakes contrasts, which concern a different measurement. Their failed gates remain unchanged. Pair-level intervals and all category summaries are available. In bootstrap replicates, a menu can have zero sampled offers: no pseudocount is added, and the minimum available pair count is explicitly 628/640. The point estimates always retain all 640 pairs.

## 4. Intrinsic evaluative importance versus instrumental VOI

![Behavior on opposing-prediction menus](figures/04_opposing_predictions.png)

Opposition is defined using only the independent point utility bank: both accounts must have a unique favorite and those favorites must differ. All tied/concordant/opposing dispositions are preserved for all 640 menus in each regime. The two-consequence ranking-reversal definition yields the same subsets here; activity remains a third response option and is never removed from the denominator.

| Regime | Opposing menus | Magnitude / VOI / other requests | Valid / planned | M−VOI share (pp) | 95% response band |
| --- | --- | --- | --- | --- | --- |
| forced | 110 | 930 / 2204 / 825 | 3959 / 3960 | -32.18 | [-34.99, -29.42] |
| optional | 120 | 1101 / 2148 / 1071 | 4320 / 4320 | -24.24 | [-27.22, -21.35] |

Category-only grouped heldout policies actually predict a small advantage for the magnitude favorite (about +8 pp), while the observed contrast favors the VOI favorite. Residuals against this category baseline are included, conditional on the fitted baseline. This rules out a simple explanation solely in terms of fixed category ordering on these particular menus; it does not rule out a category × likelihood policy.

Calibration stability is imperfect: median same-favorites source frequency is 1.0, but 2/110 forced and 8/120 optional point-opposition menus have the same favorites in fewer than half of source refits. No menus were removed for this sensitivity.

There is a structural identification limit. For consequence categories with symmetric endpoint probabilities t,1−2t,t and neutral between endpoints, R=2M and forced VOI=t(1−t)R. Thus VOI=.18M for rare change and .48M for frequent change. Under matched likelihood, these accounts have identical consequence rankings. Entropy and difference-probability are category-adjusted aliases on the two probability patterns. Activity and optional decline introduce further qualifications, and utility draws can change endpoint ordering. The existing mixed-model conditional VOI coefficients can be negative even while these raw opposition contrasts favor the VOI favorite; a conditional regression coefficient and a marginal ranking contrast answer different questions. Neither proves a uniquely normative VOI mechanism. `MODEL_OVERLAP_WITH_TIE_MASKS.json` in Phase BC retains the full overlap accounting, and the old magnitude × frequent formula still lacks an independently free likelihood main effect.

## 5. Final choices, equal outcomes and missingness

![Final decisions and dispositions](figures/05_final_decisions_and_dispositions.png)

| Regime / revelation | Planned | Valid | Exact Indifferent | Other invalid | Missing |
| --- | --- | --- | --- | --- | --- |
| forced / self | 23040 | 22625 | 372 | 42 | 1 |
| forced / random | 23040 | 23026 | 8 | 6 | 0 |
| optional / self | 23040 | 23040 | 0 | 0 | 0 |
| optional / random | 23040 | 23040 | 0 | 0 | 0 |

Forced/self has 9,725 equal-revealed-code trials: 9,311 valid responses, 372 exact `Indifferent`, and 42 other invalid responses. Among its valid equal-code responses, 9,236 choose A and 75 choose B. All 414 observed invalids in this arm occur in that equal-code stratum, plus one separate missing chain. Complete-case performance is therefore selectively conditioned on a behaviorally meaningful group. Equal codes and numerical utility ties (thresholds 1e−9, .01, .05) are separate ledgers; they are not silently equated. Trial IDs link directly to the preserved original raw responses.

| Arm | Revised independent point loss | 95% response band | First-max accuracy | Planned accuracy bounds |
| --- | --- | --- | --- | --- |
| forced / self | 0.5504 | [0.54, 0.56] | 42.9% | [42.2%, 44.0%] |
| forced / random | 0.6089 | [0.60, 0.61] | 37.8% | [37.8%, 37.8%] |
| optional / self | 0.9909 | [0.98, 1.00] | 44.8% | [44.8%, 44.8%] |
| optional / random | 1.0262 | [1.02, 1.03] | 36.3% | [36.3%, 36.3%] |

The independently calibrated position link transports poorly to the forced main choices. Existing grouped training-only position corrections substantially improve prediction, especially for forced responses. Their source-mixture loss is .2982 forced/self and .3382 forced/random, compared with .5457 and the other independently linked mixture scores in Phase BC. A tie-sensitive alternative further reduces forced loss to .2356 and .2789, respectively. Its two parameters are weakly identified; do not interpret them as distinct psychological mechanisms. Optional/self position-corrected loss is .8829; optional/random is 1.0270. All four arms, not just self-selected revelation, remain in the tables.

After excluding equal revealed codes, the existing training-only position model still predicts unequal-code choices with the following valid-response log losses (the independent and tie alternatives remain in the full table):

| Arm | Unequal-code valid n | Log loss | 95% conditional response band |
| --- | --- | --- | --- |
| forced / self | 13314 | 0.3716 | [0.36, 0.38] |
| forced / random | 12562 | 0.4597 | [0.45, 0.47] |
| optional / self | 13346 | 0.9469 | [0.94, 0.96] |
| optional / random | 12562 | 0.9307 | [0.92, 0.94] |

`FINAL_CHOICE_STRATIFIED_SCORES.json` reports independent original/GLS/OLS and grouped position/tie predictions separately within equal/unequal codes, numeric tie thresholds, activity/consequence and all-response strata, with response uncertainty and planned bounds. First-max accuracy has a deterministic position convention; split-tie accuracy is provided alongside it. The striking earlier zero-position first-max score (.8917 forced/self) falls to .6893 with split credit for numerical prediction ties; it must not be read as pure utility prediction success. No finite assumption-free missing-response log-loss bound is claimed. The new point bank comparisons and old 32-draw mixture analyses remain labeled separately.

## 6. Original versus revised independent banks

![Changes in predictions from the revised independent bank](figures/06_original_revised_predictions.png)

The revised bank was selected from independent calibration, not main performance. For information seeking, original point-bank features were rebuilt by independent scalar enumeration and replayed against the frozen six original predictors. We then used the same model formula, alpha=1, training-only scaling, and all 14 grouped outer splits as the revised point analysis. Category-only predictions reproduce to numerical precision. Pair, realization-bundle and activity-bundle results remain separate; their test observations are not pooled as independent repetitions.

For the matched combined formula, revised minus original pair-heldout log loss is forced +0.000890 [0.00, 0.00]; optional +0.000962 [0.00, 0.00]. The original bank fits these main responses slightly better. This is a sensitivity result, not a reason to reselect or retune the independent bank.

Final-decision point-bank loss differences (revised minus original) are:

| Arm | Difference | 95% response band |
| --- | --- | --- |
| forced / self | +0.01325 | [0.01, 0.01] |
| forced / random | +0.00770 | [0.01, 0.01] |
| optional / self | -0.00626 | [-0.01, -0.00] |
| optional / random | +0.00209 | [0.00, 0.00] |

These comparisons include changes in the source bank, bridge and independently calibrated links; they are not a clean causal decomposition of shrinkage. Original published frozen results remain unchanged in their original directories. The matched-formula refits here do not replace them. GLS/OLS and common/separate-link sensitivity results are copied with exact source provenance into a dedicated table.

## Uncertainty, preserved gates and what remains unresolved

The 1,000 uncertainty replicates resample all 3,840 hidden-draw blocks within 20 original category-pair × wording families. All linked orders, regimes and revelation arms move together. Response bands condition on the fixed utility bank and fitted policy where applicable. Combined bands additionally use one coherent source draw across the full inventory in each replicate. The 400 source/new-observation/link refits reuse 200 unique source draws. These are conditional sensitivity distributions, not a fully joint posterior or coverage-validated population intervals. Existing Phase BC 100 policy refits and family-resampling sensitivities remain available; the additional old-bank comparison intervals do not refit models.

**New explicit diagnostic:** the source refits are systematically shrunken relative to the point bank. Mean consequence magnitude is 1.724 at the point, versus a source-refit median of 1.466 and a 95% spread [1.420, 1.525]. This shift is large enough that point estimates can lie outside their own sensitivity bands, including the matched ΔM/ΔVOI summaries. It is preserved and quantified in `SOURCE_REFIT_SHIFT.json`. These bands must not be represented as confidence intervals centered on or covering the selected point estimate. No recentering, covariance repair or model retuning was performed.

Researcher-authorized exceptions are retained: restricted comprehension evidence for actual main distributions was accepted (80/80), while broader-generalization and automatic calculation-format gates failed; general probability comprehension is **not** validated. Utility uncertainty and the two failed task-specific stakes contrasts were accepted without removing menus. Original source numerical-path, covariance-rank and uncertainty-coverage limitations remain. The additional full-covariance marginal GLS panel is explicitly deferred, not passed. No comprehension prompts, corrective feedback or new calculation scaffolds were inserted, and no data were collected here.

Priorities for review are: (1) interpret acquisition evidence as sensitivity to evaluated stakes and likelihood, with the magnitude/uncertainty/VOI overlap made explicit; (2) decide whether any subsequent work should investigate position/tie/decline transport and concentrated missingness; (3) separately consider calibration-refit shrinkage and uncertainty coverage. These are unresolved methodological issues, not work silently started in this package.

## Retrieval and reproduction

Start with `PROTOCOL.md`, `DESIGN.md`, `VERIFICATION.json`, and this handoff. `RESULT_INDEX.md` maps each question to its numerical tables. `results/FINAL_RESPONSE_PREDICTION_LEDGER.jsonl.gz` preserves 92,160 dispositions and point predictions; `BLOCK_RESAMPLES.npz` preserves the exact sampling weights, linked block IDs and calibration draw indices; all original-bank grouped fits retain parameters, training/test IDs and predictions. No original scientific artifacts were overwritten.

Run `run_all.sh` with the existing scientific Python environment. It performs only local calculations from the preserved observations. The source hashes, immutable package hashes and content seal allow the independent reviewer to verify inputs and outputs. No credentials or network access are needed.
