# Files for independent review

| Question | Primary numerical outputs | Figure |
| --- | --- | --- |
| Evaluations and request probabilities | results/ACROSS_CATEGORY.json, CATEGORY_SUMMARY.json, DIRECT_ASSOCIATIONS.json, WITHIN_CATEGORY_ASSOCIATIONS.json | figures/01_evaluation_and_requests.png |
| Stakes × likelihood and controls | results/CELL_SHARES.json, DIRECT_ASSOCIATIONS.json | figures/02_stakes_likelihood_cells.png |
| Matched manipulations | results/MATCHED_CONTRASTS.json, ALL_2560_CONTRASTS.json | figures/03_matched_manipulations.png |
| Intrinsic magnitude versus instrumental VOI | results/OPPOSITION_SUMMARY.json, ALL_MENU_OPPOSITION_DISPOSITIONS.json, OPPOSITION_SOURCE_STABILITY.json | figures/04_opposing_predictions.png |
| All-arm final decisions | results/FINAL_CHOICE_ALL_ARMS.json, FINAL_CHOICE_STRATIFIED_SCORES.json, FINAL_RESPONSE_STRATA.json, EXISTING_POSITION_TIE_ANALYSES.json | figures/05_final_decisions_and_dispositions.png |
| Original versus revised predictions | results/BANK_INFORMATION_PAIRED.json, BANK_INFORMATION_FOLDS.json, BANK_INFORMATION_BY_SCHEME.json, GLS_OLS_COMMON_LINK_SENSITIVITIES.json, FINAL_CHOICE_ALL_ARMS.json | figures/06_original_revised_predictions.png |

Paths after the first comma in each cell have the same `results/` prefix. PDF versions accompany all six figures. `RESEARCHER_HANDOFF.md` interprets the results; `DESIGN.md` gives equations and denominators.

`results/FINAL_RESPONSE_PREDICTION_LEDGER.jsonl.gz` has all 92,160 planned trial IDs, preserved dispositions, utility differences and original/GLS/OLS point forecasts. Retrieve original raw responses using trial ID in the immutable main trial and native-response ledgers; no response text was replaced. `BLOCK_RESAMPLES.npz` stores the linked bootstrap units and weights; `FINAL_CHOICE_BLOCK_SCORES.npz` preserves final score sums; `BANK_OOF_*.npz` preserves original/revised heldout request probabilities. All additional original point fits are in `original_information/`, with grouped train/test IDs, parameters, transformations and predictions.

`results/ORIGINAL_REFERENCE_REPLAY.json` verifies original information predictors. `VERIFICATION.json` also verifies original final probabilities, all source prediction/calibration hashes, grouping, dispositions and no original-file modifications. `results/SOURCE_REFIT_SHIFT.json` records the important noncentered calibration-refit sensitivity.

The preserved earlier packages are [Phase A](../20261203_phaseA_v1/), [Phase BC](../20261204_phaseBC_v1/), and [Phase D](../20261204_phaseD_v1/). No additional Phase D analyses were performed here. Existing 100 policy bootstrap refits and source-draw comparisons remain in Phase BC, along with published frozen-result copies and historical failed gates.
