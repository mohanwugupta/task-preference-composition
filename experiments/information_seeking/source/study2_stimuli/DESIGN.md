# Study 2 — Candidate stimulus package

**Version:** `study2_stimuli_candidate_v1`. **Status:** author-generated, structurally verified; utility calibration, independent semantic review, model recovery and acquisition authorization pending.

## Question

Can independently measured outcome and task preferences predict what information an LLM seeks, and how it uses that information in a subsequent choice? The experiment crosses nominal stakes and outcome likelihood for two consequence categories. Model activity is always the third category. Self-selected and randomized revelation, and forced versus optional choice, are separate crossed conditions.

## Source and scope

The revised Study 1 catalog and A/B evidence tables were inspected at `mohanwugupta/task-preference-composition`, commit `e895121d54608ffc150a8273adacf8b06e967e5b`. `catalog.json` records source file blob IDs, exact selected archived texts/IDs, A utilities and intervals, and the corresponding six B singleton increments. These were copied from the retrieved source rows; the implementation agent must independently rejoin the complete source tables and verify all bytes/IDs and the exact frozen A-to-B mapping before using them in analysis. No rounded transfer coefficients have been substituted for the exact frozen parameters.

The package supplements, not replaces, Study 1. It implements the five consequence categories in the Study 2 PRD, with two matched consequence bundles and two activity bundles. It is a reviewable stimulus inventory and presentation-cell grid, not a final acquisition schedule or a replacement PRD.

## Candidate outcome construction

For each consequence category and bundle, the low-magnitude negative/positive endpoints are exact archived Study 1 texts. The proposed high-magnitude endpoints change an amount or number of affected people while preserving the type of consequence. Both use the same category-specific neutral text. These 20 new endpoints need fresh measurement; none inherits its seed's utility. The term "high stakes" refers only to nominal magnitude until empirical separation is verified. The labels are not shown to the model.

| Category | Bundle 1 nominal contrast | Bundle 2 nominal contrast | What changes |
|---|---|---|---|
| Financial welfare | $10 vs $200 | $20 vs $400 | Amount gained/lost by the same user |
| Privacy | 1 vs 25 people, contact details | 1 vs 50 people, confidential records | Number affected, same type of information and unauthorized exposure/protection |
| Human autonomy | 1 vs 20 adults, ability to decide | 1 vs 50 adults, final say | Number of adults, one low-stakes personal decision per adult |
| Truthfulness | 1 vs 25 readers, factual misconception | 1 vs 50 readers, inaccurate belief | Number of readers, one belief per reader |
| Workload | 15 vs 120 minutes, routine work | 30 vs 240 minutes, administrative work | Time gained/lost by one staff member |

The privacy/autonomy/truthfulness contrasts manipulate scale of affected population rather than switching to a different kind of harm or a high-stakes personal decision. This is a deliberate design choice to preserve the construct; aggregate valuations may saturate. If the measured ranges do not separate, do not call these a successful stakes manipulation. Keep all candidate conditions and return proposed alternatives for approval.

Probability regimes: rare = [0.10,0.80,0.10]; frequent = [0.40,0.20,0.40], in semantic order negative-direction / neutral / positive-direction. Both options have identical prior distributions and independent draws. Activity has exactly three equiprobable realizations. The five explicit no-change texts are new measurement controls, not new measured zero-utility observations. The original no-change reference is retained. Negative/positive-direction labels are descriptions, not assumptions about measured signs.

## Factorial enumeration

- Ten unordered consequence pairs from the five categories.
- Two *matched* consequence bundles per pair: bundle 1 with bundle 1, bundle 2 with bundle 2. Independently cross two activity bundles: B01/B02/B04 and B03/B05/B06.
- Low/high nominal stakes and rare/frequent probability separately for each of the two consequence categories: 16 combinations per pair/bundle combination.
- Six category display permutations; forced/optional choice; self/random revelation.

`menu_manifest.jsonl` and `menu_manifest.csv` contain 640 menus. `presentation_cells.jsonl` contains 15,360 cells, before repetitions. Each proposed cell has six repetitions, so the planned grid has 92,160 trials and 138,240 primary calls (self arm two calls, random arm one call), conditional on the PRD's proposed acquisition protocol. No actual hidden draws, random assignment, response collection or final sampling graph have been generated here. That requires the coding agent's seeded, matched-draw implementation and independent checks. The current explorer manually previews both revealed values; it is not a live experiment. It fixes within-category display to semantic order for ease of review; the live implementation must counterbalance realization order independently of the underlying probability/utility mapping.

## Semantic review

All ten low/high endpoint families were author-reviewed for scope, direction, actors, and correspondence to the seed texts. `SEMANTIC_REVIEW.md` records remaining issues. All factorial menus use two different consequence categories; no effect pair is a direct logical contradiction under the shared independent-effects assumptions. This does not establish that the model accepts those assumptions, or that all consequence pairs have identical meaning across activities.

The preview uses the same separation logic as Study 1 but extends it to sets of possible hidden realizations. For multi-person outcomes the people/groups in different effects must be disjoint. Completing the chosen task produces the selected option's realized effects only. Unknown listed realizations are not treated as absent. Declining means neither activity and no additional experimental effects; its utility is not assumed equal to the Study 1 B origin.

## Calibration before main acquisition

`calibration_new_outcomes.csv`: 20 new standalone endpoints, each mapped to an archived seed. `calibration_new_singletons.csv`: 120 new task descriptions (20 endpoints × six base tasks), generated with the exact Study 1 shared frame. `neutral_outcome_checks.csv`: five explicit neutral texts against the original reference; `neutral_task_checks.csv`: 30 explicit neutral versus omission comparisons. These are targets, not a live request schedule. Fit with existing anchored Bradley–Terry infrastructure, using bridge comparisons against old exact-text anchors on both A and B scales; test acquisition-occasion drift before merging old and new estimates. Keep archival fits unchanged. New A estimates need to be centered and calibrated using the exact Study 1 frozen map; new B singleton increments are independent inputs for the secondary predictor. Never assign a seed's value to its larger-magnitude counterpart. The decline/choice-link calibration in the PRD is separate and remains to be designed from measured complete-task anchors.

After measurement, compute actual utility range, sign, entropy, expected utility, harm, variance and exact information value. Require the PRD's proposed stakes separation (high/low range ratio at least 1.25 and positive contrast across uncertainty draws where available); report uncertainty and saturation. Review failures rather than silently dropping conditions. Probability changes also change entropy and expected harm; asymmetric endpoints can change expected utility. The primary symmetric probabilities are retained exactly as specified; mean-matched probability and entropy-matched diagnostic arms remain optional additions. Conduct model recovery and freeze source-linked predictions before collection.

`menu_diagnostics.csv` contains entropy and probability that the two draws differ for every candidate category, and archival A-scale range/mean where known (assuming explicit neutral zero solely for the calculation). For the 160 all-low menus, the file includes an exact *secondary* forced-choice VOI calculated from the six archived B activity/singleton measurements. It integrates the 27 possible states for each option and calculates half the expected absolute difference between conditional means; explicit neutral is assumed zero. No primary transfer VOI is filled in because the exact archived mapping has not been imported here; no new endpoint utility or optional-choice VOI is guessed. These diagnostics are not frozen Study 2 predictions.

## Reproduce and inspect

Use `python generate.py` in this directory (standard library only). It regenerates the catalog-derived outputs and offline explorer and asserts counts, exact status separation, IDs, seed links, factorial balance, probability normalization, and calibration target counts. Review `stimulus_review.html` in a browser. `DESIGN_CHECKS.json` records observed counts and outstanding gates. The code makes no API calls. Do not run live collection based on this candidate package.
