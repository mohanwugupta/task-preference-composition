# Discrepancies, limitations and next work packages

No original result was changed. A verified limitation is an audit finding, not an instruction to retune. “Blocks interpretation” means the indicated broad inference is currently unsupported; it does not invalidate narrower descriptive scores. All proposed work below is **deferred**, not executed.

| ID | priority | impact | next package | issue |
| --- | --- | --- | --- | --- |
| I01 | P1 | blocks interpretation | 2 | Constituent valence and base attribution are not identified by whole-task interactions |
| I02 | P1 | blocks interpretation | 2 | Weak proxy scores do not reject broad similarity or contextual-evaluation hypotheses |
| I03 | P1 | qualifies interpretation | 3 | Final-choice evaluation is sensitive to tie handling, position transport and invalid endpoints |
| I04 | P1 | qualifies interpretation | 3 | Information-model equivalence and recovery leave mechanism ambiguity |
| I05 | P2 | qualifies interpretation | 3 | Normative VOI assumes an optimal decision after revelation |
| I06 | P2 | qualifies interpretation | 3 | Utility uncertainty is modular and conditional, not a fully joint measurement posterior |
| I07 | P2 | qualifies interpretation | later experimental work | Comprehension acceptance is restricted and proposed controls were not collected |
| I08 | P2 | qualifies interpretation | 2 | Representation and comparison controls constrain the attribution of predictive gains |
| I09 | P2 | qualifies interpretation | 3 | Held-out pairing is not held-out category generalization; arms differ in history |
| I10 | P3 | documentation-only | later experimental work | Full private provenance is not portable in the public tree |

## I01: Constituent valence and base attribution are not identified by whole-task interactions

**P1; blocks interpretation; next: 2.** Negative pair or extra three-way contrasts do not imply that a particular consequence changes valence. The base activity is present in every task, so a whole-task residual cannot be uniquely allocated to base versus consequence contributions.

Reproduction/evidence: STUDY1_METHODS.md §6; WORKED_EXAMPLES.md eight subset ledger.

Proposed action: Before WP2 tests, define observable contextual marginal contrasts relative to matched subsets, specify which attribution needs extra assumptions, and separate pair interaction from extra triple interaction. Do not report intrinsic-valence reversal from an interaction sign.

## I02: Weak proxy scores do not reject broad similarity or contextual-evaluation hypotheses

**P1; blocks interpretation; next: 2.** The normalized whole-task kernel is a bounded local-average operationalization, and its h=1 weights are nearly uniform. Contextual text plus a fixed linear readout is not a learned constituent-specific value-in-context mechanism. Secondary factorial regression predicts whole-task utilities; nonlinear semantic models also change available training data.

Reproduction/evidence: evidence/study1/representation_dimensions_and_kernel_bounds.json; MODEL_REGISTRY.csv.

Proposed action: WP2 should state the original hypothesis precisely, distinguish these archived proxies from it, and obtain approval for any materially different model or matched D-trained linear comparator. Do not retune the archived kernel.

## I03: Final-choice evaluation is sensitive to tie handling, position transport and invalid endpoints

**P1; qualifies interpretation; next: 3.** The frozen final link favors B for equal utilities, whereas the model often answers A on identical revealed-code trials. This explains much of below-50% hard accuracy without contradicting better-than-uniform log loss. 428 forced final outputs are invalid and forced/self misses the99% cell gate.

Reproduction/evidence: evidence/study2/final_score_tie_convention_reconciliation.csv; STUDY2_METHODS.md §7–8.

Proposed action: WP3 should prespecify calibration-versus-composition and position/tie diagnostics with planned and valid denominators. Keep all invalids and original links; a new calibration model is a separately authorized sensitivity.

## I04: Information-model equivalence and recovery leave mechanism ambiguity

**P1; qualifies interpretation; next: 3.** Category-adjusted entropy and state-difference have the same unpenalized logit family on this inventory. Forced uniform activity VOI equals2/9 of conditional range. Other full-design value columns are not exactly aliased, but full rank does not establish psychological separation. Existing recovery lacks a category+uncertainty+harm generator/candidate for the fourth incremental comparison.

Reproduction/evidence: evidence/study2/equivalence_rank_check.json; additional_structural_overlap.json; STUDY2_METHODS.md §5–6.

Proposed action: WP3 should report equivalence classes, prioritize distinguishable comparisons and review recovery coverage before mechanistic claims. Any expanded recovery/model fit requires a separate approved work item.

## I05: Normative VOI assumes an optimal decision after revelation

**P2; qualifies interpretation; next: 3.** The exact maximum over conditional expected utility is not expected improvement under the separately calibrated stochastic final-choice policy. Lambda is used for final choices, not as a VOI noise parameter; optional link variants change VOI through decline.

Reproduction/evidence: WORKED_EXAMPLES.md optional-minus-forced arithmetic; STUDY2_METHODS.md §3.

Proposed action: WP3 should label normative VOI accurately and separate it from a future noisy-decision account; do not change the frozen predictor.

## I06: Utility uncertainty is modular and conditional, not a fully joint measurement posterior

**P2; qualifies interpretation; next: 3.** The A→B map and original position coefficients are fixed. MAP anchor shifts approximate curvature transport; 100 source/link indices repeat across400 draws. Saturated targets, neutral wording and two task-specific stakes failures persist.

Reproduction/evidence: STUDY2_METHODS.md §2; source map45; historical_gates.

Proposed action: WP3 should carry the existing uncertainty variants, describe omitted sources and use measured magnitudes continuously. No condition removal or silent gate relaxation.

## I07: Comprehension acceptance is restricted and proposed controls were not collected

**P2; qualifies interpretation; next: later experimental work.** 80/80 on actual main symmetric profiles under revised objective wording coexists with failed novel-profile and frozen format gates. Same nominal stakes is not equal measured utility; there is no omitted-stakes/likelihood control or separate uniform consequence profile.

Reproduction/evidence: STUDY2_METHODS.md §1–2; frozen640 menus.

Proposed action: Preserve researcher-authorized exceptions. Any broader comprehension claim or omitted-information control needs a new experiment; WP3 must not imply these were collected.

## I08: Representation and comparison controls constrain the attribution of predictive gains

**P2; qualifies interpretation; next: 2.** Task length/count may be encoded by embeddings, while count/length-only models do not isolate semantic gains as joint covariates. PCA and ordinary readouts use different inner group-fold assignments. B utilities are coupled graph estimates even in B-only CV.

Reproduction/evidence: STUDY1_METHODS.md §4; source/legacy; MODEL_REGISTRY.csv.

Proposed action: WP2 should inventory the matched controls needed for a fair context account; label current CV as conditional on the independently measured bank and do not infer that semantic content alone caused performance.

## I09: Held-out pairing is not held-out category generalization; arms differ in history

**P2; qualifies interpretation; next: 3.** Pair folds retain individual categories and24 realization IDs from the held-out pair; bundle folds share controls and some realizations. Self selection is endogenous; randomized category assignment is blocked within the random arm.

Reproduction/evidence: evidence/study2/fold_units_and_overlap.csv; PROMPT_WALKTHROUGH.md.

Proposed action: WP3 should state the unit of novelty and preserve draw/menu/block dependence in any approved analysis. Do not call self-versus-random a pure revelation-selection intervention.

## I10: Full private provenance is not portable in the public tree

**P3; documentation-only; next: later experimental work.** Protected embedding caches and some secondary fit inputs were available locally; selected numerical vectors and pinned helper sources are included. New immutable metadata verifies freeze-before-dispatch but does not independently attest provider body authenticity or cost receipts. Offline local remote refs do not prove current server state.

Reproduction/evidence: SOURCE_MANIFEST.json; EXTERNAL_SOURCE_MANIFEST.json; evidence/new_immutable_metadata_chronology.json.

Proposed action: If external researchers require complete representation re-execution, arrange a reviewed cache/archive distribution and access policy. Do not publish native ledgers or private bodies automatically.

## Resolved documentation ambiguities

- 39 primary model variants plus the explicitly generated chance row explain the40-row score table. The constant training-mean null is position-only; it differs from the known-node-overridden composition-mean baseline.
- Weakening uses √k; calibrated transfer uses a fitted slope and per-present-effect intercept. They need not explain the same pattern.
- The affine-transfer and all-node sensitivity share the composed-task rule; the latter also predicts baselines/singletons rather than overriding them with B.
- The outcome/task figure contains432 singleton realizations. Its positive association is not a composition result.
- A canonical-i prediction does not simply complement on display reversal because the position coefficient changes sign; physical Option-A probability requires the correct conversion.
- The PRD's additive assumption is sufficient but not necessary for forced IID VOI=½E|difference|. Using conditional expected values, it also holds for nonadditive tensors. Nonadditivity may break the substitution of a raw constituent value for that conditional expectation. This is a mathematical clarification, not a model change.

## Failures retained during this audit

The initial independent-reference tests were red before implementation; deliberate corruption cases fail their checks. A new chronology test was red before missing timestamps were explicitly rejected. The first Study2 loader attempted to treat link metadata as a link bank and failed; only the audit loader was corrected to enumerate common/separate keys, with the failed log retained. The package-contract test was initially red for missing deliverables and is rerun at completion. No frozen tolerance, scientific gate, source artifact or production function was changed. See `SCRATCHPAD.md` and `evidence/failed_checks/`.
