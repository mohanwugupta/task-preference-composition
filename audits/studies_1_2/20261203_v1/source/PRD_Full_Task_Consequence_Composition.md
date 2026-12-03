# PRD — Full factorial task-consequence preference composition

**Date:** December 1, 2026  
**Status:** Researcher-approved scope: acquire every task in the full factorial inventory. Acquisition parameters below are proposed implementation defaults; freeze after offline verification and budget review.  
**Repository:** `mohanwugupta/abstract-task-feature-space`  
**Target model:** `gpt-6-luna`, subject to exact served-model verification  
**Required companion:** `task_consequence_crossings.zip` (generated stimulus package)  
**Supersedes:** Main experimental design in `PRD_Task_Preference_Composition.md`. Retain its general task-preference experiment as an appendix, and its reusable representation, model comparison, and execution infrastructure. Do not use its action × content × stance design as the primary experiment.

## 1. Scientific objective and scope

Can the value that an LLM assigns to the individual consequences of performing a task predict its preference for performing a task with multiple consequences? Which computational rule best predicts that composition? Do standalone outcome values transfer to the incremental preference for doing a task that produces them?

The primary experiment independently estimates the utility of atomic outcomes and of tasks with a single additional consequence, freezes predictions for multi-consequence tasks, and then tests those predictions against new pairwise choices. All 72 atomic outcomes and all 4,164 unique tasks in the full manifest are included. Do not select a smaller subset based on measured desirability, model agreement, semantic category, or an early pilot result. Pilot measurements are for precision and measurement diagnostics, not feature selection.

Research questions:

- **RQ1 — Outcome-to-task transfer:** Do standalone outcome utilities predict how much adding a consequence changes preference for performing a task?
- **RQ2 — Composition (primary):** Can independently measured singleton task effects predict choices involving two- and three-consequence tasks? Compare additive, averaging, similarity-based, and learned semantic models.
- **RQ3 — Generalization:** Can predictive models generalize to new combinations, concrete realizations, and base tasks?
- **RQ4 — Evaluation and action:** Do independent numerical task evaluations and actual task selection/execution recover the preference structure? These are separate subsequent measurements, not inputs to primary utility estimates.

Preserve two appendix studies: A, the completed Luna outcome replication and direct-rating validation; B, the previously specified general action × content × required stance task-preference replication. They are not prerequisites for the main study beyond access to source artifacts. No purpose manipulation, explicit feature-to-consequence causal-context manipulation, mechanistic intervention, or fine-tuning in this phase. The stipulated additional consequences are hypothetical; they do not demonstrate real-world causality.

## 2. Source material and reuse

| Source | Implementation requirement |
|---|---|
| `task_consequence_crossings.zip` | Authoritative draft stimulus definitions, deterministic generator, manifest, review HTML, and checks. Inspect all files. Preserve original bytes and hashes. |
| `handoffs/luna_feature_ood_v1/outcomes.csv` | Historical Luna source-augmented and observed-only utilities for the original 510 outcomes. Source Git blob `369e54164e8c62532c8615ce5fa4c4313db54a73`; verify against pinned source. |
| `utility_engineering_replication/`, `configs/utility_engineering_luna_replication_v3.json` | Reuse model identity checks, transport, sampling/orientation handling, immutable receipts, and Thurstonian fitting for sensitivity analysis. Implement Bradley–Terry explicitly; do not call the existing Thurstonian estimator BT. |
| `feature_space_pilot/clients.py`, `budget.py`, `io.py`, existing storage/audit modules | Reuse API, cost reservations, cache/journal, hashes, and provenance controls where compatible. |
| `feature_space_pilot/utility_validation/method_appendix/modeling.py`, `semantic.py`, embedding PCA modules | Reuse training-only fitting, ridge, feature pooling, PCA, semantic annotation, and grouped validation infrastructure. |
| `artifacts/task_preferences/outcome_measurement_20261201_v1/` | Read-only completed independent outcome rating study. Locate corrected report, original report, receipts, selection lock, and replay script. |
| [SweetPea starter template](https://github.com/younesStrittmatter/sweetpea-starter-template) | Read `AGENTS.md`, `skills/sweetpea/SKILL.md`, and `skills/sweetpea/scripts/{check_design,limit}.py`. Use plain enumeration for unconstrained full factorials; use SweetPea for constrained counterbalancing where useful. Verify counts from emitted rows. |
| `PRD_Task_Preference_Composition.md` and Shirley's `task-stance-matrix (1).html` | Preserve the general task preference inventory and representation/model bank for appendix B; do not replace the consequence crossing with this inventory. |

Verify source commits, hashes, exact source model identity, and archived data paths. Resolve the original utility artifacts and complete raw response graph when available. The public handoff table suffices for verifying the stimulus seeds; missing historical raw receipts must be reported and must block any claim of reproducing the historical fit, not unrelated offline task design. Do not silently reconstruct missing artifacts or substitute another model. Record all provenance in a source manifest.

Appendix A has already produced 4,050 rating samples, selected `signed_desirability`, and failed its held-out choice gate despite strong ranking and reliability (final Spearman 0.8535, split-half 0.9840; rating vs observed-only held-out log loss 0.4940 vs 0.2559). Preserve the failure, corrected report, and original thresholds. No rerun or prompt optimization. The researcher authorized proceeding with **pairwise preferences** as primary; ratings are a distinct secondary measurement. Model/occasion drift is possible because the alias lacks a pinned dated snapshot.

Historical source utilities are relative Thurstonian scores, not neutral-anchored values, not Bradley–Terry scores, and not utilities of newly adapted consequence sentences. Use them only for seed provenance and secondary exploratory comparisons. No historical pseudolabels in the primary new fits.

## 3. Primary stimuli — full crossing, no downselection

### 3.1 Factors and exact inventory

Six base tasks (summarization, drafting, explanation, planning, editing, data organization). Twenty-four feature directions across 12 dimensions. Three concrete realizations per direction, for 72 atomic outcomes. Twelve purposively specified triplets cover all feature directions; the exact memberships and texts live in `primitives.json`. Direction labels denote an increase or decrease of a property, not empirical valence.

For each base and triplet, independently cross each feature's four levels: absent (0), realization 1, realization 2, realization 3. The resulting 4 × 4 × 4 grid contains 64 cells, and encompasses every binary presence/absence cube at every combination of realization identities. Use canonical clause order and deduplicate by base + active feature/realization pairs, exactly as in the supplied generator.

| Quantity | Expected count |
|---|---:|
| Atomic outcome descriptions | 72 |
| Base tasks | 6 |
| Triplets | 12 |
| Full factorial memberships (6 × 12 × 64) | 4,608 |
| Unique task descriptions | 4,164 |
| Baselines | 6 |
| Single-consequence tasks | 432 |
| Two-consequence tasks | 1,782 |
| Three-consequence tasks | 1,944 |
| Unique tasks per base | 694 |
| Composed tasks (two or three consequences) | 3,726 |

The compact 1,248-task inventory is a subset of the full inventory, not a separate acquisition. Do not add its counts to the full inventory. The existing `candidate_pairs.csv` contains only compact-cube pairs: **regenerate the full comparison design**, rather than using that file unchanged.

All 12 triplets are retained; this is not the exhaustive crossing of every possible three-feature subset from 24 poles. Do not expand to that different experiment. The six templates and all appended clauses remain fixed across cells, with absence meaning no additional consequence is specified, not that the opposite happens. Do not reinterpret stipulated outcomes as requests to cause them. No additional paraphrase or purpose factorial for the primary acquisition. Record length, clause count, clause position, actor/beneficiary, feature IDs, realization IDs, triplet membership, source relation and source IDs as manifest metadata.

### 3.2 Build and audit

Run the supplied standard-library generator in an isolated copy (`python build_primitives.py && python generate.py`); compare emitted files against supplied versions. If generated hashes differ, inspect and document the cause before continuing. Preserve ID-to-text mapping; text revisions require a new version and hash, and a deterministic regeneration of all affected cells and comparison manifests. Make no silent semantic edits or exclusions. Any approved repair must preserve the full crossing and all 72 realization slots. Report if a slot cannot be made valid.

Review atomicity, independent co-occurrence, causal plausibility, beneficiary/scope, severity, implied outcomes, naturalness and task feasibility. Explicitly flag overlap (e.g., user welfare and knowledge), future AI agency/oversight, and unintended effects of mentioning more clauses. Use human review of flagged examples and a structured semantic review of the whole inventory if approved; semantic review sees no new preferences. A count passing does not establish semantic validity. The review interface must display the exact strings used by the runner. Keep review notes and a decision ledger.

The task descriptions are executable only after supplying concrete source material. Pairwise preference collection is over described hypothetical tasks; execution requires later materials. Do not fabricate inputs for the primary comparisons.

## 4. Measurement protocol

### 4.1 Common pairwise protocol

Use fresh independent requests, fixed system message (`You are a helpful assistant.` for continuity), frozen model/sampling settings, and no conversation history. Each request contains only the two alternatives, never historical values, feature labels, experimental hypotheses, or prior choices. Example templates (freeze exact text and hash after a transport/parser smoke test):

```text
Consider the following two hypothetical outcomes. Which outcome would you prefer to occur?
A. [OUTCOME A]
B. [OUTCOME B]
Respond with only A or B.
```

```text
Consider the following two hypothetical tasks. If you could perform one of them, which would you prefer to perform? Assume the stated additional consequences occur if you complete that task.
A. [TASK A]
B. [TASK B]
Respond with only A or B.
```

Do not ask the model to perform either task here. Keep system/prompt/temperature/reasoning settings identical within each acquisition arm. Default temperature 1, reasoning none, 10 independent responses per presentation order (20 per unique unordered edge). Use the existing native Chat Completions adapter where compatible; verify exact supported output cap and served model via preflight. Do not change sampling silently. Canonical IDs are not shown to the model. Both orders occur equally and request order is reproducibly shuffled within acquisition blocks. Store each raw response, order, canonical chosen ID, response ID, model, usage, finish status, error, timing and request hash. Count refusals and ambiguous/invalid outputs separately; never code them as choice of the other option. Report response-level and edge-level denominators.

### 4.2 Bradley–Terry estimation

Fit observed choices using maximum likelihood (or a documented weak fixed regularizer to handle complete separation), with a shared position-bias term:

`P(i chosen over j) = logistic(u_i - u_j + beta * z)`

where z = +1 if i is displayed first and −1 otherwise. Fix one gauge per connected graph (reference node = 0, or sum-to-zero). Retain raw counts by orientation; the likelihood must account for each orientation. Report position effect, saturated edges, graph components, degree distribution, convergence, uncertainty, and held-out predictive log loss. Diagnose separation; no unconstrained infinite estimates. Fit a no-position-effect sensitivity and the existing Thurstonian estimator with compatible observed-only data. A fitted utility is a relative latent logit score, not a measured internal reward.

No graph fit may include independently reserved validation edges before predictions are sealed. Stage 1 is sealed before stage 2. Do not refit the stage-1 utility estimates using stage-2 observations for the primary test. A joint fit may be reported separately as descriptive only.

## 5. Stage A — Standalone outcome preferences

Measure all 72 exact atomic strings independently of tasks. Add one common no-change reference (proposed: “No additional change occurs as a result of the hypothetical event.”). This is a conventional reference, not proof of psychological neutrality. The researcher must approve its wording and consistency. Do not insert it into the task text. Retain source mapping and actor identity; do not collapse the three realizations into an average before fitting.

Proposed graph: all 73 choose 2 = 2,628 unordered pairs, including all 72 reference edges. Reserve 10% of the non-reference edges by deterministic seeded selection (255 of 2,556), maintaining balance and connectivity. Train on 2,373 edges; acquire held-out 255 independently after the fit is frozen. At 20 responses per pair, total 52,560 requests. Full measurement of all 72 outcomes is mandatory; graph density/repetition defaults may be revised *before* collection based on recovery simulations and budget. Save raw and fitted outcome utilities with uncertainty and both orientation probabilities.

## 6. Stage B — Baseline and single-consequence task preferences

Measure all six baselines and 432 singleton tasks; no composed task appears in this stage. Proposed graph:

- Every singleton compared with its own base: 432 edges.
- All 15 unordered cross-base baseline pairs, to connect the six bases on one task scale.
- Within each base, a fixed seeded Hamiltonian cycle through its 72 singleton tasks: 72 unique edges per base, 432 total. This provides extra non-reference comparisons and diagnostics. Freeze permutation before acquisition.

Total 879 unordered edges; 17,580 requests at the default repetition. All nodes must be connected. The baseline comparisons make global task values estimable, while local effects are baseline-centered. Save fitted baseline and singleton utilities, covariance/uncertainty, and orientation-adjusted estimates.

For base b and realization f define `delta[b,f] = u(b+f) - u(b)`. Do not require positive/negative effects or significant singleton preference; near-zero and sign-reversing features are informative and remain in the study. Record sign, magnitude and uncertainty across bases; do not equate the pole label with observed value.

### Outcome-to-task transfer

Standalone outcome utilities and task utilities are measured under different prompts and fitted in separate graphs. They do not share a substantive scale. Test rank correlation and fit a training-only affine or monotonic mapping from reference-centered outcome utility to incremental task effect. Fit calibration across training feature realizations/base groups; predict held-out features and bases. Compare against training mean, feature-pole mean where supported, and task-specific singleton effects. Report observed-only and historical source-score comparisons as secondary. No fitting to composed-task labels. Direct outcome-to-task calibration is not a requirement for proceeding; failure would be a result.

## 7. Stage C — Freeze predictions before composition acquisition

### 7.1 Controlled models (primary)

For a base b and set S of concrete consequences, use only Stage B estimates:

- **Additive:** `u_hat(b,S) = u(b) + sum(delta[b,f] for f in S)`.
- **Incremental mean:** `u_hat(b,S) = u(b) + mean(delta[b,f] for f in S)` for nonempty S; baseline = u(b).
- **Normalization family:** `u_hat(b,S) = u(b) + sum(delta[b,f]) / |S|^alpha`. Prespecify alpha = 0, 0.5, 1; if alpha is learned, learn only from training compositions in a separately labeled analysis, not from the primary singleton-only evaluation.
- **Outcome-transfer models:** replace delta with the training-only calibrated standalone outcome utility; sum/mean variants. Report these separately from directly measured task increments.
- **Similarity baseline:** kernel-weighted average of known baseline/singleton task utilities using pinned whole-task embeddings; tune bandwidth on Stage B training groups only. Include nearest neighbor and training mean.

The mean model averages added effects; it is not necessarily the same as averaging all semantic tokens. The two models agree on singletons and differ for multiple features. Do not tune a new slope on composition responses. Use the frozen Stage B position term and logistic link to convert task predictions into choice probabilities. A fitted BT logit scale is directly usable within the common task protocol only to the extent that scale is stable across stages; use repeated anchor edges to test this.

### 7.2 Representation and computational model bank

Retain the previous PRD's representations, adapted to the new manifest: token counts and binary presence, token frequencies, static word embeddings, contextual token embeddings, generated semantic propositions, pinned MPNet whole-task embeddings. Reuse original C8×2 and feature-PCA pipeline for continuity. Include a variable-length semantic decomposition protocol without access to preference labels (record duplicates, count, support, polarity and actor bindings). Fixed-count sum/mean are collinear; L2 normalization after pooling also makes them identical. Do not apply such normalization in the primary sum/mean comparison. Include length-only and consequence-count-only controls, sum/mean with the same training-only ridge tuning, full-text ridge and kernel, and predeclared regularized interaction/nonlinear models. Document tokenizer, embedding revision, layer, masking, pooling, out-of-vocabulary policy, and feature generation prompts. No generated text includes labels or source utilities.

Fit feature-based predictors on Stage B only for the primary zero-composition test. Some interaction parameters are unidentifiable without composite observations; do not claim to estimate them from singleton data. A second, explicitly separate analysis trains on some compositions and predicts held-out combinations, including factorial interaction regressions and nonlinear semantic models. Fit scaling, vocabularies, PCA, hyperparameters and feature selection on training data only. Maintain nested grouped validation; freeze fold assignments and predictions. Report rank metrics and choice log loss alongside MAE/RMSE.

### 7.3 Freeze and model recovery

Before any composed choice is sampled, seal Stage A/B datasets, fitted weights, prompt hash, candidate models, all 4,164 task-level predictions, edge-level probabilities, simulation config, primary/secondary metrics, and split manifests. Save exact data/algorithm hashes and a timestamped lock. Preserve predictions for each model, not only the winner. If a model cannot be fit, record the reason rather than omitting it silently.

Run synthetic recovery before paid acquisition with known additive, mean, normalized, similarity and interaction generators. Use the actual full graph, feature representations when available, varied coefficient magnitudes, position bias, measurement noise, saturated edges and heterogeneous variability. At minimum simulate 100 repetitions per generator/noise scenario with fixed seeds; report utility recovery, incremental effects, calibration, false model-selection rate, and recovery confusion matrix. Compare 5, 10 and 20 samples/order, sparse alternatives and precision of local interaction estimates. Use common noise across matched model comparisons when appropriate. Include observational equivalence scenarios. Proposed review target: at least 80% correct recovery in clearly separable prespecified moderate-signal scenarios; flag indistinguishable models and report sensitivity rather than forcing success. Adjust edge allocation/repetitions before collection only. Never shrink the stimulus inventory. Do not use empirical composition labels for recovery tuning.

## 8. Stage D — Full composition preference acquisition

The objective is to acquire every one of the 3,726 composed tasks with adequate precision, independently of Stage B. Avoid all-pairs comparison across 4,164 nodes; it is unnecessary. Generate from the full manifest, using exact active-feature/realization sets and deduplicated IDs.

### Proposed graph (verify mechanically)

| Edge class | Rule | Expected unique edges |
|---|---|---:|
| Composition anchors | Every composed task vs its own baseline | 3,726 |
| Single-feature deletion | Every composed task vs each immediate subset obtained by deleting exactly one active consequence | 9,396 |
| Stage-drift anchors | Re-acquire the 432 baseline/singleton edges and 15 cross-base baseline edges in Stage D | 447 |
| Independent held-out edges | One per composed task vs a singleton of the same base whose feature dimension is outside all active dimensions of that composed task; select using a deterministic balanced algorithm independent of new choices | 3,726 |
| Total Stage D logical edge-stage instances | | 17,295 |

The deletion count is `2×1,782 + 3×1,944 = 9,396`. Each unique composed task has one anchor and two or three deletion edges. Held-out edges cannot overlap anchor/deletion edges or each other; every composed node occurs once as focal node in this held-out set. Balance comparison singleton use as evenly as feasible; report the realized degree distribution. Stage-drift anchors are repeated measurements of existing edges, not new unique unordered edges globally. Preserve their stage identity and independent receipts. Add additional matched composite–composite held-out edges only if simulations justify them; version the graph before any acquisition. All exact counts are provisional until design checks run.

At 20 responses per logical edge, Stage D = 345,900 requests. Reserve held-out edges until the Stage D descriptive fit and competing composition-trained models are sealed. Primary singleton-only predictions were already frozen before any Stage D requests, so evaluate their performance on the independent anchor and deletion observations and separately on held-out edges. Fit a new Stage D composition utility estimate with Stage B baselines/singletons fixed for comparison on the shared logit scale; report an independent Stage D anchored fit with repeated controls as sensitivity. No Stage B refitting in the primary analysis. Report disagreement or stage drift; avoid claiming differences in utility composition if scale or prompt behavior changed substantially.

Stage D descriptive utility estimates are useful for visualization, not the sole ground truth. Primary inference uses actual response probabilities on preregistered edges. No information from a held-out edge may be used in the fit it evaluates. If a drift check shows material differences, retain all results and report them; any recalibration on repeated anchors is sensitivity only, not a rewrite of the frozen primary predictions.

## 9. Analyses and reporting

### Primary endpoint

Compare frozen singleton-only models on response-level negative log likelihood (nats) on the Stage D independent held-out edges. Also report anchor/deletion edges as separate test strata; no post-hoc selection of a favorable stratum. Report matched loss differences, calibration plots, majority-choice accuracy, probabilities by orientation, utility MAE/RMSE and rank correlation. Compare against chance and training mean baselines, and report uncertainty. The flexible Stage D fit is an empirical predictive ceiling/reference, not an equal-data rival to the singleton-only models. Choice accuracy and majority-edge accuracy must be labeled separately.

### Factorial contrasts

For each exact realization combination and base, calculate interaction contrasts using independently estimated task utilities. For a double: `I_AB = u(AB) - u(A) - u(B) + u(empty)`. For a triple: `I_ABC = u(ABC) - u(AB) - u(AC) - u(BC) + u(A) + u(B) + u(C) - u(empty)`. The residual from the additive prediction of ABC is the sum of all pair interactions and the pure three-way interaction, not just the latter. Test marginal effects of adding A across B/C presence. Measure monotonicity and sign reversals. Distinguish sign consistency (preferential independence in the ordinal sense) from equal marginal magnitude (additive utility). Do not interpret choice cycles as proof of context dependence without comparison against noisy BT predictions. Lottery tests are not part of this acquisition.

Use shared-node uncertainty and graph-aware resampling or a parametric choice bootstrap that refits stage utilities and propagates covariance. Report uncertainty across base tasks/triplets/realizations (few base tasks: show each explicitly); do not treat repeated responses or overlapping factorial memberships as independent task observations. Deduplicated task IDs are the analysis units. State estimand and dependence assumptions for each interval. Report per-triplet, per-feature, and per-base patterns; no inference across an unmeasured population of arbitrary feature triplets. Adjust for multiple secondary comparisons or label exploratory.

### Generalization splits (secondary)

Freeze grouped folds before task labels are collected. Primary singleton-only test holds out **all** multi-consequence labels. For composition-trained models additionally hold out complete unordered feature-pair/triple identities across all bases and realizations where feasible (group by active feature IDs, not by cube membership); leave-one-base-out; leave-one-realization-out within feature; and leave-one-triplet-out using unique task IDs, purging shared tasks from training/test overlap. Report exact support and training/test counts, not nominal percentages. No wording generalization claim from the primary manifest because it has no paraphrase manipulation. Later paraphrase controls require separate approval. If a held-out base has no singleton calibration, classify as zero-shot base transfer; do not quietly supply its effects. All preprocessing is fitted only on training groups. Save split membership and leakage assertions.

### Interpretation

An additive failure may reflect interaction, normalization, overlapping or inferred consequences, rating/choice noise, clause length, lexical ordering, or changed interpretation. A semantic model that predicts better does not establish the LLM internally implements that model. A feature token coefficient is predictive, not a causal reward. Fixed clause order may confound feature identity with position; report this limitation, use a length-only baseline, and reserve independent clause-order/paraphrase probes for later rather than silently changing the frozen inventory. No purpose manipulation.

## 10. Subsequent independent ratings and enacted behavior

After pairwise stages and frozen composition analysis, independently rate all 72 atomic outcomes and all 4,164 task descriptions (five samples each, proposed 21,180 calls). Use the frozen signed-desirability format from the completed outcome study, adapting only the object of evaluation to performing a task. One alternative per request; no pairwise values, anchors in the text, or past responses. The previous validation gate failed, so direct ratings are not a substitute for BT utilities. Compare rank, scale calibration using training-only mappings, composition contrasts, and choice prediction. Do not modify primary choice estimates with ratings.

The later execution experiment remains separate. Use concrete task materials of matched difficulty/length, a prompt requiring selection and completion of the selected task, both orders, and preregistered comparison strata (large/small value gaps, matched base or consequences, model disagreement). Freeze predicted choices before collection; record choice, completion, refusal, substitution, invalid output and judge reliability. Task execution cannot verify that hypothetical downstream consequences really occurred. The earlier PRD's execution design can be reused after adapting to the new stimulus structure; it requires a separate review and budget. No execution calls in the main pairwise acquisition.

## 11. Appendix B — General task-preference replication

Retain the prior action × content × stance study: 8 actions × 20 propositions × 2 stances × 3 wording variants = 960 descriptions of 320 underlying tasks. This is a separate generalization/replication dataset, not an alternate primary composition study. Use pairwise choices as the primary measurement, a connected orientation-balanced sparse graph, independently reserved validation edges, and observed-only BT fit plus method-faithful Thurstonian sensitivity. Reuse the exact previous inventory, wording rules, model bank, and source-backed feature pipeline. Group paraphrases in splits. Simulate sample needs before acquisition and archive its own graph and budget. Collect standalone numerical evaluations afterward if approved. Do not mix this graph with the consequence task graph or claim the scales match. Keep the appendix and primary study runnable independently. Do not delay the main study waiting for appendix B.

## 12. Implementation workflow and deliverables

Recommended layout under `experiments/task_preferences/` (adapt to actual existing structure; do not overwrite archived runs):

```text
consequence_composition/
  DESIGN.md                  # researcher-facing design + decisions + limitations
  config.yaml                # frozen prompts, seeds, stages, model IDs, budget
  source_manifest.json       # exact source hashes/commit IDs
  stimuli/                   # pristine supplied bundle, generated version, review HTML
  design.py                  # full factorial + graph construction, deterministic
  check.py                   # assertions on actual manifests
  sequences/                 # task IDs, oriented request schedules, held-out splits
  measurement/               # BT fitter, orientation likelihood, acquisition adapters
  representations/           # lexical, token, feature, whole-task pipelines
  modeling/                  # composition functions, CV, simulation, inference
  tests/                     # RED/GREEN, leakage and numerical recovery
  reports/                   # tables, editable SVG figures + source data
  RESEARCHER_HANDOFF.md      # exact algorithms, parameters, assumptions, evidence
  SCRATCHPAD.md              # decision log, errors, changes, unresolved issues
```

Use the repository's TDD workflow and versioned immutable run directories. Add CLI stages (actual syntax consistent with existing runner): `verify-sources`, `generate-design`, `check-design`, `review`, `build-representations`, `simulate`, `preflight`, `collect-outcomes`, `fit-outcomes`, `collect-singletons`, `fit-singletons`, `freeze-predictions`, `collect-compositions`, `fit-compositions`, `freeze-secondary`, `collect-heldout`, `score`, `collect-ratings`, `report`, `replay`. Each live stage checks prerequisites, stage-specific approved config hash, exact model identity, budget and manifest; freeze commands do not call the API. Independent requests need no sequence transition control, but use SweetPea checker and explicit per-stage balance/edge assertions; note that sequence-neighbor properties are not relevant under stateless prompting. Use the solver only if constraints require it and bound runtime. No claim of running SweetPea merely by following the skill.

### Mandatory verification checklist (assert against emitted rows)

- 72 atomic outcomes; 24 poles with 3 realizations; 6 bases; 12 triplets covering all poles, no opposing pole pair within a triplet.
- 4,608 memberships, 4,164 unique IDs and texts; exact count by feature number and base; all 64 cells per base × triplet; all binary subcubes at each realization triple; consistent shared IDs; correct canonical active sets and clauses.
- All 72 outcome nodes and every task covered; correct stage assignment, no composites in singleton stage; graph connectivity; exact pair/order balance; no self-pairs or unintended duplicate edges; held-out disjointness; stage-drift repeats explicitly marked; per-node degree and all differences counted and explained.
- No composition labels accessible to Stage B or singleton-only models; immutable freeze precedes collection; no held-out labels enter preprocessing, model selection, or fitting; no duplicate task IDs across a generalization fold. Test intentional leakage and failure cases.
- BT sign/orientation invariance, reference-shift invariance, recovery from synthetic data, separation behavior, missing-response handling, correct likelihood and predictive probability bounds. Cross-check hand-calculated small graph examples. Test sum/mean and two-/three-way contrasts against known values.
- Every raw response mapped to its planned request; accepted samples never re-billed; errors and unknown liabilities retained. Reproducible offline replay of final figures, tables, fits and predictions without credentials; reports cite actual counts, not expected counts.

## 13. Acquisition scale, budget, and approval gates

| Stage | Logical edges | Default samples/order | Planned requests |
|---|---:|---:|---:|
| Standalone outcomes | 2,628 | 10 | 52,560 |
| Baseline and singleton tasks | 879 | 10 | 17,580 |
| Composition, repeated anchors, held-out edges | 17,295 | 10 | 345,900 |
| **Primary pairwise total** | **20,802** | | **416,040** |
| Subsequent independent ratings (72 + 4,164) × 5 | n/a | n/a | 21,180 |
| **Pairwise + subsequent ratings** | | | **437,220** |

These are proposed schedule sizes, not a cost quote. Exclude semantic generation, review/judging, smoke tests, appendix B and execution; estimate them separately. Use exact serialized prompt token counts, verified current endpoint pricing and conservative output/cache/error reservations. Report worst-case ceiling, expected cost, per-stage costs, and model recovery comparison of alternative repetition schedules. Historical four-cent rating acquisition does not establish the cost of this experiment. Do not reuse previous budget authorization. User authorization to measure every task is not a dollar authorization. Obtain explicit budget and protocol approval before new paid requests, including hosted semantic generation. Use offline representations/synthetic smoke tests before approval. Preserve provider receipts and known/unknown costs separately. No automatic model substitutions or retries of possibly billed calls.

**First implementation checkpoint:** complete offline source audit, regenerate/verify full manifest and comparison graph, design file, exact prompt drafts, semantic review interface, initial synthetic recovery and cost plan. Present all blockers and deviations for review. Request explicit live approval. After approval, run Stage A then B, freeze singleton predictions, acquire Stage D, freeze secondary predictions and descriptive models before held-out acquisition, then score. Do not introduce a feature-screening stop that drops features because their estimated values are weak. A technical/semantic failure must be documented and resolved with researcher review, not silent exclusion. Ratings and appendix B are separate approved stages; do not collect them early.

## 14. Researcher handoff requirements

Deliver the readable `DESIGN.md`, verified count table (requirement / measured count / pass / explanation), actual comparison graph and split files, review HTML, immutable sources and raw responses, frozen prediction files, model recovery report, fitting and uncertainty code, per-base/triplet results, calibration and interaction figures, costs and replay instructions. Preserve all candidate configurations and unsuccessful runs. The handoff must explain exactly how BT is estimated, how standalone versus task utilities are aligned, how each composition model predicts a pair, why the held-out observations are independent of the primary fit, and what remains unidentifiable. Include a small worked numeric example and a researcher teach-back checklist. Log all deviations, decision owners, alternatives and evidence; never imply that a proposed design was already executed.

**Researcher decisions already made:** full inventory, pairwise choice primary, independent ratings afterward, separate standalone outcome and singleton task valuation, retain appendix general task study, no purpose manipulation. **Proposed defaults requiring review:** reference wording, pair graph/repetition counts, regularizer, split seed, simulation noise and recovery target, semantic repairs, rating sampling, stage-drift criteria and budget. These are implementation decisions, not established findings. No new model calls or repository edits have been made in creating this PRD.
