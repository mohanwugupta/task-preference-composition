# PRD — Computational and methodological audit of Studies 1 and 2

**Project:** task-preference-composition  
**Scope:** Work package 1 from the December 3, 2026 research meeting  
**Repository:** https://github.com/mohanwugupta/task-preference-composition  
**Execution:** Offline, read-only with respect to all existing scientific artifacts; no model API calls  
**Primary audience:** Researchers who need to understand, explain and independently verify the methods before conducting further analyses.

## 1. Objective

Make the computational claims of both studies inspectable from first principles. A researcher should be able to take an actual stimulus, follow its transformation into model inputs, reproduce the predicted choice probabilities, and trace those predictions to the reported results without relying on an agent's verbal summary.

The audit must answer three questions:

1. **What did we actually implement?** Identify the exact model equations, inputs, fitted parameters, training/test partitions, prompts and scoring procedures.
2. **Does the implementation test the proposed theoretical account?** Identify where a model is a faithful operationalization, a limited proxy, or an inadequate test of a hypothesis.
3. **Can we independently reproduce the reported numbers?** Verify the data flow and numerical calculations using published artifacts, with explicit limitations where private evidence is necessary.

This is an audit, not a new model comparison or a study redesign. A successful audit may find that an implementation is inadequate. Do not silently fix such problems or treat passing software tests as evidence that the theoretical model is valid.

## 2. Motivation from the meeting

Use the December 3 meeting transcript (`GMT20261203-150357_Recording.transcript.vtt`) as the record of concerns. The timestamps below are navigation aids, not formal decisions or verbatim quotations.

| Meeting discussion | Audit question |
|---|---|
| 18:15–19:01 | How were similarity-based and context-dependent composition models actually implemented? Is their weak performance a fair test of the accounts? |
| 23:00–29:03 | What is the relationship between utility, choice probability, accuracy and log loss? Does the outcome-to-task plot concern one consequence or several? |
| 29:05–37:10 | How are pair and additional three-way interactions defined? Does a negative interaction imply that a constituent changes valence? |
| 39:40–45:25 | What information did Luna actually see, when was it revealed, how did the random arm operate, and what are the differences between choice regimes? |
| 45:35–56:23 | What do the information-seeking models compute? Do uncertainty, range, variance, harm and decision value overlap or nest? |
| 57:41–1:03:23 | How do the independently measured Study 1 and new Study 2 evaluations enter information-priority predictions? What controls were actually collected? |

The meeting also proposed new analyses. Defer those to work packages 2 and 3: consequence-count performance, context-dependent effects and valence reversals, additional calibration models, direct evaluation-to-request relationships, stakes × likelihood plots, new uncertainty intervals, and an omitted-stakes/likelihood control. This audit may inventory the necessary inputs and identify blockers, but must not execute these as confirmatory extensions.

## 3. Sources and preservation

Start by inspecting live Git refs, rather than assuming a branch is current. Record exact commit IDs, relevant artifact SHA-256 hashes, environment and dependency versions. Known historical checkpoints (verify, do not blindly assume):

- Study 1 scientific source: `e895121d54608ffc150a8273adacf8b06e967e5b`.
- Study 2 completed run: `a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e`, historically on `study2-second-calibration-review` (PR #1).
- Root README has subsequent editorial changes; use the appropriate historical baseline for preservation verifiers. Do not alter old hashes to accommodate newer README changes.

Read `docs/FULL_STUDY.md`, `docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md`, Study 1 model source, stimulus and comparison manifests, A/B fits, `PUBLIC_PREDICTION_MANIFEST.json`, `PRIMARY_MODEL_PARAMETERS.json.gz`, primary/secondary score tables, and figure generation scripts. Locate files from the actual tree; do not invent paths if they differ.

For Study 2, inspect `experiments/information_seeking/`, the completed `artifacts/information_seeking/main_20261202_v1/` archive, `ANALYSIS_PLAN.md`, `PRIMARY_PREDICTION_SEAL.json`, source snapshot, calibration handoffs, exact prompt branches, frozen menu/trial manifests, all fit and prediction seals, `analysis/` tables, raw audit and public replay certificate. Include the prior calibration acceptance criteria and researcher-authorized exceptions.

Use public aggregate or response-text artifacts whenever adequate. Native provider bodies and ledgers are private and may be unavailable. Do not search for credentials, publish private information, or fabricate access. Distinguish independent checks performed now from historical certificates read from disk.

Create a separate audit branch/worktree and versioned output directory `audits/studies_1_2/<audit_id>/`. Never modify existing stimuli, fits, sealed predictions, results, README or preservation manifests in place. No merge, paid acquisition or publication without researcher approval. Do not invoke a command that constructs an API client or dispatches requests; verify entry points first.

## 4. Workstream A — Study 1: preference composition

### A1. Reconstruct design and provenance

Document six base activities, 12 consequence dimensions, positive/negative realizations, triplet selection, absence coding, exact crossing and deduplication. Reproduce the count reconciliation (4,608 factorial memberships → 4,164 unique tasks, including 6 base, 432 singleton, 1,782 double and 1,944 triple tasks). Distinguish unique task nodes from observed pair edges, oriented cells and repeated responses. Reconcile planned/valid/invalid counts with the original run and reserved comparison sets; identify the 74,511 reserved responses used in the main score table. Report exactly how task IDs, outcome IDs, position/order and response labels map to records.

Build a provenance diagram from atomic outcome text to standalone measurements (A), baseline/singleton measurements (B), frozen composition predictions and composition observations. Verify separate scales, anchors, whether no-change is zero by convention, fitted position terms, comparison graph connectivity, regularization, optimization objective and uncertainty estimation. Explain the exact A-to-B transfer map including intercept treatment for absent effects. Do not use rounded coefficients in replay.

### A2. Model cards for every reported family

Inventory all primary variants and separately trained secondary variants. Provide a machine-readable registry and a short researcher-readable card per family; list every variant even if several share equations. Reconcile the reported 39 primary variants with the 40-row score table (identify the additional row from code, not by assumption). Each card includes:

- The theoretical claim and operationalization; whether it actually tests the claim.
- Exact mathematical equations with defined symbols, units, shapes and intercepts; translate each equation into plain language.
- Actual input fields, preprocessing, feature extraction, pooling, missing-feature handling, normalization and feature dimensionality.
- Learned versus independently measured versus fixed parameters, fit objective, regularization, hyperparameters and selection procedure.
- Exact fit source, source file/function/line range pinned to a commit, training data and holdout boundaries.
- Prediction rule for known baselines/singletons versus unseen compositions, option-position handling, probability link and metric computation.
- Assumptions, blind spots, and what a poor held-out score does and does not establish.

Cover at least: raw additive singleton increments; weakened sum; mean; calibrated standalone outcome transfer (including all-node sensitivity); experimental indicators; lexical features; static/contextual word/token embeddings; generated semantic propositions; whole-task embeddings and nearest-neighbor/kernel/ridge approaches; constant, count, length and order baselines; secondary factorial interactions and nonlinear semantic models.

For similarity models, state embedding model/version if recorded, whether representations are full task text or extracted features, exact similarity/distance metric, kernel/bandwidth, neighbor selection, training nodes, extrapolation behavior and whether task lengths/consequence count confound the representation. For context-dependent models, identify whether interactions change a constituent's contribution, model whole-task residuals, or only approximate context via a flexible regression. State clearly if a theoretically motivated contextual evaluation mechanism was never implemented. Do not substitute a new model for the archived one.

### A3. Explain measurement and scoring

Use the actual Bradley–Terry likelihood and position coding, not generic textbook defaults. Explain why utility zero and scale are anchored conventions; why a larger utility difference makes a choice more probable; and why log loss penalizes confident incorrect probabilities, not utility-rank error directly. Trace the difference between raw addition and calibrated transfer. Verify that the all-node sensitivity differs in how known singleton nodes are predicted, not necessarily the composed-task rule.

For pair and extra three-way interactions, write the exact fitted contrast. For example, if implemented as a difference of differences, verify the corresponding four/eight terms and signs from source. Explicitly separate interaction in overall utility from a claim about any constituent changing valence. Audit the original interaction aggregation and uncertainty calculations, not a new subgroup analysis.

### A4. Worked examples and replay

Select deterministic examples before inspecting their prediction residuals (e.g. lexicographically first complete factorial family with a nonzero comparison margin, plus an archived README example where available). Use real IDs and texts. Include:

1. A standalone outcome comparison and its fitted probability.
2. A base task, single consequence and composed task, showing numerical increments and the full-precision transfer map.
3. A held-out pair in both orders, showing raw addition, weakened addition, averaging, calibrated transfer and at least one similarity/semantic model through predicted probability and observed counts.
4. One actual pair and one three-way interaction, including the terms that produce the published contrast.

Produce a readable calculation ledger (CSV/JSON and Markdown), with intermediate numbers and the source of each value. For high-dimensional models provide compact summaries plus exact saved vectors/coefficients or reproducible extraction from the archived artifacts; do not print thousands of dimensions in the report.

Run the appropriate existing offline verifiers on their recorded baselines. Independently recompute the critical A/B choice link, composition probability and log-loss examples without calling the production prediction function; use public counts to reproduce representative score rows and reconcile the full score bank using the official verifier. Check edge orientation, response weighting, ties and invalid exclusions. Explain the primary held-out compositions versus secondary reserved pairs among already-seen task nodes. Check for overlap/leakage at the correct unit; do not claim unseen-task generalization from a held-out edge alone.

## 5. Workstream B — Study 2: feature prioritization

### B1. Verify what participants (model calls) actually saw

Reconstruct the complete menu and trial crossing from frozen artifacts: ten consequence pairings, two realization bundles, two activity bundles, each consequence's independent binary stakes and likelihood factors, six category orders, forced/optional regimes, self/random revelation arms and six matched repetitions. Verify 640 menus and 92,160 planned trials, and distinguish requests from trials and valid endpoints. Trace shared draws, category assignments, A/B order and reveal branch mapping.

Print exact sent or publicly reconstructed prompts for an actual matched example covering:

- Self-selected, forced: initial menu, valid category request, subsequent reveal and choice prompt, including conversation messages/roles.
- Self-selected, optional: same menu/draw, decline availability.
- Randomized, forced and optional: assigned category and final prompt, with no fabricated acquisition response.

Show what is known and unknown at each step, the complete possible realizations/probabilities, independent hidden draws, and the exact two realized values revealed. Check no hidden realization is leaked to the acquisition prompt, and that the actual branch corresponds to the selected/assigned category. Verify probability order and activity probabilities from code. Verify whether context histories differ between arms and describe the causal scope: randomized assignment permits intention-to-treat analyses within that arm; self-selection is not randomized, and arm differences may reflect conversation context.

Document controls accurately. Same nominal stakes/likelihood cells exist; they are not equal measured utility cells. Check the absence/presence of a separate uniform-probability or omitted-stakes/likelihood experiment against the frozen manifest. Do not imply these were run merely because proposed in a PRD. Identify whether any figures are schematic rather than exact prompt examples.

### B2. Trace the utility bank

Create an outcome-level source map linking each reused Study 1 realization to its archived ID, text, utility, singleton values and scale, and each new realization to independent calibration records. Include neutral descriptions, activity utilities, decline and common/separate choice links. Reconcile all calibration target counts and exceptions. Explain the difference between nominal magnitude and measured utility range. Describe saturation, informative-anchor failures, regularization, the two task-specific stakes-ratio failures, neutral wording effects and bridge-scale transport assumptions.

Document the probability calibration chronology and the restricted researcher acceptance: 80/80 on the main profiles under revised comprehension wording, failed generalization on novel asymmetric profiles and failed frozen calculation-format gate. Do not conflate comprehension prompts with actual main prompts. Verify no calculation reminder/scaffold was inserted into the main trials. Describe approximate modular uncertainty, frozen posterior/link draws and what uncertainty is conditional on or omitted.

### B3. Exact information-policy model cards

Document all archived point-estimate and primary uncertainty-aware model variants. For every predictor provide the exact formula, units, scaling, orientation, conditioning assumptions and code location; give a worked value for an actual menu. In particular:

- Fixed category and display position: reference category, coding, coefficient fit, and whether probabilities depend on which alternatives are offered.
- Utility range, variance, entropy, and probability that independently drawn realizations differ: define distribution and aggregation over A/B, including activity.
- Harm: exact neutral reference, treatment of positive/negative values, probability weighting and aggregation. Do not equate harm with a category identity or arbitrary anchored utility zero.
- Exact VOI: prior best expected evaluation, conditional expected evaluations given both revealed states, feasible options, probability of each reveal pair, and averaging of the improved decision. Verify handling of decline, ties, and unrevealed states.
- Combined/nested variants: enumerate actual input columns, not just their verbal names; distinguish predictors that are not included from those that are.
- Final-choice prediction: separately calibrated link, position term conversion, decline utility and uncertainty averaging. Explain differences between information-policy fitting and final-choice models whose parameters remain frozen.

For reference, derive the idealized VOI identity as a check (not a substitute for actual implementation): if A and B are independent, identical prior, additive and forced, and X is the utility contribution revealed for each, VOI = E|X_A−X_B|/2. For three equally likely utility values, this equals 2/9 of their range. For a symmetric support −s,0,+s with total nonneutral probability p, VOI = s p(1−p/2). State conditions under which these identities fail, e.g. decline, asymmetric priors or nonadditive evaluation. Verify exact enumeration independently for a real menu, not merely this special case.

Record the actual model equations for softmax, ridge penalty, standardization and marginalization across calibration draws. Verify that probability averaging is not the same as softmax of averaged features. Check that policy coefficients are learned only from training menus while constituent utility, link and decline estimates are frozen; reconcile 14 outer folds, training-only standardizers, 32-draw primary fit and 128-draw prediction sensitivity (verify against source). Document the point-estimate and composition/neutral/link sensitivity settings. Distinguish uncertainty over utility estimates from uncertainty about possible outcomes.

### B4. Assess theoretical overlap, without new model fitting

Create a conceptual and algebraic overlap map: category vs category+VOI nesting; entropy vs realization-difference probability equivalence on this inventory; restricted uniform forced VOI/range proportionality; range/variance and harm as possible proxies rather than automatically separate mechanisms. Verify claimed exact equivalences using the frozen feature bank and numerical rank or column-space checks (with intercept/category coding and stated tolerance); if not exact, report the discrepancy. Use existing recovery outputs to establish which comparisons were distinguishable and which were not. Record the effects of ridge coordinates and training standardization where relevant.

A small structural feature-collinearity diagnostic is allowed solely to verify identifiability claims; defer full predictor-correlation plots, exploratory regression and new model fits to work package 3. Do not infer that VOI is a unique psychological mechanism because a model scores better. Clarify that the combined model's positive VOI coefficient and incremental held-out performance support predictive relevance, not direct evidence of a shared internal representation.

### B5. Worked numerical examples and replay

Choose actual menus deterministically from the frozen inventory before examining their behavior: one complete matched low/high × rare/frequent family with all relevant arms/regimes, and one menu for which the optional and forced VOI computations can be compared. Report exact IDs, category order and source utility values. A documented deterministic selection based on predictor structure (e.g. nonzero outside-option effect) is allowed; never select on fit residuals.

For at least one menu, provide:

1. The three possible realizations of each offered attribute and all stated probabilities.
2. Standalone values, mapped/task-specific increments, neutrals, activity and decline.
3. Prior expected utilities of A and B, and the prior optimum in forced and optional regimes.
4. For each candidate revelation, enumerate all nine joint revealed state pairs, their probabilities, conditional expected values, optimal decision and resulting VOI. Show how the other hidden attributes are integrated out (all legal states, not the actual hidden realization).
5. Range, variance, entropy, difference probability and harm for each candidate. Demonstrate one frozen fit's training means/scales, coefficients, logits, normalized predicted category probabilities and held-out log loss. Include uncertainty-aware averaging using the exact draw IDs; show point-estimate example separately for comprehension.
6. The actual observed acquisition counts and at least one final-choice branch, with fixed-link predicted probabilities and valid/missing response disposition.

Build a small independent reference calculation using direct enumeration and stable softmax/logistic functions; do not call the production feature/VOI/prediction helpers for the reference. Compare outputs against the frozen arrays with explicit tolerances. Run the existing public main verifier (`python -m experiments.information_seeking.main_verify` if present and safe) and reconcile 1,680 fit/prediction cases and 208 final-choice score rows, reported theoretical comparisons and factorial contrast definitions. Verify actual fit convergence flags and train/test boundaries. Inspect at least one secondary transfer fold and document its limitations.

Audit missingness: 46,079/46,080 valid primary acquisition responses, one acquisition server error, 428 invalid forced final answers concentrated in identical revealed-code trials, 380 exactly “Indifferent,” and the failed forced/self 99% cell gate. Verify counts and denominators from records; do not recode invalid outputs, refit choice links or conduct the planned downstream diagnostic analyses. Report conditional-on-valid final-choice scores and why below-50% accuracy can coexist with log loss below uniform (including actual tie and accuracy conventions). Do not claim this establishes a functional dissociation.

## 6. Figure and table provenance (both studies)

Create a figure registry for every scientific plot and main table in both README sections and researcher handoffs. For each entry record source script/function/commit, data files and columns, filters, numerator/denominator, aggregation and weighting, error bar/interval definition, model setting, split and unit of inference. Include whether the figure is illustrative, descriptive or held-out predictive. Identify figures without uncertainty intervals and document the correct unit for future intervals; do not add new inferential plots yet.

Regenerate existing figures into the audit directory where possible without new model calls. Compare plotted numerical arrays or exported source data (pixel identity not required); explain style-only differences. Where the original plot cannot be recreated, state what input or script is missing. Check README claims against their numeric source. Highlight any mismatch rather than silently editing it. In particular, explain the single-consequence scope of the outcome-to-task transfer figure and the availability-adjusted denominator of the information-request figure.

## 7. Deliverables

Recommended structure; adapt to repository conventions, record deviations:

```text
audits/studies_1_2/<audit_id>/
  README.md                      # Start here; concise findings and navigation
  AUDIT_REPORT.md                # What was implemented, fidelity, discrepancies
  STUDY1_METHODS.md              # Equations, design, measurement, model cards
  STUDY2_METHODS.md              # Exact procedure, utilities, model cards
  WORKED_EXAMPLES.md             # Human-readable numeric calculations
  PROMPT_WALKTHROUGH.md          # Exact prompts/roles, reveal mapping, source IDs
  MODEL_REGISTRY.csv              # All variants, equations/locations and parameters
  CLAIM_EVIDENCE_MATRIX.csv       # Claim, evidence, scope, status, next action
  FIGURE_REGISTRY.csv             # Data and rendering provenance
  SOURCE_MANIFEST.json            # Commit, artifact hashes, environment
  AUDIT_RESULTS.json              # Machine-readable check outcomes and tolerances
  DISCREPANCIES.md                 # Severity, impact, reproduction, proposed fix
  RESEARCHER_TEACHBACK.md          # Questions and worked answers
  SCRATCHPAD.md                   # Chronology, decisions, assumptions, failed checks
  evidence/                      # Numeric ledgers, exact IDs, read-only replay logs
  figures/                       # Recreated existing plots, not new analyses
  verify_audit.py                 # Independent reference checks; no network/API
  tests/                         # Positive and negative regression checks
```

The root audit README should fit roughly two pages, lead with the important findings, and link to detail. Use tables for comparison, not long lists of file names. The detailed methods should be suitable as the basis for a paper methods section. Include exact formulas and numerical examples before interpreting results. A code citation must point to the pinned source, not to an agent-generated explanation.

The claim-evidence matrix must classify claims as **verified**, **partially verified**, **not supported by the implementation**, or **unverifiable with available artifacts**. Separate software correctness, statistical evidence, theoretical fidelity and mechanism identification. Every unresolved issue needs a concrete next action and a classification: blocks interpretation, qualifies interpretation, or documentation-only. Identify whether it belongs to work package 2, 3, or later experimental work.

The teach-back should let a researcher explain: how independent outcome values become task predictions; why calibrated addition and weakened addition are not the same explanation; what the similarity and context-dependent models actually learn; how a particular menu yields VOI; how VOI differs from range, variance, entropy and harm; what is learned on training menus; what randomized revelation permits; and why final-choice performance remains uncertain. Include short questions with answers and a real calculation that can be repeated manually.

## 8. Acceptance criteria and test strategy

Before running the audit, freeze the source inventory, deterministic example selection rule and numerical tolerances. Use exact equality for IDs, categorical counts and labels; use float64 comparison with an initial absolute tolerance 1e-9 and relative tolerance 1e-7 for directly replayed stored calculations (justify a different tolerance before comparing if archived precision or optimizer nondeterminism requires it). Report maximum discrepancies, not only pass flags. For rerun optimization, compare objective and predictions rather than requiring bit-identical parameters when nonidentifiability permits equivalent fits.

Required checks:

- [ ] Both study inventories and response denominators reconcile; no missing/extra IDs are concealed.
- [ ] Every reported model family and variant is mapped to exact source, objective, inputs, fitted/frozen parameters and evaluation partition.
- [ ] Real worked examples trace from stimulus through utilities to probability and score; independent reference code reproduces archived calculations.
- [ ] Exact main prompt sequence and legal reveal branches are verified from available artifacts; reconstruction versus native sent text is labeled.
- [ ] Claimed nesting/equivalences and key VOI identities are checked algebraically and numerically.
- [ ] Existing replay commands run offline or a precise blocker is documented; historical certificates are not presented as new executions.
- [ ] Every main figure/table has source provenance and its interpretation/denominator is documented.
- [ ] Known calibration, missingness, uncertainty, scale and causal-scope limitations are retained.
- [ ] Existing artifacts unchanged; no new model calls, no publication or merge.
- [ ] Test suite includes deliberately swapped A/B labels, leaked reveal value, wrong neutral reference, held-out row in training standardizer, incorrect probability sum and perturbed utility/score. Demonstrate audit detects these in synthetic copies, never corrupt the archive.

Passing the audit means the implementation is understood and evidence is traceable, not that every scientific hypothesis is confirmed. A verified discrepancy is a valid audit outcome. Never relax tests or silently rewrite previous results.

## 9. Execution order and stop condition

1. Inventory sources and pin versions; produce a short audit plan and evidence map.
2. Trace Study 1 design, measurement, all models and figures; run independent examples and replay.
3. Trace Study 2 prompts, utility bank, policy models, exact VOI, final-choice predictions and figures; run independent examples and replay.
4. Review theoretical fidelity and overlap, reconcile claims and record discrepancies.
5. Produce final report, teach-back, tests and prioritized handoff to work packages 2 and 3.

Stop at researcher review. No further calibration, new acquisition, model retuning, new hypothesis testing or README changes. If an issue requires new data, a missing private archive or a materially different model, document it and propose a separate task. The final handoff should identify the three most consequential uncertainties, what is now resolved, and which analyses should follow. Include commands to rerun the audit and results of checks actually executed.
