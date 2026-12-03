# Current Study 2 status: researcher-authorized main acquisition

The researcher explicitly authorized main acquisition on December 2, 2026, accepting restricted probability evidence (80/80 on the actual symmetric main consequence distributions), remaining utility uncertainty, and the two failed task-specific stakes contrasts. **General probability comprehension is not validated.** The broader-generalization and automatic calculation-format failures and all original acceptance criteria remain preserved. This authorization supersedes historical “main disabled” statuses below; it does not convert failed gates into passes.

All 640 menus and both stakes, likelihoods, choice regimes and revelation arms remain unchanged. Final prompts show explicit probability–outcome mappings, with no comprehension questions, feedback or calculation scaffolds. Independent utility and choice-link estimates, all legal prompt branches, 400-draw predictions, 14 held-out splits, theoretical comparisons and the analysis plan are sealed before dispatch. Main responses may estimate training-fold information-policy coefficients only; utilities, design and model settings will not be retuned. Equivalent uncertainty model families and nested category/VOI models are reported explicitly.

The [main acquisition package](../../artifacts/information_seeking/main_20261202_v1/ANALYSIS_PLAN.md) records the exact analysis. Structural, leakage, reproducibility and budget checks passed; 101 tests passed. The full design has 92,160 trials and at most 138,240 calls. Prior cumulative spending is $0.798751008754; estimated total with a 25% main allowance is $15.452293008754. Atomic rolling reservations enforce the cumulative $20 cap, including unknown-cost liabilities. Only counts, technical failures and spending are monitored during collection.

## Historical checkpoints (unchanged)

# Latest Study 2 checkpoint: final probability wording calibration

The [final probability researcher handoff](../../artifacts/information_seeking/probability_wording_final_20261202_v1/RESEARCHER_HANDOFF_FINAL.md) supersedes earlier probability-readiness summaries. Revised wording scored80/80 on the actual main distributions versus64/80 with previous wording, but failed the complete acceptance criteria on two novel families(45/80 and49/80). Independent calculation queries contained correct totals; the frozen parser accepted90/96, with six correctly totaled numbered-list responses documented separately. The parser and failed formal gate were preserved.

All576 planned calls are complete. New usage was0.009181300208USD; cumulative usage is0.798751008754USD of20USD. Main acquisition remains disabled, and all prior utility/stakes failures, stimuli and artifacts are retained. No additional calibration is activated. The exact prompts, response-level data, uncertainty and recommendation are in the linked handoff.

The preceding design and calibration history follows. Older35/40 probability-readiness statements are historical results, not the current matched wording result.

# Current second-calibration review scope

Read the [final researcher review](../../artifacts/information_seeking/round2_independence_audit_20261202_v2/RESEARCHER_REVIEW.md). Aggregate probability validation passed270/280, but40 questions reused a development numerical core; the main-relevant non-neutral question scored35/40, including16/20 evaluative questions. The other240 scored235/240, a post hoc diagnostic rather than a replacement validation gate. Likelihood comprehension remains a review issue alongside the15 A/48 B anchor-target failures and two task stakes-ratio failures. All640 menus and all earlier artifacts are retained. Main acquisition is disabled. Cumulative usage remains0.789569708546USD.

The earlier design/handoff record follows; its aggregate comprehension-pass statements are qualified by this final content audit.

# Study2: which consequences does Luna want to learn about?

Study1 measured how Luna values tasks and their consequences. Study2 asks a different question: when a task is only partly described, does Luna request the information that would most improve its choice? It compares that explanation with fixed category preferences, uncertainty reduction and concern about harmful outcomes. Both forced choice and the option to decline are included, alongside self-selected and randomly assigned revelations.

The supplied640-menu inventory is reused unchanged. The independent calibration has now been repeated to address probability comprehension, saturated utilities and valued neutral descriptions. **Main acquisition has not started.** Read the [researcher report](../../artifacts/information_seeking/round2_20261202_v1/RESEARCHER_REVIEW.md), [design](DESIGN.md), and [interactive stimulus explorer](../../artifacts/information_seeking/round2_20261202_v1/stimulus_review.html).

The probability check passed 270/280. More informative utility comparisons helped, but15/25 standalone and48/150 task targets still missed the two-anchor criterion. Two of 60 task-specific stakes contrasts missed the 1.25 range ratio. All candidates remain retained. The report explains the graphs, the measured-neutral sensitivity, model equivalences and remaining scientific limits in plain language.

Cumulative calibration spending is$0.789570 of$20. The full main run is estimated at$11.7228, or$15.4431 cumulatively with a25% main allowance. Strict worst-case bounds are larger, so a future collector must enforce a rolling cap. These estimates do not activate main collection.

## Reproduce and audit

Use the existing Python environment or install the additive pinned requirements. No paid API calls are made by these commands:

```sh
python -m publication verify
python -m publication.full_consequence verify
OPENBLAS_NUM_THREADS=1 python -m pytest -q tests experiments/information_seeking/tests
node experiments/information_seeking/check_explorer.cjs artifacts/information_seeking/round2_20261202_v1/stimulus_review.html
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.round2.audit --output /path/to/private/round2_archive
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.round2.replay --output /path/to/private/round2_archive
```

The private archive includes all raw responses, cumulative ledger, exact adaptive plans, question partitions, actual paid-source snapshot, original fits, posterior chains and source manifests. The repository retains derived tables, fitted parameters, prediction logs, simulation cases and a hash inventory of private evidence. The original offline design and first calibration remain archived; their failed gates are not superseded by an unqualified pass.

Round2 modules separate collection from offline `uncertainty`, `predictions`, `anchors`, `results`, `stakes`, `diagnostics`, `recovery`, `audit`, `replay` and `review`. Derived generators require a fresh analysis destination with the preserved input plans/receipts and original data; do not overwrite historical outputs. Main dispatch remains disabled. The collector exits without constructing a client if collection is already complete. The next step is researcher review of remaining measurement failures and a prospective prediction freeze, before any main choices.

For another machine, set `STUDY2_FIRST_CALIBRATION` to the preserved first calibration archive and `STUDY1_PRIVATE_CALIBRATION` to the archived Study1 live-v2 calibration directory. Public Study1 source parameters are read from this checkout. Paid credential loading is not used by audit, replay or analysis commands.

Final supplements add category-adjusted recovery(5400 total cases) and decline/choice-link uncertainty. `main_proposal` regenerates the full no-reminder manifest; `finalize` binds its cost and prompt amendment; `prompt_audit` exposes exact calibration questions; `links` and `recovery_adjusted` supply the final uncertainty/equivalence analyses; `finish` binds the final researcher report. Each derived stage preserves earlier versions and requires fresh versioned output. Audit uses ROUND2_VERIFIED_V2.json.


Final probability-wording calibration: [current results](../../artifacts/information_seeking/probability_wording_final_20261202_v1/RESEARCHER_HANDOFF_FINAL.md). Revised wording succeeds on actual main probabilities(80/80), but fails the full preregistered family-generalization criteria. Calculations and answer selection are separate independent query conditions; no scaffolding was used. Main acquisition remains disabled.
