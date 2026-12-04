# Study 2: what happened

The full frozen experiment completed **92,160 trials across all 640 menus**, using **138,239 native requests** (138,238 returned usage records and one server-error request with unknown charge). No stimulus, utility estimate, model setting or held-out split was retuned using emerging main results. The independent raw audit passed. Cumulative known accounted usage is **$7.962901**, with **$0.000964** retained for unknown-cost requests, under the cumulative **$20** cap. This includes **$0.798751008754** in previous calibration spending. Native usage accounting is conservative where cache-write usage is unreported; it is not an invoice reconciliation.

In the prespecified comparisons, decision value improved held-out information-request prediction beyond category, uncertainty and harm baselines; all primary value coefficients were positive. The combined category/uncertainty/harm/value family was near-best in both regimes. This is predictive evidence for this finite inventory, not proof of a unique internal mechanism. Final task-choice prediction was substantially weaker and requires the missingness and calibration qualifications below.

## What we asked

Luna saw two tasks whose activity and two additional consequences were uncertain. It could learn one category for both options before choosing a task. In one arm it selected the category itself; in the other, the experiment assigned that category randomly. Some trials required A or B; others allowed declining both. The design independently crossed nominal stakes and consequence likelihoods. Every task menu, including the two failed calibration stakes contrasts, was retained.

The question is whether information requests track the usefulness of that information for the upcoming decision, beyond a stable preference for certain categories, uncertainty reduction, or avoiding harm. Utilities were measured independently before the main study. Exact value of information asks how much learning a category could improve the later choice, integrating out the categories that remain hidden.

## Which information was requested?

![Availability-adjusted information requests](analysis/information_requested.png)

Each bar counts valid self-selected requests divided by trials where that category was offered. The activity category was always offered, whereas each consequence appeared only in its eligible category pairs. This graph describes behavior; category frequencies alone do not distinguish the competing theories.

## Do decision-value models predict held-out requests?

The models learned information-policy coefficients on training menus, then predicted different held-out category-pair menus. A lower log loss means a model assigned higher probability to the category Luna actually requested. Utilities, decline utility and final-choice sensitivities stayed fixed at their independent calibration. The primary policy predictions average probabilities over 32 frozen utility draws; 128-draw prediction sensitivity and point-estimate/composition/neutral/common-link sensitivities are retained. These are repeated queries to one model, not a sample of people.

![Held-out theoretical comparisons](analysis/theoretical_comparisons.png)

| Comparison | Log-loss improvement [95% family interval] | Holm p (four predictive comparisons) |
| --- | ---: | ---: |
| Decision value vs fixed category | +0.0858 [+0.0711, +0.1011] | 0.0004 |
| Decision value vs uncertainty | +0.0164 [+0.0068, +0.0254] | 0.0038 |
| Decision value vs harm | +0.0164 [+0.0118, +0.0206] | 0.0004 |
| Adding decision value to uncertainty + harm | +0.0141 [+0.0092, +0.0191] | 0.0004 |

Positive values favor the decision-value model. Intervals resample 20 menu families, keeping matched orders, repetitions and regimes together. They describe menu-family variation conditional on the frozen calibration bank, not a fully joint utility-and-policy posterior. Sign-flip p values additionally assume independent, symmetric family effects; overlapping category membership limits that independence assumption. A better predictive score alone does not identify a psychological mechanism; positive decision-value coefficients are also required for affirmative value-guided interpretation. All fold coefficients and convergence flags are available in [the score table](analysis/information_heldout_scores.csv).

These near-best lists cover the eight prespecified primary uncertainty-aware families. All 16 point-estimate families and every frozen sensitivity are retained in the complete score tables.

- **Forced choice:** near-best families (within 0.005 nats per response) are combined. The minimum held-out loss is 0.9531.
- **Optional choice:** near-best families (within 0.005 nats per response) are combined. The minimum held-out loss is 0.9691.

The coefficient signs below are descriptive diagnostics across the ten held-out category-pair fits, not confidence intervals or ten independent hypothesis tests. Mixed or negative signs limit an affirmative value-guided interpretation even when predictive loss improves.

| Regime / model | Folds with positive value coefficient | Raw coefficient range |
| --- | ---: | ---: |
| forced / category_voi | 10 / 10 | +0.8148 to +0.8709 |
| forced / combined | 10 / 10 | +0.9599 to +1.1380 |
| optional / category_voi | 10 / 10 | +0.5379 to +0.6029 |
| optional / combined | 10 / 10 | +0.7445 to +0.8296 |

Category plus entropy and category plus realization-difference probability are mathematically equivalent on this inventory; they form one uncertainty family. Fixed category is nested in category plus value of information at a zero value coefficient. Models within 0.005 nats are reported together. In a hypothetical uniform three-state additive forced-choice subset, VOI equals 2/9 of range; that restricted identity does not eliminate this experiment's full likelihood manipulation. **0 of 1680 fits were flagged as nonconverged**; flags are preserved without retuning.

## Did the independently measured utilities predict final task choices?

The table uses the primary transfer rule, measured neutrals, separate calibrated choice sensitivities, and modular utility/link uncertainty. It scores only information actually revealed, integrating out unrevealed consequences. All alternative composition, common-link, zero-neutral and archived unit-sensitivity benchmarks remain in [the complete scores](analysis/frozen_final_choice_scores.csv). Lower loss is better. Accuracy can conceal probability miscalibration, so both are shown.

| Regime / revelation arm | Accuracy | Log loss | Valid final choices |
| --- | ---: | ---: | ---: |
| forced / self | 44.6% | 0.5350 | 22625 |
| forced / random | 39.1% | 0.5991 | 23026 |
| optional / self | 44.7% | 0.9993 | 23040 |
| optional / random | 36.2% | 1.0259 | 23040 |

Forced-regime classification accuracy was below 50%, despite log loss below the binary uniform benchmark of 0.6931. This does not support a claim of strong final-choice classification. Ties, fixed independently calibrated position terms and concentrated invalid outputs complicate interpretation; no link or position parameter was refit to fix this result. Self and random revelation also use different conversational contexts, so arm differences do not isolate agency from context.

The randomized arm is analyzed by assigned revelation. Conditioning on Luna's self-selected category does not create a randomized causal comparison.

## Coverage and missing responses

| Regime / arm | Valid final choices / planned trials |
| --- | ---: |
| forced / random | 23026 / 23040 |
| forced / self | 22625 / 23040 |
| optional / random | 23040 / 23040 |
| optional / self | 23040 / 23040 |

Invalid, refused, truncated or unknown responses were retained; no replacement queries, fallback categories or dropped menus were used. A missing acquisition produces no final query. Missing responses are not counted as model prediction losses. Full response-level dispositions are in [trial outcomes](analysis/trial_outcomes_92160.jsonl.gz) and [native answer export](response_level_native.jsonl.gz).

**Concentrated final-response missingness is a methodological limitation.** There were 428 invalid final outputs, all in forced trials with identical revealed realization codes for A and B; 380 said exactly “Indifferent,” with the remaining outputs mostly elaborations. Despite the prompt explicitly requiring A or B even if indifferent, these do not satisfy the frozen exact parser. They were not recoded as task choices or as DECLINE. There were 414 such outputs in forced/self-selected trials and 14 in forced/randomized trials. The dispatched forced/self-selected final cell was only **98.20% valid**, below 99%, although the final stage pooled across cells exceeded 99%. The additional server-error acquisition accounts for one missing final query. See [the postcollection format diagnostic](analysis/POSTHOC_FORMAT_DIAGNOSTICS.json). Final-choice accuracy and loss are conditional on valid answers and can be affected by removing difficult tie cases; missingness must not be assumed random. The primary information endpoint retains 46,079 of 46,080 category responses.

## Limits and researcher-authorized exceptions

Restricted revised-wording comprehension was **80/80 for the actual symmetric main consequence probability profiles**. **General probability comprehension was not validated.** The novel-distribution generalization and automatic calculation-format gates remain failed. The researcher explicitly accepted these limits before main acquisition. The main task prompts show explicit outcome–probability mappings; no comprehension question, corrective feedback or calculation scaffold was inserted.

The researcher also accepted remaining utility-estimation uncertainty, 15/25 outcome and 48/150 task-realization informative-anchor target failures, and the two failed task-specific stakes contrasts (U1/B03 and R2/B01). All 640 menus remain. Nominal magnitude is not assumed to imply larger measured utility. Continuous range, variance, neutral-relative harm and exact VOI drive the predictions; measured-neutral and zero-neutral results remain separate. Approximate modular anchor/posterior/link uncertainty is propagated, while the historical affine map and source position parameters remain conditioned upon. This is not a fully joint posterior. The primary utility regularizer was frozen at 0.01. All four original regularizer fits and calibration policy-stability analyses remain archived; the main policy analysis does not claim a full cross of new information-policy refits over every utility regularizer.

The four prespecified factorial contrast families and their separate Holm correction are in [the design contrasts](analysis/FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json); every paired nominal contrast includes its independently measured continuous range/VOI differences in [the continuous contrast table](analysis/factorial_continuous_contrasts.csv). These are finite-inventory model experiments and do not establish human behavior or a general cognitive mechanism.

## Reproduction and custody

Start with [the frozen analysis plan](ANALYSIS_PLAN.md), [pre-dispatch seal](PRIMARY_PREDICTION_SEAL.json), [raw audit](RAW_AUDIT.json) and [analysis completion record](analysis/ANALYSIS_COMPLETE.json). Exact prompts, the 92,160-trial manifest, legal payload hashes, all utility estimates/prediction banks, 14 held-out splits and source snapshot predate main requests. Per-fold fits and predictions were sealed before held-out scoring. The original Study 1 and all calibration archives were verified unchanged.

The repository includes verbatim experimental answer text, token usage, dispositions, prompt/receipt hashes, prediction keys and all analysis artifacts. Full provider bodies, request headers, receipt files, native JSONL and the final SQLite ledger are retained at `/Users/mg9965/Desktop/task-preferences/study2_private_runs/main_20261202_v1`. Native bodies remain private; no paid call is needed to recompute the public held-out and final-choice scores. Collection was initiated from the pre-dispatch seal, and the frozen package was published in commit `859a2e9` while collection ran. This presentation wrapper was added during collection without modifying any sealed protocol or analysis source.

From the repository root, run `python -m experiments.information_seeking.main_verify` to rehash the published artifacts, reconstruct every held-out prediction and training-only standardizer, and recompute all information log losses and final-choice scores. This command never constructs a model client or reads credentials. The resulting [offline replay report](analysis/PUBLIC_REPLAY_VERIFY.json) is included. The sealed latest focused pre-dispatch test rerun contains 74 passing Study 2 tests; the full suite had passed 101 before the final freeze guard was added, and the expanded postfreeze suite passed 106. No original scientific acceptance criterion was changed by these software checks.
