# Study 2: targeted second calibration and researcher handoff

The second calibration is complete. **Probability comprehension passed, utility measurement improved, and main information-seeking acquisition has not started.** The remaining measurement failures are explicit below. All640 candidate menus, the original stimuli, original calibration fits, failed gates and raw responses are retained.

We made6,416 new model requests, all valid, costing **$0.241115**. Together with the first calibration’s$0.548455, cumulative usage is **$0.789570 of$20**. There are no unknown-cost reservations. Accounting uses conservative provider-reported usage, rather than an invoice reconciliation. No main responses were acquired.

Start with the [interactive explorer](stimulus_review.html), [updated estimates](results/utility_estimates_175.csv), [sensitivity summary](results/SENSITIVITY_SUMMARY.json), [focused recovery](recovery/focused_summary.csv), and [acquisition proposal](main_proposal_v2_no_reminder/ACQUISITION_PLAN_AND_COST.json).

## Why repeat calibration?

Study2 asks whether Luna requests the information that its independently measured values say would help it choose. A preference for privacy, a desire to reduce uncertainty, and a desire to make a better decision can predict different revelations. Those comparisons require usable probability descriptions and measured values, including the value of declining both tasks.

The first calibration exposed weak performance on numeric probability questions, saturated preference comparisons and category-specific neutral descriptions that were not valued as zero. Repeated unanimous choices establish an ordering much more readily than a precise distance between utilities. The original results and methodological warnings remain historical evidence; this round supplements them.

## Probability comprehension

The exact original prompts, raw answers and category mappings were inspected. An independent numerical parser re-extracted both probability vectors and reproduced the original25/40 numeric score:16/20 in one category-label order and9/20 in the reverse. Those original questions used category1/category2, **without evaluative feature labels**. Their errors therefore cannot themselves establish interference from financial, privacy or other preferences. Compact tokens such as `probabilities10%,80%,10%` and label-order sensitivity were candidate explanations, not proven causes.

Development crossed percentage, natural-frequency and table formats with abstract distributions and distributions bearing evaluative feature-category names. It included questions about non-neutral frequency, harmful-event frequency and independence, including equivalent numerical comparisons without evaluative labels. Percentage won the predeclared development-only rule:

| Development format | Correct /240 | Abstract accuracy | Evaluative accuracy |
| --- | ---: | ---: | ---: |
| Percentage |238 |100% |98.3% |
| Natural frequency |225 |97.5% |90.0% |
| Table |236 |96.7% |100% |

The selected percentage format then scored **270/280=96.4%** on independently reserved, counterbalanced question families. Abstract questions scored 137/140=97.9%; evaluative questions133/140=95.0%. All four context×label-order strata exceeded 90%; the weakest scored 64/70=91.4%. The pooled one-sided95% lower bound was94.0%, exceeding the 90% criterion. No format was reselected after validation. [Locked criteria](ACCEPTANCE_CRITERIA.json), [raw-derived validation](COMPREHENSION_VALIDATION.json), and [numeric-key replay](NUMERIC_KEY_REPLAY.json) preserve the checks.

![Development and independent validation accuracy](figures/probability_comprehension.png)

This supports this selected presentation on this question bank. It is not proof of general numerical competence or fully understood task lotteries. The evaluative subgroup only just met its95% threshold and retains an order imbalance. Evaluative questions used category names rather than complete consequence descriptions; shared numerical vectors across repeated calls also limit question-level generalization. The binomial interval is conditional on these repeated calls, not a population of independent people or novel prompt families. The first and second banks differ, so their accuracy difference is not a randomized causal estimate of the formatting change.

No corrective feedback, training or extra comprehension reminder is added to main prompts. The existing task definition still states its probabilities and causal independence. The original renderer already uses percentages. The final main proposal removes the legacy standalone comprehension reminder; all stimuli, draws, factor levels and final reveal conversations are reused unchanged. The preceding prompt version is preserved.

## Utility estimation and saturation

We added680 standalone-outcome and4,736 task comparisons. Adaptive probes used nearby existing Study1 or already measured Study2 anchors, with matching activity for task anchors. At most three new distinct brackets per target and predeclared informative-pair top-ups were used. Previously saturated pairs were not selected for new probes. Every original observation remains in the updated fits; invalid original responses remain raw and are not converted to losses.

**10/25 standalone targets and102/150 task targets met the locked two-informative-anchor requirement.** This includes five standalone and30 task neutrals. The other15 and48 targets are retained and flagged. All targets now have observed directed win and loss paths to fixed anchors, so none has an open likelihood direction according to the graph check. This is useful progress, but does not waive the two-anchor target or prove precise cardinal measurement.

![Targets meeting the informative-anchor requirement](figures/utility_information_gates.png)

Pooling exact pairs, informative comparisons increased from 3 to23 for standalone outcomes and39 to234 for task values. Many original saturated cells remain in the combined data:155/202 oriented standalone cells and823/1,230 task cells are still unanimous. We did not discard them or continue sampling them to manufacture precision. Relative to the original fits, mean absolute target changes are1.97 A-logit units and1.72 B-logit units; maximum changes are4.17 and8.53. See [saturation comparison](results/saturation_comparison.csv) and [all 175 estimates](results/utility_estimates_175.csv).

Four regularization strengths(.001,.01,.1,1) were retained. At each strength, two posterior chains retained1,000 draws each after 300 burn-in draws. Every chain bank passed the frozen diagnostics: maximum Rhat<1.004 and minimum effective sample size>976. These are diagnostics of sampling the specified proper-prior model, not validation of its measurement assumptions. Full traces, parameter lists and interval outputs are preserved.

Unpenalized per-target **conditional** likelihood intervals hold the other free utilities fixed. They are not full nuisance-optimized profile confidence intervals. Directed graph bounds and joint regularized posterior draws complement them. This limitation is reported rather than calling conditional intervals full joint likelihood uncertainty.

Existing Study1 utility anchors are fixed in the primary fit. A separate100-refit sensitivity propagates archived A and joint B→D bootstrap variation, then translates400 conditional draws by the refitted mean shifts. This is an approximate modular sensitivity, not a fully joint posterior: it does not update curvature at every source draw, and holds the archived affine map and independently calibrated observation links fixed. Archived bootstrap uncertainty can itself understate saturated source uncertainty. All such outputs are labeled. The first calibration’s bridge result—sharper A responses(slope2.584) and near-unit B responses(.956)—remains an unresolved scale/occasion transportability warning.

## Measured neutrals and stakes

The category-specific descriptions are unchanged. Primary transfer predictions use the empirically measured neutral values through the exact historical affine map; singleton predictions use activity-specific measured neutral increments. True omission remains zero. The original zero-neutral model remains a sensitivity analysis. For weakened-sum and mean composition, neutral contributions are added separately and normalization counts only non-neutral active effects. This keeps the original active-count operationalization explicit rather than treating a stated neutral as missing.

Standalone neutral estimates relative to the generic A no-change reference are approximately−.045(finances),+3.695(privacy),−.186(decision control),−1.820(beliefs), and+.125(workload). They are neither assumed interchangeable nor tested against a retrospectively chosen equivalence margin. [All35 controls](results/neutral_estimates_35.csv) include intervals and regularizer sensitivity.

![Measured values of category-specific neutral descriptions](figures/measured_neutrals.png)

All **10/10 standalone** low/high three-state ranges meet the unchanged1.25 ratio and80% positive-difference criteria at the primary regularizer. Separately, **58/60 activity-specific singleton** ranges meet those criteria, stable across all four regularizers. The two retained failures are finances bundle1 in B03(ratio1.212) and workload bundle2 in B01(ratio1.236). Both have positive range differences, but their point ratios fall short of 1.25. Larger nominal magnitude was not used as evidence of a larger utility range. The [standalone](results/stakes_validation.csv), [60 task-specific contrasts](results/singleton_stakes_validation_60.csv), and [archived-anchor sensitivity](results/stakes_anchor_sensitivity.csv) remain available.

## Updated predictions for all 640 menus

For every menu, four composition rules and both neutral assumptions, we recomputed prior expected utilities, all conditional expected values, realized utility ranges, variance, entropy, probability that A/B realizations differ, neutral-relative harmful-value summaries and exact decision-relevant VOI. Forced and optional choice retain both common and separate independently calibrated choice sensitivities and their fitted decline utilities. Decline is not equated to a zero baseline. The separate fit retains forced sensitivity0.3031, optional sensitivity0.2792 and decline utility−1.3580; the common fit retains sensitivity0.2851 and decline utility−1.3462. [Exact retained link parameters](results/choice_links_retained.json) include the position terms and source hashes. Final-choice predictions preserve the calibrated position terms.

Exact VOI integrates all 27 possible option states and all nine ordered reveal pairs, without using future hidden draws.400 joint utility draws per regularizer produce VOI intervals and probabilities that each category would be optimal to reveal. These are uncertainty in a theoretical prediction, not observed information-seeking frequencies. The replay independently reproduced all 15,360 primary point/neutral/model/regime prediction cases using the scalar integrator, with zero numerical difference, and reproduced saved-draw propagation.

Under primary transfer predictions, measured versus zero neutrals change the optimal-category set for **0/640 forced** and **12/640 optional** menus. This does not make neutral values irrelevant: expected values, decline decisions and nonlinear alternatives may still change. Across regularizers, optimal-category sets change for **56/640 forced** and **51/640 optional** menus. Conditional utility uncertainty leaves the best category below80% certainty in14 forced and11 optional menus; approximate archived-anchor propagation increases those counts to24 and27. These review diagnostics do not exclude any menu.

[Menu diagnostics](predictions/menu_diagnostics.csv), [policy uncertainty](predictions/policy_uncertainty.csv), [regularizer sensitivity](predictions/regularization_policy_sensitivity.csv), [final choice predictions](results/final_choice_predictions.jsonl.gz), and [diagnostic disagreements](results/diagnostic_menu_disagreements.csv) preserve the computations. A descriptive flag identifies menus where an entropy- or harm-prioritizing rule would lose at least.1 B-utility relative to VOI and the primary VOI-best category has at least80% posterior support. It is a review aid, not a newly relaxed gate or a downselection rule. Harm is defined relative to each category’s measured neutral, not by whether an arbitrary utility gauge is negative; activity has no separately stipulated harm feature in this comparison.

## Recovery: prioritize theoretical comparisons, retain equivalence

The new simulation bank contains **3,000 cases**:50 seeds×three signal strengths×five generators×four measured-input settings. It uses empirical utility inputs, not invented high-stakes multipliers. Settings are measured-neutral forced, measured-neutral optional with separate/common links, and zero-neutral optional. Six category-display orders and six acquisition repetitions are represented. Five rotating held-out blocks of two complete category pairs keep every menu variant and order grouped; train-only standardization prevents held-out scaling leakage.

At the prespecified moderate signal, **fixed category versus VOI, entropy versus VOI, and harm versus VOI each recovered100% of clearly separable simulated cases in both primary regimes**, exceeding the 80% target. This is recovery under the specified measured point inputs, independent-call simulation and policy strengths, not a guarantee under every uncertain utility draw or evidence that Luna actually follows VOI. Weak/strong settings and common/zero-neutral sensitivity scores are retained. Full fitted parameters, score vectors, seeds, population gaps and near-best sets are saved in [recovery](recovery/SUMMARY.json).

We do not force a unique winner among nested or indistinguishable policies. Category+VOI contains category and VOI as limiting cases. For forced equal-probability additive three-state categories, VOI is exactly2/9 of the utility range, so range and VOI policies are equivalent after scaling. Entropy is constant across uniform three-state categories. In the complete rare/frequent design, range and VOI can differ; entropy and A/B-difference probability may remain close. Predictive families within.005 held-out log loss are reported together. The earlier exact-family recovery failures remain in the historical archive rather than being overwritten by the focused successes.

## Acquisition proposal and review decision

Retain the complete grid:640 menus×six orders×two regimes×two revelation arms×six matched repetitions=92,160 trials. Self-selection contributes46,080 category requests; all 92,160 trials contribute a final choice, totaling138,240 planned calls. Random revelation stays balanced and independent of hidden states. Keep both stakes and likelihood manipulations, invalid responses and all matched-draw clusters.

The revised rendered-prompt estimate is **$11.7228** for main calls with 64 output tokens reserved each. A25% main allowance gives$14.6535, or **$15.4431 cumulatively**, within$20. The much looser UTF8/cache-write worst-case reservation bound is about$129.40, so estimated affordability is not a guarantee of completing all calls under the cap. A future reviewed collector must reserve per request, settle actual usage and stop safely before the cumulative limit; no batch-wide claim of guaranteed affordability is made. No main dispatcher is activated by this proposal.

**Main remains blocked at researcher review.** Probability gates and the focused theoretical recovery gates pass, but15 standalone and48 task information targets remain unmet, two task-specific stakes ratios fail, and source-scale/uncertainty limitations remain. We have not relabeled a failure, removed a condition, or treated adequate budget as scientific acceptance. A further narrowly targeted measurement amendment would require prospective criteria and review; additional calls beyond this round’s locked three-bracket limit were not silently added.

Before main acquisition, accept or resolve those issues explicitly, then freeze all singleton-derived parameters, priors, utilities, model families, grouped splits, exact menu and final-choice predictions and prompt hashes **before any main preferences or information choices**. The current [prediction manifest](predictions/REVIEW_PREDICTION_MANIFEST.json) is review-only, not a main prediction seal.

Probability validation did not fail, so the conditional equal-probability comprehension pilot was not triggered. If non-uniform probability comprehension later proves unreliable, an equal-probability stakes study is conceptually separable: it can test stakes/category prioritization, but cannot test likelihood sensitivity, entropy distinctions or VOI-versus-range under the additive identity. This would be an explicit additional protocol, retaining the original640 candidates, not a silent replacement. Current utility and stakes failures would still need acceptance; the present evidence does not authorize that alternative acquisition.

## Audit and implementation notes

The [independent raw audit](ROUND2_VERIFIED.json) matched6,416 planned requests to unique raw bodies, reparsed every response, verified cost settlement and all pre-request plans, and replayed updated A/B fits with zero error. The ledger has one additional bookkeeping entry carrying forward the first calibration cost; it is not a model call. Development selection preceded all held-out validation responses. Acceptance criteria preceded every new response. The entire first calibration archive manifest and123 Study1 preservation entries still match.

One implementation mistake is preserved explicitly: the precollection seal accidentally included the empty growing `run.log`, so its final operational-log hash naturally differs. Scientific criteria, configuration, questions, source snapshots and all other sealed files match; the seal was not rewritten. Resume handling was corrected after collection to reuse the frozen format selection and make a completed run exit before constructing an API client. Earlier derived summary output also omitted development metrics due to a field-name mismatch and used single-argmax counts; the retained supplemental sensitivity summary supplies the correct metrics and tolerance-aware optimal sets. These changes made no new paid requests and did not alter responses or acceptance criteria.

Full raw responses, ledgers, prompts, adaptive plans, source snapshots, original fits, traces, prediction logs and simulation parameters remain in the private run archive. Repository artifacts contain derived results and a hash inventory of private evidence, with raw response bodies kept outside the public checkout. Offline explorer DOM checks are run separately; native-browser visual QA is unavailable in this environment and is not claimed.


## Final prompt and structural verification amendment

The user's prohibition on main-experiment comprehension reminders required one correction to the legacy prompt: the standalone sentence “Unknown realizations are not absent effects.” is removed. A regression test first failed on that sentence, then passed after removal. Core probability and causal-independence task definitions are retained; no corrective feedback or test-question language is inserted. Every stimulus description, task realization, condition, trial ID, random assignment, hidden draw and final reveal branch remains unchanged. The old manifest and the pre-amendment explorer/documents remain archived. The [revised full proposal](main_proposal_v2_no_reminder/AMENDMENT.json) has92,160 verified trials and no paid requests.

The SweetPea starter's generic global `assigned×swap` balance screen returns an imbalance because activity occurs in every menu while any one consequence category occurs only in its eligible category pairs. This is the existing availability structure, not evidence of unequal randomization within a menu. The exact design check verifies each eligible random-reveal category occurs2/6 times per menu/display/regime cell and both swaps occur once within each assigned category. The separate regime×arm screen reports no incidental differences. We preserve the global screen's nonzero exit and do not relabel it an unconditional pass. No factor levels were removed to satisfy a global screen that ignores eligibility.

The primary exact VOI uses an optimal expected-utility decision; it is not silently replaced by a soft maximum. The common/separate choice sensitivities control the independently calibrated predictions of later choices. Their decline estimates also affect the optional exact-VOI baseline.

The source package's historical source-verification fields and the generic structural check's readiness text still describe their original stage. Current scientific readiness is bound explicitly in SCIENTIFIC_CHECKPOINT.json; structural success does not waive measurement failures.
