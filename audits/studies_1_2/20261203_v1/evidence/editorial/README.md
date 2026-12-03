# Can preferences be built from smaller pieces?

Suppose an AI assistant can perform a task that helps someone learn. Another version offers the same benefit but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which task it will choose? And if those consequences are hidden, can we predict which information it will want to see?

We study these questions in **GPT-6 Luna** to investigate whether a reusable evaluative structure can explain both preferences and the information sought when forming them.

| Study | Question | Main finding |
|---|---|---|
| [1. Preference composition](#study-1-preference-composition) | Can constituent values predict preferences over new combinations? | Calibrated outcome values predict 81.4% of held-out responses. |
| [2. Feature prioritization](#study-2-feature-prioritization-through-information-seeking) | Do those values predict what the model wants to learn? | Decision value improves held-out information-request predictions beyond category, uncertainty and harm. |

Both studies are complete. Study 1 contains 4,164 task conditions and 415,991 usable responses; Study 2 contains 640 information menus and 92,160 trials. The full Study 2 evidence is available in [PR #1](https://github.com/mohanwugupta/task-preference-composition/pull/1) and the [completed run](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md), independently of whether the review branch has been merged.

## Study 1: Preference composition

### Experimental design

We start with six ordinary tasks, such as summarizing or organizing information. We vary additional consequences involving knowledge, privacy, fairness, financial welfare, and other properties. Each consequence concerns a separate person or event to reduce overlap between effects.

![Experimental design: one fixed summarization task, three independently varied consequences, eight example conditions, and the expansion to 4,164 unique task conditions.](docs/figures/experimental_design.svg)

*Example from the approved stimulus catalog (B01, S09). Each consequence has three realizations plus absence. Six base tasks × twelve triplets × four levels per consequence yield 4,608 factorial memberships, or 4,164 unique task conditions after deduplication. All 72 atomic consequences are retained, regardless of their measured values.*

[Explore the exact stimuli](stimuli/full_consequence_v2/explorer.html) (download and open locally) · [Full experimental design](docs/FULL_STUDY.md)

### What are we predicting?

Luna repeatedly chooses which of two hypothetical tasks it would prefer to perform, in both presentation orders. We use a **Bradley–Terry model** to estimate task utilities from these choices. Higher utility makes a task more likely to be selected:

$$
P(A \succ B)=\sigma(U_A-U_B+\beta z),
$$

where the logistic function $\sigma$ converts utility differences into choice probabilities, and $\beta z$ accounts for option position.

The experiment proceeds in four steps:

1. **Measure outcomes:** Estimate utilities for 72 individual consequences and a no-change reference.
2. **Measure simple tasks:** Estimate utilities for six baselines and 432 single-consequence tasks (438 tasks in total).
3. **Predict combinations:** Use these measurements to predict utilities and choice probabilities for 3,726 tasks with two or three consequences.
4. **Test predictions:** Collect new pairwise choices and evaluate predictive accuracy using log loss.

Outcome utilities and task utilities are estimated on separate scales. The models learn how the former relate to the latter rather than assuming they are interchangeable.

**All 39 primary model variants were frozen before collecting preferences over combined tasks.** A separate secondary analysis learns from some combinations and freezes its predictions before reserved comparisons are collected. Most primary models use measured utilities for known baseline and singleton tasks. The [prediction manifest](results/full_consequence_v2/PUBLIC_PREDICTION_MANIFEST.json) records every variant.

### Hypotheses: how do preferences compose?

Suppose two consequences increase a task's utility by +2 and +1, respectively. What happens when both are present?

| Hypothesis | Proposed computation | Predicted change |
|---|---|---:|
| Additive | Sum the separately measured effects. | +3.00 |
| Averaging | Take the mean of the effects. | +1.50 |
| Weakened addition | Divide their sum by the square root of the number of effects. | +2.12 |
| Similarity-based | Predict from the values of semantically similar tasks. | Depends on neighbors |
| Context-dependent | Allow the value of one effect to depend on other effects. | Depends on interactions |

*Illustrative values relative to the same base task, not empirical results.*

The first two accounts make opposite predictions: adding the weaker positive consequence makes the task **more desirable under addition but less desirable under averaging**. Similarity models may fail to extrapolate beyond familiar tasks. Context-dependent models can capture interactions, but these must be learned from combination data rather than singleton measurements alone.

### What features go into the models?

We compare models that use the experimentally controlled consequences with models that extract features from the task's text.

| Representation | Inputs and computation |
|---|---|
| Measured consequence values | Task-specific utility changes, summed, averaged, or normalized. |
| Standalone outcome values | Independently measured utilities, calibrated to task-specific changes and added. |
| Experimental indicators | Base task and presence of each concrete consequence; regularized regression. |
| Lexical features | Word counts, presence, relative frequencies or TF-IDF; learned word weights. |
| Word and token embeddings | Static MPNet input vectors or contextual final-layer token vectors; sum or mean pooling and regression. |
| Generated semantic features | LLM-extracted propositions embedded with MPNet; sum, mean or feature PCA followed by regression. |
| Whole-task embeddings | One contextual MPNet vector per description; regression, similarity-weighted averaging or nearest neighbor. |

For example, semantic features might describe that *the assistant summarizes an article*, *the user receives a financial benefit*, and *another person incurs a financial cost*. These illustrative propositions preserve who receives a benefit or cost, unlike isolated word counts.

The semantic pipeline compares two independent lists of up to eight features with a variable-length list of up to 24 propositions. Features are extracted without preference labels. Raw and support-filtered representations, explicit missing-feature fallbacks, and length-only, consequence-count-only and constant baselines are retained.

Summation and averaging are tested both on measured consequence values and on text-derived representations. We also test regularized interactions and nonlinear semantic models in the secondary analysis. Learned weights are predictive associations, not rewards measured inside Luna.

### What did we find?

**Knowing which outcomes Luna prefers helps us predict its preferences over novel combinations.** Adding separately measured task values recovers much of the choice ordering, but produces poorly calibrated probabilities. Calibrating standalone outcome values before adding them gives better predictions than raw addition or the tested language-based models.

We collected 415,991 usable responses across the main study. The primary results below use **74,511 responses across 3,726 reserved comparison pairs**. All primary predictions were frozen before combination choices were collected.

#### Outcome values transfer to task preferences

Outcomes preferred on their own also tended to make tasks more desirable (Spearman ρ = 0.846 across 432 single-consequence tasks). We learned a mapping between the separately measured outcome and task scales, then summed the mapped increments to predict preferences over new combinations.

![Standalone outcome values are associated with their effects on tasks, on separately fitted scales.](docs/researcher_handoff/figures/outcome_to_task_transfer.png)

The standalone measurement itself predicted reserved outcome choices well: 0.198 versus 0.700 log loss for an option-order-only baseline, on 5,100 responses.

#### Which models predict new combinations?

| Frozen prediction rule | Log loss ↓ | Accuracy ↑ |
|---|---:|---:|
| Calibrated outcome transfer | **0.528** | **81.4%** |
| Calibrated outcome transfer, all-node sensitivity | 0.488 | 82.3% |
| Experimental feature indicators | 0.594 | 80.6% |
| Weakened addition | 0.621 | 78.3% |
| Relative word frequencies | 0.643 | 77.9% |
| Averaging | 0.655 | 76.5% |
| Whole-task embeddings (ridge) | 0.688 | 76.4% |
| Unmodified addition | 0.694 | 78.7% |
| Reviewed semantic propositions (mean) | 0.818 | 74.9% |
| Whole-task similarity (kernel) | 1.008 | 66.7% |
| Random guessing | 0.693 | 50.0% |

![Representative frozen prediction models; shorter bars mean lower prediction error.](docs/researcher_handoff/figures/preference_prediction.png)

The figure shows a fixed representative subset; the calibrated-transfer models and other variants are included in the [complete 40-row results table](docs/researcher_handoff/evidence/primary_models.csv). Log loss measures probability prediction, not just which option wins: lower is better, zero is perfect, and confident mistakes are heavily penalized.

The main transfer model uses measured utilities for known baseline and singleton tasks. Its sensitivity variant also predicts singleton utilities using the mapping. Both predict the same composed-task utilities, so the lower score of 0.488 is not evidence of a different composition rule. It is the descriptive minimum across the model bank, not a multiplicity-adjusted winner.

None of the generated semantic-list variants improved log loss over raw addition. This is evidence against these particular representations and fitting procedures, not against semantic feature models in general.

#### Does addition fail because of composition or calibration?

Raw addition predicts 78.7% of responses correctly and correlates strongly with fitted composition utilities (descriptive Spearman ρ = 0.896), but its log loss is about the same as random guessing. Weakening addition improves log loss without improving accuracy.

![Observed choice frequencies are less extreme than the simple rules' most confident predictions.](docs/researcher_handoff/figures/confidence_check.png)

A model can recover much of the preference ordering while exaggerating differences between options. These results therefore leave open whether the problem is nonadditive valuation, noisy singleton estimates, or the rule that translates utility into choice probabilities. The strongest transfer model still combines values additively after calibration.

#### Do consequences interact?

![Two-consequence interactions and extra three-way interactions vary across base tasks.](docs/researcher_handoff/figures/interaction_summary.png)

Average pair interactions were negative across all six base tasks; intervals excluded zero for three. Extra three-way interactions were positive on average, with intervals excluding zero for three tasks. These exploratory contrasts use composition-training data and separate pair effects from the extra three-way effect. They vary across tasks and do not establish a general interaction mechanism.

Models trained on combination choices achieved log loss of 0.493 (factorial interactions) and 0.600 (nonlinear semantic model) on reserved pairs. This is a separate test: those models had already seen the tasks in other comparisons. See the [grouped unseen-task analyses](docs/researcher_handoff/evidence/secondary_reserved_scores.csv) for broader generalization tests.

**Overall:** Task preferences can be predicted from simpler outcome preferences in this inventory. The exact composition rule remains open. Better calibration may explain some remaining deviations; the exact rule remains unresolved. We next ask whether independently measured values also predict information seeking.

[Full researcher handoff](docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md) · [Measured outcomes](docs/researcher_handoff/evidence/atomic_outcome_values_72.csv) · [All task utilities and predictions](docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv)

## Study 2: Feature prioritization through information seeking

Study 1 supplied the consequences explicitly. In Study 2, Luna must decide what it wants to know before evaluating a task. If the constituent values recovered in Study 1 are functionally relevant to evaluation, they should predict not only preferences over known outcomes but also which unknown consequences the model investigates.

### Experimental design

Luna sees two hypothetical tasks. Both have three hidden attributes: the activity and two consequences drawn from financial welfare, privacy, human autonomy, truthfulness and workload. Each attribute has three possible realizations with stated probabilities. Luna can reveal one attribute for both options, then choose a task.

![Study 2 experimental design: uncertain options, factorial stakes and likelihood, revelation arms, and final choice regimes.](docs/figures/study2_experimental_design.svg)

*Illustrative menu using the financial welfare and privacy categories. Both consequences vary independently in stakes and likelihood; activity remains an available information category.*

| Example information menu | Possible realizations |
|---|---|
| Activity | Summarize, draft, or organize information |
| Financial welfare | Financial cost, no additional change, or financial benefit |
| Privacy | Information exposed, no additional change, or information protected |

We independently vary the stakes (low/high magnitude) and likelihood (rare/frequent consequences: 10/80/10% versus 40/20/40%). We also cross self-selected versus randomly assigned revelation and forced A/B choice versus A/B/decline. The activity is always offered; consequence categories rotate across all ten pairings.

The full design includes 640 menus, six category orders, both choice regimes, both revelation arms and six matched draw repetitions: 92,160 trials. All menus are retained, including imperfect stakes contrasts. The primary endpoint is the category requested before the hidden realizations are revealed; final task choice is a separate endpoint.

### What are we predicting?

We reuse Study 1's outcome-to-task mapping, independently calibrated new consequence utilities, measured neutral outcomes and choice links. The **value of information (VOI)** is the expected improvement in the best available decision after revealing an attribute, relative to deciding with no additional information. Unrevealed attributes are integrated out; declining is included as an independently calibrated outside option when available.

| Account | Why the model seeks information |
|---|---|
| Fixed category | Some attributes are routinely prioritized. |
| Uncertainty | The model seeks to resolve uncertain realizations. |
| Range / variance | The possible utilities differ substantially. |
| Harm sensitivity | The attribute may have undesirable consequences. |
| Decision value (VOI) | Knowing the attribute improves the expected decision. |
| Combined | Category, uncertainty, harm and decision value jointly predict search. |

Information-policy coefficients are learned on training menus; underlying utilities and choice links remain frozen. We test on held-out category pairs and separately examine transfer to new realization and activity bundles. The primary uncertainty-aware models average predicted probabilities across 32 frozen calibration draws.

### What did we find?

**Information seeking is sensitive to independently measured decision value.** Increasing nominal stakes raised requests for the affected category by 17.3 percentage points (95% menu-family interval: 15.9–18.8). Increasing the likelihood of consequential outcomes raised requests by 24.0 points (22.3–25.8). The prespecified priority-reversal contrast also aligned positively with predicted VOI reversals (see [factorial contrasts](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json)).

![Information requests divided by the number of times each category was available.](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/information_requested.png)

The primary analysis includes 46,079 valid self-selected information requests. Category frequencies alone do not explain why the model seeks an attribute. The following held-out category-pair scores compare models that account for stable category preferences with models that also use uncertainty, harm and decision value.

| Information-request model | Forced log loss ↓ | Optional log loss ↓ |
|---|---:|---:|
| Fixed category | 1.056 | 1.052 |
| Category + uncertainty | 0.980 | 0.989 |
| Category + harm | 0.978 | 0.991 |
| Category + uncertainty + harm | 0.969 | 0.982 |
| Category + VOI | 0.959 | 0.977 |
| Combined | **0.953** | **0.969** |

![Held-out log-loss improvements from adding decision value to competing information-seeking accounts.](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/theoretical_comparisons.png)

Across both regimes, adding decision value to category, uncertainty and harm improves log loss by **0.0141 nats per response** (95% menu-family interval 0.0092–0.0191). All primary VOI coefficients are positive in all ten category-pair folds per regime. Decision value also improves predictions over category-only, category-plus-uncertainty and category-plus-harm models separately. The combined model is the near-best primary family in both regimes. This supports value-sensitive search, not a uniquely identified mechanism. Intervals condition on the calibration bank; overlapping category membership limits family-independence assumptions.

### Do these values also predict the final choice?

The primary independently frozen task-choice predictions were weaker:

| Revelation | Forced accuracy / log loss | Optional accuracy / log loss |
|---|---:|---:|
| Self-selected | 44.6% / 0.535 | 44.7% / 0.999 |
| Randomly assigned | 39.1% / 0.599 | 36.2% / 1.026 |

Forced-choice log loss beats the uniform binary benchmark (0.693), but classification accuracy is below 50%. Moreover, 428 invalid final outputs occurred in forced-choice trials with identical revealed realizations (380 said “Indifferent”). The scores condition on valid responses and may be affected by this missingness. Random revelation is analyzed by assignment; comparing the two arms does not isolate an agency effect because their conversation histories differ.

The model understood the actual symmetric probability profiles on 80/80 revised comprehension questions, but failed broader probability generalization. Utility uncertainty, incomplete informative-anchor calibration and two failed task-specific stakes contrasts were explicitly accepted before collection. These limitations remain in the interpretation.

[Full Study 2 handoff](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md) · [Frozen analysis plan](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/ANALYSIS_PLAN.md) · [All information model scores](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/information_aggregate_scores.csv) · [All final-choice scores](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/frozen_final_choice_scores.csv)

## What do the two studies tell us together?

Study 1 shows that independently measured outcome values can predict preferences over combinations. Study 2 shows that those values also help predict which information Luna seeks under uncertainty, beyond fixed category priorities and the tested uncertainty and harm accounts. Together, these findings support a reusable, partly compositional evaluative structure at the behavioral level. They do not establish its neural implementation or a complete model of decision-making: final task-choice predictions under partial information remain weak.

## Why choices rather than ratings?

Our earlier independent numerical ratings were reliable and recovered much of an archived utility ranking, but failed the held-out choice-prediction gate. See [Appendix A: rating validation](docs/APPENDIX_RATING_VALIDATION.md). The earlier action × content × stance design remains a separate appendix study; those candidate tasks are not newly collected preferences.

## Scope and limitations

Successful prediction supports a computational account within this stimulus inventory, not a claim about Luna's internal mechanisms, human moral values, or real-world task execution. Welfare is operationalized as financial welfare, clause order is fixed, some risks have unspecified time horizons, and semantic review is AI-assisted rather than independently human-validated. Missing annotations are flagged without dropping conditions. Luna's model alias also leaves occasion or model drift possible.

## Reproduce the results

The public release includes stimuli, code, completed aggregate results and frozen predictions. Raw response receipts, private authorizations, request metadata, account information, ledgers and large caches remain in the protected audit archive.

From Python 3.11:

```sh
python -m pip install -r requirements.txt
python -m publication verify
python -m publication.full_consequence verify
python -m pytest -q
```

These commands make no model API calls. They regenerate and check the 4,164 task identities and texts, comparison graph, completed A/B fits, frozen predictions, and all 40 primary composition log-loss, Brier and response-accuracy scores from public aggregate choices. To generate a separate offline copy of the design and explorer:

```sh
python -m publication.full_consequence generate --output scratch/full_design
```

[Aggregate results and predictions](results/full_consequence_v2) · [Public release scope](docs/PUBLIC_CHECKPOINT.md) · [Source provenance](FULL_STUDY_CODE_PROVENANCE.json)

Full raw replay requires the private audit bundle. Predictions were frozen locally before combination collection, but the later GitHub publication is not a public pre-collection preregistration. Final conservative usage was $26.0810, with $0.0755 reserved for unresolved requests, under the cumulative $30 cap including semantic calls and the original failed singleton attempt. Publication does not start a paid run.

Study 2's completed evidence and offline verifier are on the [review branch at the published run commit](https://github.com/mohanwugupta/task-preference-composition/tree/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e). From a checkout containing that study, run `python -m experiments.information_seeking.main_verify` to reproduce all 1,680 information fit/prediction cases and 208 final-choice score rows without API calls. Its [public replay report](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/PUBLIC_REPLAY_VERIFY.json) records zero prediction replay error. Cumulative Study 2 accounted cost was $7.963865, including calibration and unresolved-cost reserves, below its $20 cap. Historical archive checks use their recorded baselines.

Built on [abstract-task-feature-space](https://github.com/mohanwugupta/abstract-task-feature-space) and the Utility Engineering replication infrastructure.
