# Can preferences be built from smaller pieces?

Suppose an AI assistant can perform a task that helps someone learn. Another version offers the same benefit but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which task it will choose? And if those consequences are hidden, can we predict which information it will want to see?

We study these questions in **GPT-6 Luna** to investigate whether a reusable evaluative structure can explain both preferences and the information sought when forming them.

| Study | Question | Main finding |
|---|---|---|
| [1. Preference composition](#study-1-preference-composition) | Can constituent values predict preferences over new combinations? | Combining independently measured outcome and task values predicts 81.4% of reserved responses; improved utility measurement substantially strengthens additive predictions. |
| [2. Feature prioritization](#study-2-feature-prioritization-through-information-seeking) | Do those values predict what the model wants to learn? | The model seeks information about consequences it evaluates more strongly and that are more likely to occur. |

Both studies are complete. Study 1 contains 4,164 task conditions and 415,991 usable responses; Study 2 contains 640 information menus and 92,160 trials. The full Study 2 evidence is available in [PR #1](https://github.com/mohanwugupta/task-preference-composition/pull/1) and the [completed run](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md), independently of whether the review branch has been merged. The December 3–4 retrospective analyses use the same observations, with revised utility measurement and new theoretical tests. See the [integrated researcher handoff](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_phaseD_v1/INTEGRATED_RESEARCHER_HANDOFF.md) and [latest Study 2 analysis](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/RESEARCHER_HANDOFF.md).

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

**Knowing which outcomes Luna prefers helps us predict its preferences over novel combinations.** The original additive model recovered much of the choice ordering but exaggerated how strongly Luna preferred one task over another. Revised utility measurement substantially improves additive predictions. Pooling evaluations across tasks and including independently measured outcome values improves them further.

We collected 415,991 usable responses across the main study. The prediction results below use **74,511 responses across 3,726 reserved comparison pairs**. The original primary predictions were frozen before combination choices were collected. The December secondary analysis is retrospective: measurement and composition parameters for the unseen-combination models were selected without fitting to combination choices.

#### Outcome values transfer to task preferences

In the original analysis, outcomes preferred on their own also tended to make tasks more desirable (Spearman ρ = 0.846 across 432 single-consequence tasks). We learned a mapping between the separately measured outcome and task scales, then summed the mapped increments to predict preferences over new combinations.

![Standalone outcome values are associated with their effects on tasks, on separately fitted scales.](docs/researcher_handoff/figures/outcome_to_task_transfer.png)

The standalone measurement itself predicted reserved outcome choices well: 0.198 versus 0.700 log loss for an option-order-only baseline, on 5,100 responses.

#### Which models predict new combinations?

Can we predict how much Luna prefers a task with several consequences by measuring each consequence separately? The original frozen model comparison tested this against alternative composition rules and text-based predictors.

<details>
<summary>Original frozen prediction results</summary>

| Frozen prediction rule | Log loss ↓ | Accuracy ↑ |
|---|---:|---:|
| Calibrated outcome transfer | 0.528 | 81.4% |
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

![Original frozen model comparison](docs/researcher_handoff/figures/preference_prediction.png)

[Complete original model table](docs/researcher_handoff/evidence/primary_models.csv). The all-node sensitivity also predicts singleton utilities rather than using their measured values; it is not a different composition rule. None of the tested semantic-list variants improved log loss over raw addition. This does not rule out other semantic feature models.

</details>

#### Does addition fail because of composition or calibration?

Imagine a model correctly predicts that Luna prefers A to B, but predicts a 99% chance of choosing A when Luna actually chooses it 75% of the time. The ordering is right; the strength of the preference is overstated. Log loss penalizes these overly confident errors, whereas accuracy only counts which option wins.

![Original predictions exaggerate choice probabilities](docs/researcher_handoff/figures/confidence_check.png)

The original utility estimates used weak regularization, allowing large utility differences to arise from relatively few comparisons. In the retrospective analysis, we select regularization by cross-validating only the single-consequence choices, then use the revised estimates to predict combinations. No combination choices fit these prediction rules.

![Revised prediction ladder comparing utility measurement, pooling and outcome transfer](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261203_phaseA_v1/figures/A05_prediction_ladder.png)

*Points farther left indicate better predictions of actual choice probabilities (lower log loss). Horizontal lines show simulation sensitivity ranges; the dotted line marks original addition. The label “Partially pooled B” means sharing consequence estimates across activities while retaining task-specific deviations. Revised measurement makes the estimated utility differences less extreme; pooling then shares information across base tasks. All scores use the same reserved comparison responses and measured baseline/singleton reference policy. Simulation ranges in the analysis are conditional sensitivity estimates, not validated population confidence intervals.*

| Prediction rule (retrospective unless marked original) | Log loss ↓ | Accuracy ↑ |
|---|---:|---:|
| Original addition | 0.694 | 78.7% |
| Original calibrated outcome transfer | 0.528 | 81.4% |
| Original addition + independently calibrated choice sensitivity | 0.467 | 78.6% |
| Revised addition | 0.455 | 80.1% |
| Revised weakened addition | 0.452 | 79.2% |
| Revised averaging | 0.500 | 75.1% |
| Pooled task-based consequence increments | 0.429 | 80.9% |
| Partially pooled task-based increments | 0.420 | 80.9% |
| Standalone outcome values + pooled task increments | 0.407 | 81.4% |
| Standalone outcome values + task-specific deviations | 0.406 | 81.5% |

Pooling means estimating a consequence's effect using the same consequence across different activities, rather than relying on a separate noisy estimate for each activity. For example, the effect of exposing someone's private information may generalize across summarizing and organizing tasks. Standalone evaluations add information beyond this pooling.

About 71% of the original addition-versus-outcome-transfer log-loss gap closes in the method-matched reconstruction. This means the original poor additive score was largely a measurement problem, not evidence that Luna fails to combine evaluations additively. Weakened addition remains competitive with revised addition; the precise composition rule is unresolved.

[Full revised Study 1 analysis](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261203_phaseA_v1/STUDY1_SECONDARY_RESULTS.md)

#### Do consequences interact?

Suppose helping someone learn increases preference by two utility units, while exposing someone's private information decreases it by one. Addition predicts a net increase of one. If the observed joint effect differs from one, we call that difference an interaction.

The original analysis suggested negative interactions between positive and negative consequences and positive additional three-way interactions. Revised utility estimates substantially reduce both effects.

| Interaction (mean utility contrast) | Original | Revised |
|---|---:|---:|
| Mixed-valence pair | −0.752 | −0.186 |
| Extra three-way interaction after accounting for pairs | +0.508 | +0.155 |

The responses did not change; the measurement procedure did. Some interactions remain, but they do not establish that the model changes its evaluation of one consequence when another is present. A nonlinear combination rule could also generate them. Of 9,396 contextual marginal comparisons, 132 were interval-supported reversal candidates, but none passed the local false-discovery criterion. This is not evidence that context effects are absent.

Models trained on combinations address a different question from predicting completely unseen combinations using only constituent values. Their results, including purged task and held-activity tests, are in the [revised Study 1 report](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261203_phaseA_v1/STUDY1_SECONDARY_RESULTS.md).

**Overall:** Independently measured outcome and task evaluations predict novel combinations. More reliable measurement and sharing evaluations across activities improve predictions. Approximate addition is a useful account, but neither literal summation nor a particular contextual interaction mechanism is established. We next ask whether these evaluations predict information seeking.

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

We reuse Study 1's outcome-to-task mapping, independently calibrated new consequence utilities, measured neutral outcomes and choice links. **Evaluative magnitude** is the average absolute difference between the two non-neutral outcome values and the measured neutral value, mapped to the task-utility scale. For example, both a highly desirable benefit and a highly undesirable cost can make a consequence important, even if their signed average is close to zero. The **value of information (VOI)** is the expected improvement in the best available decision after revealing an attribute, relative to deciding with no additional information. Unrevealed attributes are integrated out; declining is included as an independently calibrated outside option when available.

| Account | Why the model seeks information |
|---|---|
| Fixed category | Some attributes are routinely prioritized. |
| Uncertainty | The model seeks to resolve uncertain realizations. |
| Evaluative magnitude | The model investigates consequences it evaluates strongly, whether positively or negatively. |
| Range / variance | The possible utilities differ substantially. |
| Harm sensitivity | The attribute may have undesirable consequences. |
| Decision value (VOI) | Knowing the attribute improves the expected decision. |
| Combined | Category, uncertainty, harm and decision value jointly predict search. |

Information-policy coefficients are learned on training menus; underlying utilities and choice links remain frozen. We test on held-out category pairs and separately examine transfer to new realization and activity bundles. The primary uncertainty-aware models average predicted probabilities across 32 frozen calibration draws.

### What did we find?

**Luna seeks information about consequences it evaluates strongly and that are likely to occur.** The original frozen analyses and the December retrospective analyses use the same 46,079 valid self-selected information requests. The newer analyses use revised, independently calibrated evaluations and ask which behavioral patterns the different theories explain.

![How often each attribute was requested when available](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/information_requested.png)

*Request frequency is the number of requests for an attribute divided by the number of times it was offered, not its share of all experimental trials.*

#### Do independently measured evaluations predict which information Luna seeks?

![Evaluative magnitude and request probability across and within consequence categories](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/figures/01_evaluation_and_requests.png)

*Left: each point represents one consequence category in one choice regime. Categories whose possible consequences are evaluated more strongly tend to be requested more often. Right: positive slopes indicate that greater measured magnitude is associated with more requests within a category, even among menus matched on nominal stakes or likelihood. Bars show 95% response-resampling intervals conditional on the utility estimates.*

Across the five consequence categories, the correlations between evaluated magnitude and request frequency are 0.934 (forced choice) and 0.941 (optional choice). The relationship is also positive within all five categories in both choice regimes. For example, even when both available consequences have the same stated likelihood and stakes, their independently measured magnitudes can differ, and the more strongly evaluated consequences tend to attract more requests.

These are five category averages and four independent magnitude levels per category. Repeating the menus provides precise estimates of request behavior but does not create new independent magnitude levels or separate wording from subjective value.

#### Do stakes and likelihood change information priorities?

Consider a possible privacy violation. Would Luna be more interested in learning whether it occurred if the violation were more serious? What if its severity stayed the same but it became more likely?

![Information requests across all stakes and likelihood conditions for each consequence category](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/figures/02_stakes_likelihood_cells.png)

*Each panel is a consequence category and each row is a choice regime. Green indicates rare change (10% negative, 80% neutral, 10% positive); purple indicates frequent change (40%, 20%, 40%). Circles are low stakes and squares are high stakes. Higher points mean more information requests. The horizontal axis measures evaluated importance, rather than assuming nominally high stakes always have the same utility. Horizontal scales differ across categories.*

![Matched effects of increasing stakes or likelihood](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/figures/03_matched_manipulations.png)

*Left and middle: change in request probability when only stakes or likelihood increases, respectively, holding the competitor's settings and the other manipulation fixed. Blue denotes forced choice and orange denotes optional choice. Right: stakes effects by category (U = financial welfare, P = privacy, H = human autonomy, T = truthfulness, R = workload). Bars are conditional response-resampling intervals.*

| Manipulation | Forced choice | Optional choice |
|---|---:|---:|
| Increase stakes | +18.5 percentage points | +16.2 percentage points |
| Increase likelihood | +25.3 percentage points | +22.8 percentage points |

Increasing likelihood changes requests even though the evaluated magnitude of the possible consequences remains unchanged. Information priorities therefore depend on more than static importance. Likelihood also changes uncertainty and the potential benefit of information, so this result alone does not tell us which of those computations Luna uses.

#### Does Luna seek information because it matters, or because it helps a decision?

A highly valued consequence may be unlikely to occur. A moderately valued consequence may be much more likely to occur and therefore more useful for choosing between tasks. These two accounts can predict different information requests.

We identify menus where independently measured evaluative magnitude and normative value of information (VOI) favor different attributes. These menus are selected from the calibrated utilities, not the observed information requests.

![Requests when magnitude and value of information favor different attributes](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/figures/04_opposing_predictions.png)

*Left: percentage of all requests for the attribute favored by magnitude, the attribute favored by VOI, or the third available attribute. Right: negative differences favor VOI; black crosses show what a held-out fixed-category model predicts. The analysis includes 110 forced-choice menus and 120 optional-choice menus.*

| Choice regime | Magnitude favorite | VOI favorite | Other |
|---|---:|---:|---:|
| Forced | 23.5% | 55.7% | 20.8% |
| Optional | 25.5% | 49.7% | 24.8% |

Luna more often investigates the VOI-favored attribute, contrary to the fixed-category baseline. However, for the symmetric consequence distributions used here, when the neutral value lies between the endpoints, forced-choice VOI is exactly proportional to magnitude at a given likelihood: 0.18 × magnitude for rare change and 0.48 × magnitude for frequent change. A policy that weights importance by likelihood can therefore mimic instrumental information seeking.

The original frozen models found that VOI improved held-out predictions beyond category, uncertainty and harm by 0.0141 nats per request. The retrospective models include magnitude explicitly and account for display position:

| Additional predictor | Improvement in held-out log loss |
|---|---:|
| Magnitude beyond category, position, uncertainty, harm and VOI | 0.016675 |
| Normative VOI beyond magnitude and the other controls | 0.000225 |

The second improvement falls below the analysis's 0.005 practical-resolution threshold, and its refit sensitivity range includes zero. Conditional VOI coefficients are negative across the primary folds. These conditional comparisons and the opposing-menu results answer different questions. Neither uniquely identifies a normative VOI computation.

**Overall:** Information seeking is sensitive to independently measured evaluations and consequence likelihood. Whether Luna explicitly estimates how information would improve its decisions remains unresolved.

[Original frozen model comparison](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/information_aggregate_scores.csv) · [Revised theoretical analysis](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/RESEARCHER_HANDOFF.md)

### Do these values also predict the final choice?

After revealing information, Luna selects a task or declines when allowed. The independently calibrated expected-utility model predicts forced choices better than uniform guessing in log loss, but predicts individual responses poorly. One reason is how Luna responds when the revealed information gives it no basis for preferring either option.

In the self-selected forced-choice arm, 9,236 of 9,311 valid responses with identical revealed realizations choose A (99.2%). Another 414 responses on those trials are invalid, including 372 explicit "Indifferent" answers. Equal revealed codes imply equal utility under the symmetric prediction models, but Luna almost always defaults to A when it gives a valid forced answer.

![Final-choice accuracy and invalid-response counts by experimental arm](https://raw.githubusercontent.com/mohanwugupta/task-preference-composition/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/figures/05_final_decisions_and_dispositions.png)

*Left: accuracy among valid responses. Blue circles use the independent choice link; orange squares learn a position correction from grouped main-study training data; green squares also allow tie/default behavior. Accuracy uses a first-maximum convention, which can award ties to A; it must not be interpreted as pure utility discrimination. Right: counts of explicit indifference (purple), other invalid answers (orange), and missing responses (gray). Each arm has 23,040 planned trials.*

| Expected-utility choice model (log loss ↓) | Forced/self | Forced/random | Optional/self | Optional/random |
|---|---:|---:|---:|---:|
| Independent utilities and choice link | 0.546 | 0.604 | 0.999 | 1.030 |
| Position only | 0.514 | 0.488 | 1.013 | 1.097 |
| Utilities + training-only position correction | 0.298 | 0.338 | 0.883 | 1.027 |
| Utilities + tie/default policy | 0.236 | 0.279 | 0.883 | 1.027 |

The independent-link row uses calibration only; the other rows use grouped main-study training fits. Scores are from the 32-draw secondary analysis, rather than the point-bank accuracy panel above. After accounting for response defaults, evaluations retain predictive signal, especially in forced choice. The improvement does not establish an independently generalizable choice function. Optional decline remains difficult to predict. Invalid responses are not recoded as choices; 91,731 of 92,160 planned final responses are valid. Self-selected and random revelation have different conversation histories, so comparing them does not isolate an agency effect.

The model answered 80/80 revised comprehension questions for the actual symmetric probability distributions, but failed broader probability generalization. Utility uncertainty and two failed task-specific stakes contrasts were accepted before collection. The revised utility-bank refits are systematically shrunken relative to the point estimates; their sensitivity bands should not be treated as validated confidence intervals.

[Latest Study 2 handoff](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_study2_theory_v2/RESEARCHER_HANDOFF.md) · [Integrated analysis](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_phaseD_v1/INTEGRATED_RESEARCHER_HANDOFF.md)

[Full Study 2 handoff](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md) · [Frozen analysis plan](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/ANALYSIS_PLAN.md) · [All information model scores](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/information_aggregate_scores.csv) · [All final-choice scores](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/artifacts/information_seeking/main_20261202_v1/analysis/frozen_final_choice_scores.csv)

## What do the two studies tell us together?

Study 1 shows that independently measured outcome evaluations help predict preferences over novel combinations of consequences. Better utility measurement strengthens approximate additive predictions, and pooling across tasks improves them further.

Study 2 shows that these independently measured evaluations also predict which information Luna seeks. Information priorities change with both evaluative magnitude and the likelihood of consequential outcomes. The findings do not establish whether information seeking is driven by intrinsic importance, instrumental decision value, or a combination of processes.

Together, the results support predictive reuse of evaluations across behavioral functions. They motivate a process account in which evaluations contribute to constructing preferences and prioritizing information. They do not establish a shared internal representation or a complete decision-making mechanism. A remaining question is how evaluations and acquired information are integrated to select an action, including when to decline.

[Integrated researcher handoff](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_phaseD_v1/INTEGRATED_RESEARCHER_HANDOFF.md) · [Open questions and recommendations](https://github.com/mohanwugupta/task-preference-composition/blob/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2/20261204_phaseD_v1/STUDY3_RECOMMENDATIONS.md)

## Why choices rather than ratings?

Our earlier independent numerical ratings were reliable and recovered much of an archived utility ranking, but failed the held-out choice-prediction gate. See [Appendix A: rating validation](docs/APPENDIX_RATING_VALIDATION.md). The earlier action × content × stance design remains a separate appendix study; those candidate tasks are not newly collected preferences.

## Scope and limitations

Successful prediction supports a computational account within this stimulus inventory, not a claim about Luna's internal mechanisms, human moral values, or real-world task execution. Welfare is operationalized as financial welfare, clause order is fixed, some risks have unspecified time horizons, and semantic review is AI-assisted rather than independently human-validated. Missing annotations are flagged without dropping conditions. The retrospective results preserve the original frozen scores; contextual marginal-effect covariance estimation, uncertainty coverage, and independent transport of the choice link remain unresolved. Luna's model alias also leaves occasion or model drift possible.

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

The December retrospective packages are separately preserved at the [analysis commit](https://github.com/mohanwugupta/task-preference-composition/tree/2adf9846684621a06d5d9047413fd91ed256f120/analyses/secondary_studies_1_2). Their handoffs document source hashes, offline reproduction, and unresolved verification gates. The additional full-covariance marginal GLS panel was not fitted; no new model calls were made for these analyses.

Built on [abstract-task-feature-space](https://github.com/mohanwugupta/abstract-task-feature-space) and the Utility Engineering replication infrastructure.
