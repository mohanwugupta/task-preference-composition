# Can preferences be built from smaller pieces?

Suppose an AI assistant can do a simple task that helps someone learn something. Another version of the task has that same benefit, but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which combination it will choose?

That is the question behind **task preference composition**. We study the choices of **GPT-6 Luna** over carefully described hypothetical tasks. We compare simple rules, such as adding the separate effects, with models that learn from the meaning of the task description. We want to understand when these descriptions predict choices—and where the simple account breaks down.

**The full task-consequence experiment is running.** Its stimulus design, single-consequence measurements, baseline/singleton measurements and primary predictions are complete. Results for combined tasks are not final yet. This checkpoint publishes what is finished without presenting an unfinished test as a conclusion.

## What are we actually doing?

We start with six ordinary tasks, such as summarizing or organizing information. We describe additional consequences involving things such as knowledge, privacy, fairness and financial welfare. Different consequences refer to separate people or events, so one effect should not merely restate another.

The complete inventory contains **72 atomic consequences**, **12 groups of three features**, and **4,164 unique task conditions**. Every condition stays in the study. We do not remove consequences because Luna appears to value them weakly.

![Experimental design: one fixed summarization task, three independently varied consequences, eight example conditions, and the expansion to 4,164 unique task conditions.](docs/figures/experimental_design.svg)

*An example from the approved stimulus explorer (B01, S09). The same task is paired with every presence/absence combination of three consequences. Each effect has three concrete realizations, giving four levels per slot, including absence. Crossing these levels over six base tasks and twelve triplets gives 4,608 factorial memberships; identical task descriptions are deduplicated to 4,164 unique conditions. Colors identify effects, not measured preferences.*

You can [download the stimulus explorer](stimuli/full_consequence_v2/explorer.html) and open it locally to inspect the exact tasks. It contains no preference labels. The [plain-language design guide](docs/FULL_STUDY.md) explains the comparisons, safeguards and limitations.

## What are the models predicting?

We ask Luna which of two hypothetical tasks it would prefer to perform. Each comparison is repeated in both presentation orders. The observed data are choices, not numerical ratings or completed tasks.

We first fit a **Bradley–Terry model** to these choices. It estimates a preference score (utility) for each task: the larger the difference between two scores, the more likely Luna is to choose the higher-scoring task. We also estimate a tendency to favor one presentation position. Formally, the predicted probability of choosing task A over task B is

$$
P(A \succ B)=\sigma(U_A-U_B+\beta z),
$$

where $\sigma$ converts a score difference into a probability, and $z$ records the presentation order.

The scientific question is whether we can predict those choices **without first measuring preferences for the combined tasks**. To do this, we collect preferences over the 72 individual outcomes (plus a no-change reference), then preferences over the six baseline tasks and 432 tasks with just one additional consequence. The outcome and task scores are estimated separately; they do not automatically share a numerical scale.

We use the 438 baseline and single-consequence task utilities to predict the values of the remaining **3,726 tasks with two or three consequences**. Each prediction is converted into a probability for new pairwise choices using the frozen Bradley–Terry choice rule. The main test is how closely those probabilities predict Luna's actual responses, measured by held-out log loss.

## Hypotheses: how are preferences composed?

Suppose adding a benefit to a task increases its utility by 2 units, while adding a cost decreases it by 1 unit. Can we predict how much Luna will like the task when it has both effects?

| Hypothesis | Proposed computation | Prediction for the two effects |
|---|---|---:|
| Additive composition | Each consequence contributes its separately measured change in value. | +1.00 |
| Averaging | The average value of the added consequences determines their combined effect. | +0.50 |
| Weakened addition | Additional effects accumulate, but less strongly as their number increases. | +0.71 |
| Similarity-based evaluation | A new task inherits value from semantically similar, previously measured tasks. | Depends on its neighbors |
| Context-dependent composition | A consequence's contribution changes when another consequence is present. | May depart from all three fixed rules |

*Illustrative numbers, not results. The first three predictions are changes relative to the same base task. Weakened addition divides the sum by the square root of the number of added consequences.*

These accounts can disagree even about which task Luna should choose. For example, if one consequence increases utility by 2 and a second increases it by 1, addition predicts a combined increase of 3, whereas averaging predicts 1.5. Adding another desirable consequence would make the task **more** attractive under addition but **less** attractive under averaging.

Our primary test is whether separately learned values generalize to combinations. A secondary test asks whether learning interactions from some combined tasks improves predictions of other, held-out combinations. Interactions cannot be estimated from singleton choices alone.

## What features go into the models?

We compare different ways of representing the same task descriptions. Some models use only the experimentally manipulated consequences. Others try to recover preference structure directly from language.

| Input representation | What the model receives | How it predicts utility |
|---|---|---|
| Measured consequence values | The change in utility when each consequence is added to the same base task. | Sum, average or weakened sum of these changes. |
| Standalone outcome values | Utilities from the independent outcome-choice experiment. | Learn how outcome values map to task-specific changes, then add the predicted changes. |
| Experimental indicators | Which base task and which of the 72 concrete consequences are present. | Learn a weight for each indicator using regularized linear regression. |
| Words | Word counts, presence, relative frequencies or TF-IDF weights. | Learn which words predict higher or lower task utility. |
| Word and token embeddings | Static word vectors from MPNet's input embedding table, or contextual token vectors from its final layer. | Sum or average the vectors, then fit a regularized linear regression. |
| Generated semantic features | Short propositions describing what a task involves and its consequences, extracted without access to choice values. | Embed each proposition with MPNet; sum, average or reduce feature dimensions with PCA before regression. |
| Whole-task embeddings | One contextual MPNet vector for the complete task description. | Predict with linear regression, a similarity-weighted average of known tasks, or the nearest known task. |

For example, a task description could yield semantic features such as *the assistant summarizes an article*, *the user receives a financial benefit*, and *another person incurs a financial cost*. These are illustrative feature descriptions, not outputs from the archived extraction runs. Unlike isolated word counts, propositions can preserve who receives a benefit, who bears a cost, and whether an effect occurs or is negated.

The semantic-feature pipeline compares two generation procedures: two independent lists of up to eight features each, and a variable-length list of up to 24 propositions. We compare raw and support-filtered representations, with explicit fallback variants for missing features. We also include simple baselines using only task length, the number of consequences, or a constant utility.

For the text-based models, the learned regression weights map words or embedding dimensions onto utility. They are predictive weights, not measured rewards inside Luna. Summing versus averaging is tested at both the level of independently measured consequences and the level of text-derived features.

**We freeze all 39 primary model variants before collecting any preferences over combined tasks.** The full [model registry and prediction manifest](results/full_consequence_v2/PUBLIC_PREDICTION_MANIFEST.json) records the exact variants. Most primary models retain measured utilities for known baseline and singleton tasks and predict utilities for unseen combinations. Later, separate regularized interaction and nonlinear semantic models learn directly from a subset of combination choices and are frozen before reserved comparisons are collected.

If a simple feature-based model predicts new choices well, that supports the idea that task preferences can be predicted compositionally. If similarity-based or interaction models do better, it suggests that separately measured values alone are insufficient. Neither result establishes how Luna internally computes preferences.

## What do the completed results tell us?

The new single-outcome measurement has a useful initial result: its fitted preferences predict reserved outcome comparisons substantially better than a reference that only knows where an option appears on screen.

![Measured outcome preferences predict new single-outcome choices better than an order-only reference. Lower prediction error is better.](docs/figures/outcome_validation.png)

The score is **prediction error**—technically, log loss. Lower is better. Zero would mean perfect predictions, while a 50/50 random guess scores about **0.69**. Confident mistakes receive a larger penalty, so the score is not a percentage of correct answers.

Here the measured-preference model scores **0.198**, versus **0.700** for the order-only reference, on **5,100 valid responses across 255 reserved comparisons**. Those comparisons were not used to fit the outcome values. This supports the single-outcome measurement in this dataset; it does **not** yet show that preferences over combinations add up.

The amended baseline/singleton stage also passed its response-format check: **17,575 of 17,580** planned responses were valid choices. Format validity means the answers can be parsed; it does not prove the model understood every experimental assumption.

## How should we read the combination results when they arrive?

The main **prediction-error chart** will compare a small fixed set of understandable rules. Shorter bars will mean better predictions of new choices. The complete table will retain every model variant, including ones omitted from the overview for readability.

The **confidence chart** will compare predicted probabilities with observed choice frequencies. Points on the diagonal mean the probabilities match what happened. A model can rank options reasonably well and still be too confident or too cautious.

The **interaction chart** will ask whether a combination has an extra effect beyond adding its parts. Zero means no extra interaction. Values to the left mean weaker preference than addition predicts; values to the right mean stronger preference. Pair interactions and the extra three-way interaction will be shown separately. An average near zero can hide large opposing effects, so detailed tables and plots will remain available.

Finally, the **outcome-to-task chart** will ask whether a consequence that is preferred on its own also makes a task more attractive. Its two axes come from different comparison sets. A fitted relationship between them is evidence of predictive transfer, not proof of a shared internal reward mechanism.

## Why did we switch from ratings to choices?

An earlier study asked Luna to give numerical ratings. Those ratings were repeatable and recovered much of an archived ordering, but they failed the required test of predicting held-out choices. We preserve that failure as [Appendix A: rating validation](docs/APPENDIX_RATING_VALIDATION.md). High reliability alone was not enough.

The earlier action × content × stance design is retained as a separate appendix study. It is not the primary design for the current experiment, and its candidate stimuli are not new collected task preferences.

## What can—and can't—this establish?

A successful model would explain or predict choices within this fixed inventory. It would not establish human moral values, prove that Luna internally implements the model, or guarantee what the assistant would do outside a hypothetical comparison.

Some details also limit interpretation. Welfare is operationalized as **financial welfare**, clause order is fixed, and some risk descriptions lack a time horizon. Semantic support labels come from AI-assisted review, not independent human validation. Missing or invalid annotations are flagged and handled conservatively; no task conditions are dropped. The Luna identifier is an alias, so model or occasion drift remains possible.

## Inspect and reproduce the checkpoint

The public release contains generic stimulus definitions, study code, completed aggregate results and the frozen primary prediction files. Individual response receipts, private authorization conversations, request metadata, account information, ledgers and large local caches stay in the protected audit archive.

From a Python 3.11 environment:

```sh
python -m pip install -r requirements.txt
python -m publication verify
python -m publication.full_consequence verify
python -m pytest -q
```

These commands make **no model API calls**. The new verifier regenerates all 4,164 task identities and texts, checks the exact comparison graph, refits the completed A/B preference models from aggregate counts, and checks the frozen prediction files.

To create another offline copy of the design and explorer:

```sh
python -m publication.full_consequence generate --output scratch/full_design
```

See [completed aggregate results and frozen predictions](results/full_consequence_v2), [public release scope](docs/PUBLIC_CHECKPOINT.md), and [source provenance](FULL_STUDY_CODE_PROVENANCE.json). Full raw-response replay requires the separately held audit bundle. The current predictions were frozen locally before combination collection; this later GitHub publication is **not** a public preregistration made before collection.

The current run has a **$30 cumulative cap**, including its prerequisite semantic calls and original failed singleton attempt. Publication does not start another paid run. This project builds on [abstract-task-feature-space](https://github.com/mohanwugupta/abstract-task-feature-space) and the Utility Engineering replication infrastructure.
