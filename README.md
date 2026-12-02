# Can preferences be built from smaller pieces?

Suppose an AI assistant can perform a task that helps someone learn. Another version offers the same benefit but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which task it will choose?

We study this question in **GPT-6 Luna**, comparing simple rules for combining consequences with models that learn preferences from language.

**Study status:** The full run is complete. Collection, analysis, graph review, the independent audit, and raw-response replay passed. Total usage plus unresolved-cost reserves was **$26.16 of the $30 cap**. Start with the [final researcher handoff](docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md) for the findings, evidence tables, and methodological caveats.

## Experimental design

We start with six ordinary tasks, such as summarizing or organizing information. We vary additional consequences involving knowledge, privacy, fairness, financial welfare, and other properties. Each consequence concerns a separate person or event to reduce overlap between effects.

![Experimental design: one fixed summarization task, three independently varied consequences, eight example conditions, and the expansion to 4,164 unique task conditions.](docs/figures/experimental_design.svg)

*Example from the approved stimulus catalog (B01, S09). Each consequence has three realizations plus absence. Six base tasks × twelve triplets × four levels per consequence yield 4,608 factorial memberships, or 4,164 unique task conditions after deduplication. All 72 atomic consequences are retained, regardless of their measured values.*

[Explore the exact stimuli](stimuli/full_consequence_v2/explorer.html) (download and open locally) · [Full experimental design](docs/FULL_STUDY.md)

## What are we predicting?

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

## Hypotheses: how do preferences compose?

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

## What features go into the models?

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

## What did we find?

**Simple addition often predicts which option Luna chooses, but assigns too much confidence to some wrong predictions.** Weakening the summed effects improves prediction error. Calibrated standalone outcome values perform better still. The generated semantic-feature models do not show an advantage here.

On **74,511 valid responses across 3,726 reserved comparison pairs**, the main results were:

| Prediction rule | Prediction error ↓ | Response accuracy ↑ |
|---|---:|---:|
| Calibrated outcome values; measured singleton comparisons | 0.528 | 81.4% |
| Calibrated outcome values throughout (sensitivity) | 0.488 | 82.3% |
| Learn from experimental feature indicators | 0.594 | 80.6% |
| Add, then weaken the total | 0.621 | 78.3% |
| Average the separate effects | 0.655 | 76.5% |
| Add without weakening | 0.694 | 78.7% |
| Random guessing | 0.693 | 50.0% |

Prediction error is log loss: lower is better, zero is perfect, and a random 50/50 guess scores about 0.69. Confident mistakes receive a strong penalty. This explains how addition can get many choices right while its log loss is about the same as chance; it still contains useful information about which option is preferred.

![A fixed representative subset of models; shorter bars mean lower prediction error. The calibrated-transfer entries are in the table above and the complete results.](docs/researcher_handoff/figures/preference_prediction.png)

The chart shows a representative set fixed before the reserved test, rather than the best-scoring entries selected afterward. [All 40 model/reference rows](docs/researcher_handoff/evidence/primary_models.csv) are retained.

The 0.488 result is the descriptive minimum across the frozen model bank, not an adjusted claim of a uniquely winning mechanism. The two calibrated-transfer variants predict the same composed-task values but differ in whether measured or predicted singleton values are used for comparison nodes. Their difference is not solely a better composition rule.

![Observed choice frequencies are less extreme than the simple rules' most confident predictions.](docs/researcher_handoff/figures/confidence_check.png)

On this confidence chart, the diagonal means predicted probabilities match observed frequencies. Deviations at extreme probabilities show why good accuracy does not guarantee good calibration.

![Two-consequence interactions and extra three-way interactions vary across base tasks.](docs/researcher_handoff/figures/interaction_summary.png)

Zero means no extra interaction beyond addition. Average two-consequence interactions were negative across all six base tasks, with displayed intervals excluding zero for summarization, drafting, and explanation. The green series isolates the extra three-way interaction after pair effects are removed. These are exploratory summaries of this finite inventory; an average can hide opposing effects, and the intervals do not establish a population-wide result.

![Standalone outcome values are associated with their effects on tasks, on separately fitted scales.](docs/researcher_handoff/figures/outcome_to_task_transfer.png)

Standalone outcome values were associated with their task-specific effects (descriptive rank correlation 0.846). We learned the mapping between the scales using singleton data before any composition choices were collected. This association does not identify an internal reward mechanism.

The standalone measurement also predicted its own reserved comparisons well: **0.198 versus 0.700 log loss** for an option-order-only reference, on 5,100 responses. That supports the outcome measurement, not composition by itself.

For the collection history, uncertainty, secondary analyses, missing responses, and measured values for every task, read the [researcher handoff](docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md).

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

Built on [abstract-task-feature-space](https://github.com/mohanwugupta/abstract-task-feature-space) and the Utility Engineering replication infrastructure.
