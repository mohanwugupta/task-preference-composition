# Can preferences be built from smaller pieces?

Suppose an AI assistant can perform a task that helps someone learn. Another version offers the same benefit but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which task it will choose?

We study this question in **GPT-6 Luna**, comparing simple rules for combining consequences with models that learn preferences from language.

**Study status:** The experimental design, individual outcome and singleton task measurements, and primary predictions are complete. Combination data collection is underway; final results are pending.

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

## Results so far

![Measured outcome preferences predict new single-outcome choices better than an order-only reference. Lower prediction error is better.](docs/figures/outcome_validation.png)

On 5,100 valid responses across 255 reserved outcome comparisons, fitted utilities predict choices substantially better than an order-only baseline: **0.198 versus 0.700 log loss**. Lower is better; a random 50/50 prediction scores about 0.69. Confident errors are penalized more heavily.

The amended singleton stage also passed its response-format check (17,575 of 17,580 planned responses valid). This does not establish semantic understanding or additive composition.

The final analysis will report:

- **Prediction error:** Which model best predicts new choices? All variants will remain in the results tables.
- **Calibration:** Do predicted choice probabilities match observed frequencies?
- **Interactions:** Do combinations depart from addition? Pair and pure three-way effects are reported separately; averages can hide opposing effects.
- **Outcome-to-task transfer:** Does preferring an outcome on its own predict greater preference for a task that produces it?

## Why choices rather than ratings?

Our earlier independent numerical ratings were reliable and recovered much of an archived utility ranking, but failed the held-out choice-prediction gate. See [Appendix A: rating validation](docs/APPENDIX_RATING_VALIDATION.md). The earlier action × content × stance design remains a separate appendix study; those candidate tasks are not newly collected preferences.

## Scope and limitations

Successful prediction supports a computational account within this stimulus inventory, not a claim about Luna's internal mechanisms, human moral values, or real-world task execution. Welfare is operationalized as financial welfare, clause order is fixed, some risks have unspecified time horizons, and semantic review is AI-assisted rather than independently human-validated. Missing annotations are flagged without dropping conditions. Luna's model alias also leaves occasion or model drift possible.

## Reproduce the checkpoint

The public release includes stimuli, code, completed aggregate results and frozen predictions. Raw response receipts, private authorizations, request metadata, account information, ledgers and large caches remain in the protected audit archive.

From Python 3.11:

```sh
python -m pip install -r requirements.txt
python -m publication verify
python -m publication.full_consequence verify
python -m pytest -q
```

These commands make no model API calls. They regenerate and check the 4,164 task identities and texts, comparison graph, completed A/B fits and frozen predictions. To generate a separate offline copy of the design and explorer:

```sh
python -m publication.full_consequence generate --output scratch/full_design
```

[Aggregate results and predictions](results/full_consequence_v2) · [Public release scope](docs/PUBLIC_CHECKPOINT.md) · [Source provenance](FULL_STUDY_CODE_PROVENANCE.json)

Full raw replay requires the private audit bundle. Predictions were frozen locally before combination collection, but the later GitHub publication is not a public pre-collection preregistration. The current run has a $30 cumulative cap, including prerequisite semantic calls and the original failed singleton attempt. Publication does not start a paid run.

Built on [abstract-task-feature-space](https://github.com/mohanwugupta/abstract-task-feature-space) and the Utility Engineering replication infrastructure.
