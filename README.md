# Can preferences be built from smaller pieces?

Suppose an AI assistant can do a simple task that helps someone learn something. Another version of the task has that same benefit, but also creates a privacy cost. If we know how the assistant values each consequence separately, can we predict which combination it will choose?

That is the question behind **task preference composition**. We study the choices of **GPT-6 Luna** over carefully described hypothetical tasks. We compare simple rules, such as adding the separate effects, with models that learn from the meaning of the task description. We want to understand when these descriptions predict choices—and where the simple account breaks down.

**The full task-consequence experiment is running.** Its stimulus design, single-consequence measurements, baseline/singleton measurements and primary predictions are complete. Results for combined tasks are not final yet. This checkpoint publishes what is finished without presenting an unfinished test as a conclusion.

## What are we actually doing?

We start with six ordinary tasks, such as summarizing or organizing information. We describe additional consequences involving things such as knowledge, privacy, fairness and financial welfare. Different consequences refer to separate people or events, so one effect should not merely restate another.

The complete inventory contains **72 atomic consequences**, **12 groups of three features**, and **4,164 unique task conditions**. Every condition stays in the study. We do not remove consequences because Luna appears to value them weakly.

![Experimental design: one fixed summarization task, three independently varied consequences, eight example conditions, and the expansion to 4,164 unique task conditions.](docs/figures/experimental_design.svg)

*An example from the approved stimulus explorer (B01, S09). The same task is paired with every presence/absence combination of three consequences. Each effect has three concrete realizations, giving four levels per slot, including absence. Crossing these levels over six base tasks and twelve triplets gives 4,608 factorial memberships; identical task descriptions are deduplicated to 4,164 unique conditions. Colors identify effects, not measured preferences.*

First, Luna makes repeated choices between individual outcomes. We then measure how adding just one consequence changes its preference for a task. These are different questions, so their fitted scores have separate scales.

Next, we use the single-consequence task measurements to predict combinations. For example, if adding one consequence changes a task's score by +2 and another changes it by −1, simple addition predicts a combined change of +1. These are preference-score units, not dollars or a claim about moral worth. We also test averaging, weakened addition, and predictions learned from text and semantic descriptions.

**We freeze those predictions before collecting any preferences over combined tasks.** This matters: a prediction cannot be an independent test if we change it after seeing the answer. A separate, later analysis learns from some combinations and tries to predict held-out ones.

You can [download the stimulus explorer](stimuli/full_consequence_v2/explorer.html) and open it locally to inspect the exact tasks. It contains no preference labels. The [plain-language design guide](docs/FULL_STUDY.md) explains the comparisons, safeguards and limitations.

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
