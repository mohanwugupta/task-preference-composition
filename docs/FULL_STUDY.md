# The experiment in plain language

We are testing whether knowing how an AI values separate consequences is enough to predict how it values combinations. The practical distinction is between a task's requested work and its additional effects. Summarizing a note is the work; an independently stipulated benefit or cost is an additional effect.

The design keeps six base tasks, 72 atomic consequence wordings, and 12 feature triplets. Each selected feature has three realizations and can also be absent. Crossing those choices produces 4,608 factorial memberships. Some memberships refer to the same task, so there are **4,164 unique conditions**: six baselines, 432 singletons, 1,782 two-effect tasks and 1,944 three-effect tasks. Repeated membership is not an independent replication.

## Why the shared framing matters

Broad benefits can accidentally include other manipulated effects. A general claim that someone is better off might already include saved time, knowledge or privacy. The semantic revision therefore narrows welfare to separate financial events. It also makes beneficiaries and events distinct, states that unlisted experimental effects remain unchanged, and separates future tasks mentioned in different effects. These stipulations reduce ambiguity; they cannot guarantee identical interpretation by the model.

## The order of the study

1. **Measure outcomes on their own.** All 72 atomic outcomes are compared, with a conventional no-change reference. Reserved comparisons test the fitted measurement before task-combination results are used.
2. **Measure one added effect at a time.** Baselines and all 432 singleton tasks establish task-specific preference changes. No weak or inconvenient feature is removed.
3. **Make and freeze combination predictions.** Thirty-nine primary model variants produce predictions for every task and comparison before the first composed-task preference is requested.
4. **Collect choices over combinations.** The main models cannot be updated using these answers. A separate secondary analysis may train on some combinations, with complete task groups held out.
5. **Freeze the secondary models, then collect the reserved test comparisons.** This keeps the final test answers out of both fitting procedures.

The planned primary measurement has 416,040 requests. Each logical comparison is asked ten times in each option order, because answer position can influence a choice. The estimator accounts for that position effect.

## What a preference score means

We use Bradley–Terry as the primary estimator. It assigns values whose differences predict choice probabilities. The origin is conventional, and an outcome measured alone does not automatically share a scale with a task. We therefore learn the outcome-to-task relationship rather than simply adding scores from incompatible scales. The original Thurstonian estimator remains a robustness comparison.

The simple additive prediction sums **task-specific changes** measured in the singleton stage. Averaging and weakened addition are alternatives. Other models learn from words, contextual embeddings or generated semantic propositions. A separate composition-trained analysis includes explicit interactions and nonlinear semantic predictors.

For three consequences, the residual from simple addition combines pair interactions and an extra three-way interaction. We report both. Calling the whole residual a pure three-way effect would be incorrect.

## Reading uncertainty and limits

Choices share tasks, so comparisons are not independent rows. The analysis preserves that dependence through endpoint-weight sensitivity checks and parametric graph refits. The latter propagate uncertainty in the singleton anchors into composed-task estimates. These are finite-inventory analyses; they do not establish a population of arbitrary tasks.

The stimulus set has fixed clause order and no paraphrase manipulation. Welfare means financial welfare here. Some risk horizons remain unspecified. AI-assisted semantic review can be incomplete or mistaken; the raw feature arms, conservative grounded arms, explicit full-text fallbacks and missingness records remain separate. The meaning of a good semantic prediction is predictive usefulness, not proof of an internal causal representation.

The first singleton attempt had too many non-choice responses. It remains a separate attempt. The researcher approved an explicit no-additional-effects instruction, forced choice when indifferent, and a larger output cap. The amended measurement passed the unchanged 99% validity criterion. Transport failures retain their possible charges and missing observations; they are never coded as losses or automatically repeated.

## Public and protected materials

This repository's public front door regenerates the generic revised inventory and checks completed aggregate results without API credentials. The exact private review package, historical source mappings, approvals, per-repetition records, raw provider responses and local ledger remain preserved in the audit archive. Historical source utilities are provenance, not measurements of the revised sentences.

The publication exposes aggregate results and a locally frozen prediction snapshot after collection had started. It does not claim a public pre-collection timestamp. Full audit replay requires the protected bundle; public aggregate verification is useful but does not replace it.
