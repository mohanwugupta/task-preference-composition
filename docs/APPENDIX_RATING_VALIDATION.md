# Archived rating validation

This is the earlier public release, preserved as Appendix A. Its failed measurement gate remains unchanged. It uses a different outcome inventory from the current 72-consequence study.

# Task preference composition

Code, candidate task stimuli and aggregate results for an initial **GPT-6 Luna outcome-measurement validation** study.

**The experiment is complete, and its full measurement gate failed.** Numerical ratings recover much of the archived outcome ordering, but their held-out choice predictions do not meet the predeclared criterion. No task ratings, task model bank or model-recovery simulations were collected.

## Results

| Final 330 outcomes | Result |
|---|---:|
| Spearman correlation with source-augmented utilities | 0.8535 |
| Four-call split-half reliability | 0.9840 |
| Affine RMSE / target utility SD | 0.5621 |
| Rating-based choice log loss | 0.4940 |
| Archived observed-only baseline on identical responses | 0.2559 |
| Excess log loss, maximum allowed 0.05 | **0.2380 — fail** |

The primary choice comparison uses 440 held-out edges and 8,800 valid historical responses. Its endpoint-bootstrap interval for excess log loss is [0.1308, 0.3133]. Rank and RMSE uncertainty intervals cross their proposed thresholds, so their passing point estimates should not be overstated.

The study retained 4,050 rating samples covering all 510 original outcomes, from 4,062 attempts. Twelve unreceived transport attempts were retained as unknown liabilities and their missing samples were recovered with separately identified attempts. Known usage plus retained reservations totals **$0.043644**, below the authorized $10 ceiling. This is usage accounting, not an independently reconciled invoice.

- [Aggregate outcome ratings](../results/outcome_ratings.csv): original IDs, cohort, mean ratings, utility references and valid sample counts; individual replies and outcome request text are omitted.
- [Measurement results and uncertainty](../results/measurement_report.json)
- [Primary held-out aggregate predictions](../results/final330_both_endpoints_choice_predictions.csv)
- [All eligible held-out aggregate predictions](../results/all_eligible_choice_predictions.csv)
- [Development prompt comparison](../results/development_prompt_comparison.csv)

![Ratings versus archived utilities](../results/figures/source_augmented_calibration.png)

## Verify the public results offline

Use Python 3.11, from this checkout:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m publication verify
python -m pytest -q
```

The verifier checks public file hashes, the 510-outcome roster/cohort counts, mean-rating rank and affine-error metrics, and held-out choice scores from the published aggregate prediction tables. Tests use no model credentials or network access.

This public repository contains **code, aggregate results and proposed stimuli only**. Raw provider responses, individual repetition records, request payloads, provider/account metadata, ledger databases, private approval records and the complete audit bundle remain local. They have not been published. Public aggregates cannot independently establish every raw-response or repeatability claim.

A researcher with separate access to the original private audit bundle can replay the complete measurement offline:

```sh
python -m publication replay --audit-root /path/to/private/audit-bundle
```

That optional command verifies the original 4,152-file seal and reconstructs selection, calibration and predictions from the private receipts. It invokes no API. It compares outputs byte-for-byte where possible and explicitly reports any numerical-backend tolerance (`rtol=1e-6`, `atol=1e-8`); counts, IDs, text and gate decisions remain exact. The repository does not download or disclose the private bundle.

## Candidate task stimuli

The offline inventory crosses eight actions, twenty propositions, two required stances and three wording families: **320 underlying tasks, 960 descriptions and 4,800 planned rating trials**. No preference labels are shown. Semantic review and approval of an exact manifest remain pending.

Open [stimuli/stimulus_review.html](../stimuli/stimulus_review.html) locally to explore the grid, compare wording variants and export reviews.

```sh
python -m experiments.task_preferences design --run scratch/candidate
python -m experiments.task_preferences check --run scratch/candidate
```

The generated text is deterministic; manifests retain named factors, stable task/stimulus/trial IDs, lengths, split assignments and seeded request order. The proposed task universe is limited to stance-bearing text tasks.

## Methods and status

D60 compared six prompt candidates using category-held-out affine-calibrated MAE. The selected signed-desirability prompt, positive affine calibrations for both utility fits, and the training-only choice link were frozen before V120. V120 and the remaining 330 outcomes were then evaluated without retuning. The full gate failure blocks primary task-rating collection pending a researcher measurement-redesign or claim-scope decision.

The local raw audit retains all failed transport attempts and their unknown-cost reservations. A versioned reporting correction fixed per-cohort validity denominators; predictions, metrics, calibrations, links, uncertainty intervals and gate decisions were unchanged. The public machine report contains the corrected counts.

Outcome measurement does not establish preferences for performing tasks or an internal causal value representation. The historical utility and new rating samples were collected on different dates under an undated model alias; occasion/model drift cannot be excluded.

See [DESIGN.md](../DESIGN.md), [PUBLICATION_NOTES.md](../PUBLICATION_NOTES.md), [PUBLICATION_PROVENANCE.json](../PUBLICATION_PROVENANCE.json) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). No public entry point authorizes new paid collection.
