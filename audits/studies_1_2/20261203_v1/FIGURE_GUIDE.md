# Reading the recreated figures

These plots repeat existing analyses, using independently verified numeric arrays. They add no new inferential comparisons or uncertainty intervals. Exact formulas, data files, source-function commit links and denominators are in [FIGURE_REGISTRY.csv](FIGURE_REGISTRY.csv). Regenerate with `MPLCONFIGDIR=/private/tmp/methods_audit_mpl python figures.py`; figures are audit copies and never overwrite originals.

| Plot | What to read | What it cannot establish |
|---|---|---|
| `study1_preference_prediction.png` | Lower response-weighted reserved log loss is better. Six original representative models; all40 score rows remain available. | It is not a ranking-error plot and has no intervals. It does not show that every semantic model has the same result. |
| `study1_confidence_check.png` | Each point compares weighted predicted probability with observed choice fraction inside one of ten probability bins. The diagonal denotes agreement. | Model-specific bins differ in membership. No uncertainty bars; endpoint dependence and utility-estimation uncertainty matter. |
| `study1_interaction_summary.png` | Each base's unique-condition average double-task residual and extra triple contrast, with original100-graph-refit percentile intervals. | Negative extra triple interaction is not a constituent's valence reversal. These are finite-inventory conditional graph intervals. |
| `study1_outcome_to_task_transfer.png` |432 singleton-minus-base increments versus standalone outcome utilities, with the original global affine calibration line. | These are **one-consequence** tasks, with shared measurement nodes; no multi-consequence prediction is tested by this plot. |
| `study2_information_requested.png` | Percent choosing a category among valid self trials that offered it; forced and optional separate. | Denominators differ by availability. Bars do not sum to100; no causal interpretation or new intervals. |
| `study2_theoretical_comparisons.png` | Positive means adding value information improves held-out log loss over the named comparator. Original20-family bootstrap intervals. | Conditional predictive relevance, not a unique internal mechanism. Families share semantic categories; utility-bank uncertainty is handled modularly, not by a full joint posterior. |
| `experimental_design.svg`, `study2_experimental_design.svg` | Preserved editorial illustrations of structure. | These are not exact sent prompts, empirical counts, or model outputs. Use PROMPT_WALKTHROUGH.md for actual conversation records. |

The six main tables include the full40-row Study1 bank,192 saved secondary scores, five measurement sensitivities,1,680 Study2 information-fit cases,208 frozen final-choice scores and four prespecified design contrasts. Their definitions and split/inference scopes are recorded separately in the registry. No new count-performance, context-valence, direct utility/request or stakes×likelihood plot was added.

Visual QA inspected the recreated raster output for legible labels, intact axes and no clipping. Rendering uses audit styles; equality is checked on the plotted numerical arrays rather than pixels. The theoretical comparison labels were expanded into plain language while retaining exact model IDs in the provenance tables.
