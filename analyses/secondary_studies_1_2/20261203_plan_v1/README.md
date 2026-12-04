# Secondary Studies 1–2 — analysis-plan checkpoint

**Researcher review required before new fits.** The requested Phase A–D work is specified in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md). This package contains the proposed methods and structural/software checks, not new scientific results. [CONFIG.json](CONFIG.json) records the exact grids, seeds, thresholds and review gates; the [model registry](MODEL_REGISTRY.csv) and [figure plan](FIGURE_PLAN.csv) label every entry “proposed,” not estimated.

The main proposed choices are:

- Select Stage B utility regularization and order complexity on connected **B-only** logical-edge folds, refitting utilities inside each fold. Keep both display orders together. A separate cross-fitted choice sensitivity uses no Stage D labels.
- Model cross-base order effects symmetrically as z(β_base_i+β_base_j)/2. Keep unseen combinations, unseen base contexts, and seen-task reserved pairs in separate evaluations.
- Test matched marginal contributions with graph-refit uncertainty. A behavioral sign reversal is not a uniquely identified change in intrinsic constituent value.
- Compare a bounded, theory-led model bank with matched training information. Stage B cannot identify pair-context parameters by itself; those models need a separately labeled D-training analysis.
- After review of Phase A, reconcile the entire Study 2 utility/neutral/decline/link system before computing revised information and final-choice predictions. Preserve all640 menus, failed gates and original dispositions.

[CHECKPOINT_1_HANDOFF.md](CHECKPOINT_1_HANDOFF.md) lists decisions for review. [DISCREPANCIES.md](DISCREPANCIES.md) records the sparse-graph validation limitation, missing collaborator implementation and inferential limits. The initial split failure is preserved rather than hidden. The current nested construction protects22–32 edges per outer-training graph to maintain identification; this heuristic is not claimed to prove minimal exclusions; exact coverage and exclusions are in `evidence/B_GRAPH_CHECKS.json` and `study1/B_SPLITS.json`.

Checks performed now: graph-only split construction, independent synthetic equation/safety tests, source preservation, and the completed audit's read-only replay. **No new utility, policy, composition or choice fit has run.** The first test run was red before implementation; the red and green logs are retained. A clean plan replay is:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_secondary.py
```

This command verifies source/plan hashes, graph masks, review state and tests; it does not execute Phase A or acquire data. New fits require checkpoint1 approval; Study2 work additionally requires checkpoint2 approval. This versioned local package does not update the root README or original scientific artifacts.
