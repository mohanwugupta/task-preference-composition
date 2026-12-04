# Studies1–2 secondary analysis — Phase A review

Revising independently selected measurement changes the composition story. Addition improves from **.694 to .455 log loss** without fitting to composed-task outcomes. The method-matched OLS comparison closes **71.0%** of the original transfer/addition gap. Combining standalone values with shared task-based effects scores **.407**. These are retrospective predictions, not proof of an internal addition mechanism.

Start with [checkpoint2 handoff](CHECKPOINT_2_HANDOFF.md) and [Study1 results](STUDY1_SECONDARY_RESULTS.md). The [implemented methods](METHODS_IMPLEMENTED.md),[model registry](MODEL_REGISTRY.csv),[claim matrix](CLAIM_EVIDENCE_MATRIX.csv) and [figure provenance](FIGURE_REGISTRY.csv) trace equations/inputs/fit roles to preserved artifacts. [Researcher teach-back](RESEARCHER_TEACHBACK.md) explains the interpretation.

![Main prediction ladder](figures/A05_prediction_ladder.png)

**Review limitations are part of the result:**the extra marginal GLS fitting panel is blocked by covariance rank;bootstrap percentile coverage is unvalidated under penalized refitting;zero local reversals pass the declared FDR test;and a separate numerical-path invariance probe fails its strict threshold. Recorded-procedure replay and stored-result replay are separately reported. See [DISCREPANCIES.md](DISCREPANCIES.md).

The [source-anchor proposal](study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json) contains all 73 A anchors and 4,164 task anchors with 200 paired draws. It is **not** a completed Study2 bank. New outcomes,neutrals,decline and choice links still require independent-data re-estimation after approval. All 640 menus and original failed gates remain. **Stop at checkpoint 2;Phase B/C not started.**

Offline replay from this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_phaseA.py
python replay_recorded_procedure.py
```

The first independently reconstructs saved features,objectives,predictions and scores;the second refits representative cases with the actual recorded warm-start/count-layout/solver recipe. Optional `verify_phaseA.py --refit-smoke` is the additional stricter cross-path invariance diagnostic;its failed gate is intentionally retained. It must not be presented as passing or confused with the recorded-procedure replay.

The approved plan is preserved under `source/`;authorization is in `RESEARCHER_AUTHORIZATION.json`. All original studies,audit and plan files remain byte-identical. All new fits,simulated wins,predictions,seeds,decisions and source hashes live in this separate versioned directory. No API calls,new stimuli,new acquisition,root README changes or publication occurred.
