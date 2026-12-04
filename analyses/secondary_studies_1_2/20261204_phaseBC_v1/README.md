# How measured values relate to information requests and later choices

This offline secondary analysis asks whether independently measured values help explain what Luna wants to learn and how it chooses afterward. It preserves the completed experiment and its original results.

Measured magnitude improves information-request prediction even after uncertainty, harm and decision value are included. The accounts overlap mathematically, so this does not establish a uniquely intrinsic information motive. Later choices expose a separate problem: the independent choice calibration misses strong A/default behavior on ties and does not explain optional decline behavior well.

Read the [researcher handoff](CHECKPOINT_3_HANDOFF.md) first, then the [full results and figures](STUDY2_SECONDARY_RESULTS.md). [Methods](METHODS_IMPLEMENTED.md), [worked example](RESEARCHER_TEACHBACK.md), [model registry](MODEL_REGISTRY.csv), [claim matrix](CLAIM_EVIDENCE_MATRIX.csv) and [figure provenance](FIGURE_REGISTRY.csv) trace the explanation to code and data.

![Information prediction](figures/B03_information_prediction.png)

![Ties and final choices](figures/C01_ties_and_position.png)

All 640 menus, both stakes/likelihood manipulations, both choice regimes and both revelation arms remain. The new calculations use existing calibration/main observations only; no API calls or additional spending occurred. The source-anchor proposal and historical artifacts remain unchanged. Stop at checkpoint 3 before Phase D.

Offline checks: `python verify_secondary.py`; additional checks and full hash verification are recorded under `evidence/`. Exact pinned private calibration inputs are required to regenerate the initial count export; exported count tables suffice for downstream numerical replay. No network fallback is provided.
