# Studies 1–2 methods audit — researcher review

The archived computations reproduce within the frozen numerical tolerances. **That establishes traceability, not theoretical validity.** The three most consequential findings are:

1. Study 1's similarity and context models test limited operationalizations. The bounded kernel is nearly uniform here; contextual embeddings with a fixed readout do not directly model a constituent's changing valuation. Weak scores do not reject those broader theories.
2. Study 2 information accounts overlap. Category-adjusted entropy and realization-difference probability are the same unpenalized logit family on this inventory; forced uniform VOI is proportional to conditional utility range. Better VOI prediction supports relevance conditional on this bank, not a unique internal mechanism.
3. Final-choice interpretation remains uncertain. Equal-state trials plus transported position bias explain much of below-50% hard accuracy alongside better-than-uniform log loss. The428 invalid forced endpoints and failed99% forced/self gate remain; scores are conditional on valid replies.

This is offline work package1 from the December3,2026 meeting. All existing scientific artifacts and root documentation remain unchanged. No paid calls, new data, model retuning or new secondary analyses were performed. The package is on local branch `audit/studies-1-2-methods-20261203` in a separate worktree; it has not been merged or published. **Stop for researcher review.**

## Read the package

| Researcher question | Start here |
|---|---|
| What was implemented and what does it test? | [Audit report](AUDIT_REPORT.md), [claim-evidence matrix](CLAIM_EVIDENCE_MATRIX.csv) |
| Exact equations, scales, preprocessing, all model families and holdouts? | [Study1 methods](STUDY1_METHODS.md), [Study2 methods](STUDY2_METHODS.md), [2,125-row variant registry](MODEL_REGISTRY.csv) |
| Can I follow a real stimulus through every calculation? | [Worked examples](WORKED_EXAMPLES.md), numeric ledgers in `evidence/study1/` and `evidence/study2/` |
| What did Luna actually see? | [Exact prompt walkthrough](PROMPT_WALKTHROUGH.md), with roles/settings and all four Study2 arms/regimes |
| What do the graphs and tables mean? | [Figure guide](FIGURE_GUIDE.md), [14-entry provenance registry](FIGURE_REGISTRY.csv), `figures/` |
| What should happen in work packages2 and3? | [Prioritized discrepancies](DISCREPANCIES.md), [teach-back](RESEARCHER_TEACHBACK.md) |
| What was independently checked, and what remains historical evidence? | [Machine results](AUDIT_RESULTS.json), [source pins/hashes](SOURCE_MANIFEST.json), [scratchpad](SCRATCHPAD.md) |

## Numerical verification

| Check performed now | Coverage | Maximum absolute discrepancy |
|---|---:|---:|
| Study1 frozen task predictions |39×4,164 values|2.34×10⁻¹⁵|
| Study1 reserved score bank |40 rows;74,511 valid replies|6.58×10⁻¹⁰|
| Study1 original endpoint-weight intervals |1,000 replicates per comparison|4.97×10⁻¹⁰|
| Study1 existing secondary scores |192 rows;no new fits|5.56×10⁻¹⁷|
| Study2 point predictor enumeration |24 banks×640 menus|5.69×10⁻¹⁴|
| Study2 saved information fit replay |1,680 objectives/probabilities/scores|5.56×10⁻¹⁶|
| Study2 frozen final-choice scores |208 rows|2.04×10⁻¹⁴|

The fixed tolerance is float64 absolute1e−9 plus relative1e−7; identities/counts/labels are exact. All39 primary variants plus chance are accounted for. Six numerical plots were recreated without new inference, and two editorial SVG illustrations were copied. The existing Study1 baseline and Study2 main official verifiers passed with network/API-client guards. Tests include deliberately corrupted synthetic labels, utility/score, hidden-value leakage, neutral reference, training scaler and probability sums; no archive was corrupted.

## Run the audit

From this directory, with Python3.11 and the pinned package versions in `SOURCE_MANIFEST.json` (NumPy2.2.6, SciPy1.16.1, pytest8.4.1; Matplotlib3.10.5 for figures):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_audit.py
```

This default command is read-only: it checks all original tracked source hashes, the package seal, independent real-number examples and all14 regression tests. It uses no API client or network. To replay the full already-reported calculations into the **audit directory only**, use:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_audit.py --full-reference
```

The full replay requires the protected archived representation caches and saved secondary fit inputs at the locations pinned in `EXTERNAL_SOURCE_MANIFEST.json`; the default check and selected vector examples do not. Full replay checks existing saved estimates, not new fits. Its timestamp logs are intentionally outside the scientific package seal. The official-verifier execution logs and zero-attempt guards are in `evidence/official_runs/`; the historical Study1 baseline must be used for its old preservation manifest.

## Provenance and limits

Scientific source pins: Study1 `e895121d54608ffc150a8273adacf8b06e967e5b`; Study2 `a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e`. Later editorial README/SVG sources are separately pinned to local `origin/main` at `6a7f6f8f19585c9a0fe760e69b917b1433137ae8`; no fetch was performed, so current server freshness is not asserted. All6,008 original tracked files and922 external scientific inputs were inventoried before independent calculations.

Study2 prompts are independently reconstructed and match all recorded request hashes; native provider bodies were not opened. Six selected Study1 request payloads were read from the immutable ledger. A new metadata-only check verifies recorded freeze/start ordering and unchanged ledger snapshot hashes; complete provider-receipt/server authenticity and original cost forensics remain historical certificates. The full meeting transcript was read locally and hashed, not copied. Selected exact embedding vectors and pinned helper code are included; full private caches are not bundled.

Next review priorities: **WP2:** define contextual marginal/valence estimands and assess fair similarity/context controls. **WP3:** use equivalence-aware comparisons and resolve the final-choice position/tie/missingness interpretation before mechanistic claims. Broader probability validation or omitted-information controls require later experimental work.
