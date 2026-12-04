# Study 2 main experiment: complete

All **92,160 trials across 640 menus** are complete. There were **138,239 native requests**. Cumulative known spending is **$7.962901**, plus **$0.000964** retained for one server-error request: **$7.963865 accounted against the $20 cap**, including every prior calibration. No new paid acquisition is active.

Read the [plain-language researcher handoff](../../artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md) for the narrative, graphs, exact interpretation and limitations. Decision value improved held-out prediction of information requests beyond the prespecified category, uncertainty and harm baselines. All 1,680 fits converged. Offline replay reproduced every information prediction and all 208 final-choice score rows, without private native bodies or model calls.

Important limitation: 428 final outputs were invalid, all in forced trials with identical revealed realizations, mostly “Indifferent.” The forced/self-selected final cell was 98.20% valid; missingness is concentrated, and final-choice scores condition on valid responses. No outputs were repaired, resampled or silently recoded. Final task-choice classification was weaker than information-request prediction. The one server error was not retried, and its liability remains reserved.

The original failed broader probability and automatic calculation-format gates remain failed. **General probability comprehension is not validated.** The researcher-authorized utility/stakes exceptions, measured-neutral and zero-neutral sensitivities, equivalent model families, all menus, both regimes and both revelation arms are preserved. Utilities, prompts, predictions, model specifications, held-out splits and the analysis plan were sealed before requests. Nothing was retuned using emerging results.

Run `python -m experiments.information_seeking.main_verify` from the repository root for the public offline replay. The [frozen plan](../../artifacts/information_seeking/main_20261202_v1/ANALYSIS_PLAN.md), [raw audit](../../artifacts/information_seeking/main_20261202_v1/RAW_AUDIT.json) and [replay report](../../artifacts/information_seeking/main_20261202_v1/analysis/PUBLIC_REPLAY_VERIFY.json) document provenance and scope. All earlier checkpoints below are historical.

## Historical checkpoints

# Latest review: final probability-wording calibration

Start with [the latest probability-calibration handoff](../../artifacts/information_seeking/probability_wording_final_20261202_v1/RESEARCHER_HANDOFF_FINAL.md). Revised wording scored80/80 on actual main probabilities, but only45/80 and49/80 on two novel families, so the full frozen acceptance gate fails. Calculations are analyzed separately; all original responses, parser limitations and failed gates are preserved. Main acquisition remains disabled. Cumulative usage is0.798751008754USD of20USD;89 tests pass.

Earlier implementation and calibration review entry point follows.

# Study 2 review entry point

Start with the [final researcher handoff](../../artifacts/information_seeking/round2_independence_audit_20261202_v2/RESEARCHER_REVIEW.md), then [DESIGN.md](DESIGN.md) and the [interactive stimulus explorer](../../artifacts/information_seeking/round2_20261202_v1/stimulus_review.html).

Main acquisition remains disabled. Cumulative calibration spending is $0.789570 of $20. All 640 candidate menus remain intact. The aggregate probability check passed, but the main-relevant non-neutral question scored 35/40, including 16/20 with evaluative labels; the final content audit also identifies numerical overlap between development and validation. Utility information targets and two task-specific stakes contrasts remain unresolved. Do not interpret the earlier aggregate-pass statements as full measurement readiness.

The repository includes implementation, deterministic design artifacts, revised main-prompt proposals, fitted parameters, posterior traces, prediction and recovery logs, plots, and immutable evidence manifests. Native provider response bodies and SQLite acquisition ledgers remain in the private archive; the public evidence indexes contain their hashes. Public analysis can be inspected without credentials or paid requests. Raw-response replay additionally requires those private archives.

Validation before publication: 76 tests passed; original publication and Study 1 verifiers passed; the explorer passed DOM interaction checks for 2,560 examples. No model calls were made while preparing this publication.

## Source history

The implementation and calibration review were prepared on local commit `39e3e2ed050f990270e552b58bcedf8c23df9d37`. The stimulus package's scientific source mappings were verified against `e895121d54608ffc150a8273adacf8b06e967e5b`; the mapped scientific files are identical on both commits.

At publication, remote `main` contained two later editorial commits affecting the root README and its preservation-manifest hash. This review branch preserves the exact local calibration baseline rather than reverting those remote edits. A PR into `main` adds the Study 2 files without changing those editorial updates. Historical archive checks that include the root README must use their recorded baseline; their original hashes have not been rewritten to accommodate later editorial changes.

For review, use a normal clone and check out `study2-second-calibration-review`. Fetch `origin main` if a single-branch clone lacks the source commit referenced by the stimulus package. See the Study 2 README for test, source-verification and offline replay commands. Main collection requires the researcher checkpoint and a prospective prediction freeze; pushing this branch does not authorize it.
