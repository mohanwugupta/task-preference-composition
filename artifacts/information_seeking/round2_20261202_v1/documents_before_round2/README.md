# Study2: feature prioritization

This is a separate offline implementation. Study1 sources/results are preserved. The supplied candidate inventory is reused; no replacement stimulus text is generated. Paid dispatch is disabled and the previous study budget is not inherited.

Start with [the final researcher review](../../artifacts/information_seeking/offline_20261202_v3/RESEARCHER_REVIEW.md), [DESIGN.md](DESIGN.md), and [the interactive explorer](../../artifacts/information_seeking/offline_20261202_v3/stimulus_review.html). The20 new outcome utilities,120 new singleton increments, explicit-neutral equivalence and decline remain unmeasured. Simulated utilities are never empirical inputs.

From the repository root, using Python3.11:

```sh
python -m pip install -r experiments/information_seeking/requirements.txt
python -m publication verify
python -m publication.full_consequence verify
python -m pytest -q tests experiments/information_seeking/tests
python -m experiments.information_seeking.build --output artifacts/information_seeking/new_version
python -m experiments.information_seeking.audit_offline --output artifacts/information_seeking/new_version
node experiments/information_seeking/check_explorer.cjs artifacts/information_seeking/new_version/stimulus_review.html
python experiments/information_seeking/vendor/check_design.py artifacts/information_seeking/new_version/sequence_factors.csv --compare regime arm --balance assigned swap
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.recovery --output artifacts/information_seeking/new_recovery --seeds 50
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.final_recovery --output artifacts/information_seeking/new_final_recovery
```

Every output directory must be new; immutable seals refuse mismatched overwrites. The build reuses supplied menus; it does not execute the package generator. Generated trial JSONL is gzip-compressed to preserve exact prompts efficiently. Stage2 self-selected prompts must include only the actual stage1 response from that trial.

The tokenizer vocabulary is a static public asset. The tested environment cached it in `/private/tmp/study2_tokenizer`; another environment may download it once. It makes no model API call. The estimated budget uses `o200k_base` as an approximation and retains conservative byte-based bounds. Library pins in this module are additive; Study1 dependency files are unchanged.

## Stage gates

1. Review sources, exact wording, full design, semantic caveats, recovery limitations and proposed costs. No paid calls.
2. Obtain a new explicit Study2 calibration budget and approved measurement criteria. Collect independent endpoints/neutral/decline/comprehension/bridge data with an audited adapter; freeze fits after held-out acceptance.
3. Check empirical stakes separation and uncertainty. Recompute all priors, optional VOI and recovery using measured calibration. Return for main-design and budget review.
4. Only then freeze every main prediction and activate a reviewed paid adapter. `authorize_live` currently always raises; fake-client integration is the only supported dispatcher.

The source package’s low/high labels describe nominal magnitude, never an empirically established preference range. Failure of a calibration or recovery criterion must be reported, not resolved by silently dropping conditions. The remaining analysis plan is in `analysis.py`; its clustered intervals, group checks and Holm adjustment are reusable offline primitives.
