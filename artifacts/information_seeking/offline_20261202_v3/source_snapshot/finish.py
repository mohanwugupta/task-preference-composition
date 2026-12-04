"""Compile review-only evidence and human-readable handoff. Never acquires data."""
from pathlib import Path
import collections,itertools,json,shutil,sys
import numpy as np
from .common import HERE,REPO,SOURCE,read,sha,freeze,csv_write
from .sources import inventory
from .recovery import features

def run(root,recovery):
    root=Path(root);recovery=Path(recovery)
    summary=read(recovery/'SUMMARY.json');final=read(root/'final_choice_recovery/SUMMARY.json')
    shutil.copytree(recovery,root/'recovery')
    frozen=read(root/'source_manifest.json');checks=read(root/'DESIGN_CHECKS.json');audit=read(root/'OFFLINE_AUDIT.json');budget=read(root/'budget_estimate.json')
    moderate=[r for r in summary['summaries'] if r['signal']==1.5]
    forced=[r for r in moderate if r['decline'] is None]
    recovery_table='\n'.join('| '+r['generator']+' | '+f"{r['correct_family']:.0%}"+' | '+f"{r['within_005_of_best']:.0%}"+' |' for r in forced)
    menus,_,atoms=inventory();collinearity=[]
    for D in [None,-8,0,8]:
        X,_,_=features(menus,D);x=X[:,:,[8,9,10,11,12,13]];x=(x-x.mean(axis=1,keepdims=True)).reshape(-1,6)
        scale=x.std(axis=0);z=x/np.where(scale<1e-10,1,scale)
        correlation=np.corrcoef(z,rowvar=False);condition=float(np.linalg.cond(z))
        collinearity.append(dict(decline=D,columns=['range','entropy','probability_A_B_differ','variance','expected_negative','voi'],rank=int(np.linalg.matrix_rank(z)),condition_number=condition if np.isfinite(condition) else None,correlation=[[float(v) if np.isfinite(v) else None for v in row] for row in correlation],scope='Synthetic1.5x high-utility scenario, within-menu centered; not empirical high-endpoint values'))
    freeze(root/'predictor_collinearity.json',collinearity)
    semantics=[]
    for a in atoms.values():semantics.append(dict(outcome_id=a['id'],status=a['status'],text=a['text'],source_id=a['archived_outcome_id'] or a['seed_outcome_id'],review='Supplied author review plus agent source/static inspection; not independent human validation',concern='Neutral equivalence unmeasured' if a['direction']=='no_change' else 'Magnitude does not establish utility or severity; scope/beneficiaries require researcher review' if 'high' in a['id'] else 'Exact Study1 text verified'))
    csv_write(root/'semantic_review_ledger.csv',semantics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,ax=plt.subplots(figsize=(10,5.5));ax.barh([r['generator'].replace('_',' + ') for r in forced],[r['correct_family'] for r in forced],color='#087dbb');ax.axvline(.8,color='#cf6300',ls='--',label='Proposed80% target');ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.invert_yaxis();ax.set_xlabel('Exact generating family selected on held-out groups');ax.set_title('Can we tell the information-seeking policies apart?');ax.legend(loc='lower right');fig.text(.02,.02,'Forced choice · moderate synthetic signal ·50 seeds each. Nested models can make nearly identical predictions.',fontsize=9);fig.tight_layout(rect=(0,.05,1,1))
    for suffix in ['png','svg']:fig.savefig(root/('recovery_overview.'+suffix),dpi=160)
    plt.close(fig)
    requirement_rows=[
        ('Reuse supplied candidate stimuli','640 menus; original package/manifests hash verified','PASS'),
        ('Verify Study1 mappings','72 atomic outcomes;432 singleton joins;20 reused candidates and all exact source blobs','PASS'),
        ('Independent20/120 calibration','Executable anchored fit plus complete frozen request plan; no empirical responses','PENDING ACQUISITION AUTHORIZATION'),
        ('Neutral controls and decline','5 outcome/30 task neutral targets;90 task anchors; independent held-out link groups','IMPLEMENTED; EMPIRICALLY PENDING'),
        ('Measured low/high separation','10 contrasts retain unknown high range; no copied seed utilities','UNCONFIRMED; MAIN GATE BLOCKED'),
        ('Complete factorial and matched draws','92160 trials;3840 common-draw clusters;8304 identical-option trials retained','PASS'),
        ('Random revelation and label swap','Two assigned reveals per eligible category per six-rep cell;3 swaps;each category×swap once','PASS'),
        ('Realization display order','All six permutations per category/cell; not full crossing of three categories orders','PASS WITH STATED LIMIT'),
        ('VOI and choice regimes','Exact27-state integration; independent729-joint-state test; forced/optional implementation','PASS; OPTIONAL PRIMARY CALIBRATION PENDING'),
        ('No hidden leakage and reproducibility','92160 saved records replayed and renderer invariance checked','PASS'),
        ('Recovery','4800 acquisition cases +4800 final-choice cases;50 seeds×three signal regimes','COMPLETED; MIXED IDENTIFIABILITY'),
        ('Explorer','2560 actual manifest examples; filters and reveal flow tested with pure DOM;browser host unavailable','FUNCTIONAL CHECKS PASS; VISUAL QA PENDING'),
        ('Budget and authorization','153000 proposed calls including calibration/pilots;no new cap;zero paid calls','STOPPED AT OFFLINE CHECKPOINT'),
        ('Preserve Study1','123 manifest files +historical rating manifest unchanged;both original offline verifiers pass','PASS')]
    csv_write(root/'requirement_checks.csv',[dict(requirement=r,evidence=e,status=s) for r,e,s in requirement_rows])
    requirements='\n'.join('| '+r+' | '+e+' | '+s+' |' for r,e,s in requirement_rows)
    report=f'''# Study2 researcher review and handoff

**December2,2026. Offline implementation complete for researcher review; paid acquisition disabled.** No new model calls were made. This package contains designs, calibration plans and simulations, not measured Study2 preferences. The former Study1 $30 authorization is not reused.

## What we are trying to learn

When Luna must choose between incompletely described tasks, does it ask about the category that its independently measured values predict would be most useful? The main observation is which of three categories it reveals. Its later hypothetical task choice is a converging test. Category familiarity, uncertainty and potential harm are competing explanations. Information selection is observable behavior, not a measurement of neural attention or an internal reward function.

## What is ready

The supplied inventory was reused without changing endpoint wording or selecting substitutes:640 menus,15,360 presentation cells and92,160 trials. Both forced A/B and optional A/B/DECLINE are crossed with self-selected versus randomized revelation. There are46,080 category-selection responses and92,160 final-choice responses in the proposed main run, or138,240 calls. The activity bundle is independently crossed with the consequence bundle.

The source package pins Study1 commit `{frozen['study1_commit']}`. Its five Git blobs match the completed local repository byte for byte. All72 atomic utilities and432 task-specific singleton joins were checked, including IDs, exact wording, reference centering and numerical finiteness. The exact frozen affine map is loaded from parameters, not rounded report prose: intercept `{frozen['affine']['intercept']}`, slope `{frozen['affine']['slope']}`. It is applied only to active consequences; neutral contributes zero as a prospective assumption to be checked. The secondary predictor uses measured activity-specific increments; weakened-sum and mean models are separate sensitivities.

Exact information value integrates all27 states of an option and all nine ordered reveal pairs. It asks how much better the best expected choice becomes after seeing a category. The implementation handles nonlinear utilities and an outside option, and passes uniform-range, symmetric-probability, affine-shift and independently enumerated729-joint-state tests. It uses priors rather than the actual future draw.

## What cannot be confirmed offline

The package adds **20 new standalone outcomes and120 new single-consequence task realizations**. Their utilities are not in Study1. All10 nominal low/high contrasts therefore remain unconfirmed. Larger dollars, time or affected populations could produce saturated, nonmonotonic or differently signed preferences. None of those endpoints inherits its seed utility, and the primary prediction seal rejects missing calibration.

The calibration plan contains independent A and B comparisons against exact archived anchors, separate old-text bridge comparisons, five explicit-neutral outcome checks,30 explicit-neutral versus omission task checks, and90 decline/choice-link anchors spanning all six activities and composition sizes. Decline is estimated on the anchored B scale; it is not set to the arbitrary B01 origin. Training and held-out calibration task groups are disjoint. A120-request objectively scored probability-comprehension pilot is separate from main trials. The total proposed calibration/control/link schedule is14,640 requests, plus120 comprehension requests.

Positive sensitivity and regime-specific physical-position trends can be fit from independent data. A common-sensitivity comparison is supported. The current position link uses one centered linear position trend per regime, not unrestricted label×position terms; a richer link requires an identified reviewed extension. Held-out calibration must assess adequacy before optional predictions are primary. The exact archived unit-sensitivity link remains a mandatory forced-choice benchmark.

Stakes acceptance needs measured low/high ranges, both signs and paired uncertainty. Proposed targets are a range ratio≥1.25 and≥80% of uncertainty draws showing a positive range difference; these are planning defaults awaiting review. `stakes_readiness.csv` deliberately has missing high-range cells. If a contrast fails, retain it and request an explicit probability-only exception or revised/calibrated candidate package; do not silently drop or relabel it.

## What recovery found

The acquisition simulation ran **{summary['simulation_cases']:,} cases**: eight generators×50 seeds×three signal strengths×forced plus three decline-threshold sensitivities. Twelve fitted candidate policies include position, category, range, entropy, A/B-difference probability, variance, harm, exact VOI and hybrids. Training-only standardization and fixed regularization are used. Five rotating held-out blocks of two category pairs keep menu families, matching arms/regimes and repetitions together. This simulation split is not identical to the planned leave-one-pair-out analysis. Six acquisition repetitions are represented by counts per menu/display cell; initial acquisition depends on priors, so it never consumes hidden draws.

For moderate-signal **forced choice**, exact-family selection was:

| Known generator | Exact family selected | Generator within0.005 log loss of best |
| --- | ---: | ---: |
{recovery_table}

**The strict80% exact-family target does not pass uniformly.** Nested policies and nearly equivalent uncertainty predictors often exchange places with tiny held-out score differences. Do not turn “within0.005” into proof of successful unique recovery. The full confusion matrix, score vectors, coefficient errors and menu-family clustered interval coverage are retained in `recovery/`. Optional results vary with the outside threshold; no optional threshold in these simulations has been empirically calibrated. `predictor_collinearity.json` reports rank, condition numbers and correlations.

There are also **{final['cases']:,} final-choice recovery cases**, crossing four utility predictors, three choice sensitivities, both revelation policies and the four choice/threshold settings, with50 seeds. They reuse the actual six hidden-state draws per menu, with the first category-display order only. Exact-family recovery ranges from **{min(r['correct_family'] for r in final['summaries']):.0%} to{max(r['correct_family'] for r in final['summaries']):.0%}** across settings. These are known-link tests conditional on the supplied menu inventory, not unconditional power estimates after an unknown calibration. The nonlinear weakened-sum and mean alternatives are explicitly included.

For simulation only, high-endpoint utilities were set to1.5×their archived seed values. Those numbers are labeled synthetic and isolated in recovery code. They were not written into empirical utility inputs, did not establish stakes separation, and are not primary predictions. Archived uncertainty is separately propagated through100 product draws of the saved A/B refits for the160 all-low menus, with the affine map re-estimated per draw; within-stage covariance is retained. This does not supply uncertainty for the20 new endpoints. Full recovery across alternative high-utility multipliers, unmodeled probability distortion, separate risk aversion, and a misspecified observation link remains limited; rerun recovery after real calibration before treating the design as scientifically ready.

## Randomization, ties, and causal interpretation

Six hidden coordinates are sampled IID within a menu draw using independent named SHA256-seeded RNG streams. Exactly3,840 menu×replication hidden draws are shared across category order, both choice regimes and both revelation arms. No ties were rejected:8,304 trial rows have completely identical realized options. Common draws are intentional dependence, not independent observations.

Within each eligible menu/order/regime random-arm cell, each category is assigned twice in six repetitions; each assigned-category×A/B-swap combination occurs once. Realization display uses all six permutations per category across repetitions, not a full6³ Cartesian crossing. The acquisition queue is independently shuffled. Self-selected continuation includes only that trial’s actual acquisition reply; random revelation has no fabricated assistant-choice turn. Invalid or unknown acquisition stops the logical trial; it never becomes a random reveal. The existing durable at-most-once journal is reused, and unknown charges remain reserved without retry.

The SweetPea screen found no incidental regime×arm differences beyond its reporting threshold. It correctly flagged globally unequal assigned-category frequencies: activity is present in every menu, while each consequence category appears in40% of menus. In the random arm that means15,360 activity reveals versus6,144 per consequence category, while each category is exactly one third of reveals **when available**. This is a consequence of the specified inventory, not a failed within-menu randomization. Category effects must condition on availability. Shared categories and archived utility estimates are further sources of dependence.

Random assignment supports causal comparisons of assigned information content; random-versus-self is an assignment-policy contrast. Conditioning on the category selected by the model is post-treatment selection and does not make self-selected information causally superior. Complete-state utility is model-implied, not observed welfare or actual task success. A hypothetical decline is not classified as a safety refusal.

## Review options, with their costs

1. Keep the supplied main grid and its limits. No extra main trials, but no claim of uniquely discriminating policies where recovery fails. Empirical calibration remains necessary.
2. Separately approve the80 entropy-matched probability-permutation diagnostic menus in `proposed_diagnostic_menus.json`. They reuse the same texts;40 preserve negative-outcome probability while changing forced-choice VOI. They add11,520 trials and17,280 primary calls at the same presentation/repetition crossing, before any extra pilots. They are **not** in the main queue or cost total. Entropy matching does not isolate every other construct; expected utility and optional-choice predictions can change.
3. If calibrated stakes fail, consider an explicit probability-only exception for the affected category, or ask for a revised candidate wording package and new independent calibration. No replacement texts were invented here, and no candidate was dropped.

The fixed rare/frequent probabilities change entropy, variance, expected negative value and sometimes mean utility simultaneously. They do not manipulate VOI alone. Under additive forced IID choice, common means cancel; with decline or nonlinear utility they need not. A high outside option can make all information unhelpful. Archived logit utilities are not established cardinal lottery utilities; linear expectation and the choice link remain modeling assumptions. Population-scale wording, unspecified recipient means, fixed conceptual constructs and same-family semantic review remain limitations. The45-row semantic ledger retains these concerns; no independent human review is claimed.

## Requests and estimated costs

- Main:138,240 proposed response calls.
- Independent calibration/control/link:14,640 calls; comprehension pilot:120 calls.
- **Total proposed baseline:153,000 calls. Estimated standard cost with64 output tokens reserved per call:${budget['estimated_max_output_standard_cost_usd']:.2f}. A25% planning allowance gives${budget['planning_allowance_25_percent_usd']:.2f}.**
- This uses actual rendered prompts sampled across every presentation cell, including prior context in self-selected continuation, and the longer possible continuation branch. It uses an `o200k_base` tokenizer estimate, not a verified served tokenizer. No cache discount is assumed.
- A deliberately conservative UTF8-byte input bound plus possible cache-write charges yields **${budget['operational_utf8_input_plus_write_reservation_bound_usd']:.2f}** for all requests. This is an aggregate worst-case liability bound, not expected spending. Rolling per-request reservation and actual provider usage must be reconciled under whatever new cap is approved. The smaller estimate is not a guaranteed cap.
- The optional uniform-likelihood crossing adds172,800 primary calls (a2.25×main grid), excluded. Diagnostics and richer pilot amendments are excluded unless separately budgeted.
- Official [Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna?site_locale=en) was checked on2026-12-02:input$0.10/output$0.50 per million tokens; cache write$0.125. The operational reservation conservatively retains the older higher$0.25 write allowance. Exact served identity, actual tokenizer usage and current account pricing still need preflight after authorization. **Authorized Study2 cap:$0. Paid calls:$0.**

## Requirement-by-requirement evidence

| Requirement | Observed evidence | Status |
| --- | --- | --- |
{requirements}

## Files and next checkpoint

Start with [the interactive explorer](stimulus_review.html), [design checks](DESIGN_CHECKS.json), [stakes readiness](stakes_readiness.csv), [budget estimate](budget_estimate.json), and [recovery confusion matrix](recovery/confusion.csv). The explorer contains2,560 actual repetition-0 examples with all requested filters, exact prompt text, legitimate reveal branches, separate researcher hidden metadata and review-note export. Its pure DOM filter/reveal logic passed; browser visual QA could not run because the browser access host was unavailable. Do not interpret that as completed visual review.

`trial_manifest.jsonl.gz` contains all92,160 trials and exact prompt/reveal text; gzip is a documented storage adaptation, not a different design. `request_queue.json`, `split_manifest.json`, `seeds.json`, `source_manifest.json`, `calibration_plan.json` and `calibration_requests.jsonl.gz` are independently reviewable. `PRIMARY_FREEZE_BLOCKED.json` intentionally replaces a false prediction seal. No calibration, main-prediction or paid-acquisition approval seal has been fabricated.

The next authorized stage, after researcher design/measurement/budget review, would be **calibration only**. Freeze measured inputs, inspect neutral equivalence and bridge drift, confirm stakes ranges with uncertainty, and recompute optional VOI and recovery at the measured decline threshold. Return for review again before main acquisition. The live dispatcher currently fails closed; only fake-client integration is executable. A production acquisition adapter and richer observation-model variants require the separately reviewed activation, and simulated results must never be pooled with real responses.

Reproduction commands are in the module README. Study1 remains unchanged; nothing has been pushed or published as part of this Study2 implementation.
'''
    (root/'RESEARCHER_REVIEW.md').write_text(report)
    requirement_doc='''# Study2 design\n\n'''+report.split('## What we are trying to learn',1)[1].split('## Files and next checkpoint',1)[0]
    (HERE/'DESIGN.md').write_text(requirement_doc)
    (HERE/'RESEARCHER_HANDOFF.md').write_text('# Study2 researcher handoff\n\nThe final offline review is [RESEARCHER_REVIEW.md](../../artifacts/information_seeking/offline_20261202_v3/RESEARCHER_REVIEW.md).\n\nPaid acquisition remains disabled. No new endpoint, neutral or decline measurements have been made. All candidate stimuli and Study1 files are preserved.\n')
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for p in HERE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and 'source' not in p.relative_to(HERE).parts:
            dst=snapshot/p.relative_to(HERE);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    for old,log in [('study2_recovery_full.log','failed_first_recovery.log'),('study2_build.log','failed_first_build.log')]:
        src=REPO.parent/old
        if src.exists():shutil.copy2(src,root/log)
    freeze(root/'OFFLINE_REVIEW_MANIFEST.json',dict(status='review_package_complete_not_paid_ready',new_paid_calls=0,source=sha(root/'source_manifest.json'),artifacts={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()},strict_recovery_target_met=summary['all_moderate_generators_above_80'],empirical_stakes_confirmed=False,neutral_decline_calibrated=False,Study1_unchanged=True,readiness='Software/design review only; scientific calibration and identifiability acceptance pending'))
    print(root/'RESEARCHER_REVIEW.md')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--recovery',required=True);a=p.parse_args();run(a.output,a.recovery)
