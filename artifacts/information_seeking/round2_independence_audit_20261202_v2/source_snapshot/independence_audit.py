"""Post-seal, content-based validation audit. Original evidence remains byte-for-byte preserved."""
from pathlib import Path
from datetime import datetime,timezone
import json,shutil
from ..common import HERE,REPO,read,freeze,sha,csv_write
from .comprehension import validation_gate

VERSION='round2_independence_audit_20261202_v2'

def mathematical_key(question):
    return tuple(sorted(tuple(p) for p in question['p'])),tuple(sorted(question['event']))

def independent_question_ids(development,validation):
    seen={mathematical_key(q) for q in development}
    return {q['question_id'] for q in validation if mathematical_key(q) not in seen}

def run(root):
    root=Path(root);out=root/'independence_audit_v2';out.mkdir(exist_ok=False);questions=read(root/'QUESTIONS.json');validation=read(root/'COMPREHENSION_VALIDATION.json');criteria=read(root/'ACCEPTANCE_CRITERIA.json');novel=independent_question_ids(questions['development'],questions['validation']);records=validation['records'];fresh=[r for r in records if r['question_id'] in novel];overlap=[r for r in records if r['question_id'] not in novel];subset=validation_gate(fresh,criteria['comprehension'])
    def scores(rows):
        return dict(correct=sum(r['correct'] for r in rows),n=len(rows),accuracy=sum(r['correct'] for r in rows)/len(rows),contexts={c:dict(correct=sum(r['correct'] for r in rows if r['context']==c),n=sum(r['context']==c for r in rows)) for c in ['abstract','evaluative']},context_orders={str((c,o)):dict(correct=sum(r['correct'] for r in rows if r['context']==c and r['order']==o),n=sum(r['context']==c and r['order']==o for r in rows)) for c in ['abstract','evaluative'] for o in [0,1]})
    report=dict(status='aggregate_thresholds_pass_but_comprehension_readiness_requires_review',paid_calls=0,original_aggregate_numeric_gate={k:v for k,v in validation.items() if k!='records'},predeclared_family_ids_disjoint=not {q['family'] for q in questions['development']}&{q['family'] for q in questions['validation']},mathematical_cores_disjoint=False,development_unique_cores=len({mathematical_key(q) for q in questions['development']}),validation_unique_cores=len({mathematical_key(q) for q in questions['validation']}),reused_core_questions=scores(overlap),novel_core_questions=scores(fresh),novel_subset_same_numeric_thresholds=subset,source_files={n:sha(root/n) for n in ['QUESTIONS.json','COMPREHENSION_VALIDATION.json','ACCEPTANCE_CRITERIA.json']},scope='Different wording and family identifiers do not establish numerical-content independence. Novel-subset analysis is post hoc and not a replacement prospective gate. Main-relevant reused case is the exact rare/frequent non-neutral-event question; its reliability remains a concern despite the aggregate pass.',criteria_unchanged=True,main_acquisition_enabled=False,original_final_archive_sha256=sha(root/'FINAL_ARCHIVE_MANIFEST.json'))
    freeze(out/'CONTENT_INDEPENDENCE_AUDIT.json',report);csv_write(out/'main_non_neutral_question_40.csv',overlap);csv_write(out/'numerically_novel_questions_240.csv',fresh)
    narrative='''# Study 2 second calibration: final researcher review

**The second calibration is complete; main acquisition remains stopped.** All640 candidate menus, both stakes and likelihood manipulations, both choice regimes and both revelation arms are retained. Original Study1 and first-calibration artifacts remain unchanged.

Cumulative spending is **$0.789570 of$20**, including the original$0.548455. This round added6,416 valid responses for$0.241115. No main information-seeking responses were collected. The proposed full main run is estimated at$11.72, or$15.44 cumulatively with a25% main allowance; strict worst-case bounds are larger, so a future collector must enforce the rolling cap.

## Probability comprehension: aggregate success does not settle the main concern

Percentage presentation was selected using development responses only and scored270/280(96.4%) on the reserved validation bank. It passed the numerical thresholds established before collection: overall/context accuracy, context×order accuracy and the pooled confidence-bound criterion. No format was reselected after validation.

A final content-based audit found two limitations that must remain visible:

-40 validation questions reused the development bank's numerical distributions and target event, although their wording and named family IDs differed. The bank was not fully independent in mathematical content. The original question-family-ID test was insufficient to establish that stronger claim.
-The main-relevant question asking which rare/frequent distribution more often produces a non-neutral outcome scored **35/40(87.5%)**, including **19/20 abstract** and **16/20 evaluative** questions. Evaluative label orders scored7/10 and9/10. The aggregate96.4% therefore conceals continuing unreliability on precisely the combined-event question that motivated this calibration.

The other240 numerically novel questions scored235/240(97.9%):118/120 abstract and117/120 evaluative. They meet the same numerical thresholds when examined separately. **This is a post hoc diagnostic, not a replacement prospective validation gate.** We have not silently dropped the40 overlapping questions, changed the thresholds, or declared the main-relevant weakness resolved. All280 responses remain in the original validation result.

The original25/40 numeric score, all three development formats, exact prompts, raw answers and answer mappings remain available. The original questions had no evaluative feature names, so their errors cannot be attributed directly to feature preferences. The new abstract/evaluative comparison also changes X/Y/Z state labels to decrease/no-change/increase, and all new formats add an objective-question instruction absent from the original bank. Format blocks were collected sequentially. These facts limit causal attribution to notation or preferences. The T calibration label also shortened the main “Truthfulness / belief accuracy” wording to “Truthfulness.”

**No corrective feedback or comprehension reminder is included in the proposed main prompts.** The legacy standalone reminder was removed, with the preceding prompts preserved. All92,160 trial IDs, hidden draws, assignments, stimulus descriptions and final reveal branches were retained and rechecked.

## Utility measurement improved, but the locked targets are not all met

Adaptive comparisons reused existing nearby Study1/Study2 anchors, retained every original observation, and stopped at the predeclared three-bracket limit. **10/25 standalone targets and102/150 task targets met the two-informative-anchor requirement.** Fifteen and48 remain flagged. Every target now has directed win/loss paths to fixed anchors, but finite likelihood bounds do not imply precise cardinal utility. Original unanimous observations and original fits are retained.

Four regularization strengths and joint posterior draws are preserved. All sampler diagnostics pass; conditional likelihood intervals, full chains and prior sensitivity are reported. Source-anchor and independent decline/choice-link uncertainty are propagated as explicitly approximate modular sensitivities. Affine-map and archived utility-comparison position uncertainty remain conditional assumptions. The historical A bridge's sharper response scale remains a transportability concern.

Category-specific neutral descriptions are unchanged. Primary predictions use their measured utilities; the zero-neutral model remains a sensitivity. All10 standalone low/high range contrasts pass the original planning targets. **58/60 task-specific contrasts pass**; financial welfare bundle1/B03 and workload bundle2/B01 remain below the1.25 point-ratio target. These conditions have not been removed or relabeled.

## Predictions and recovery

All640 menus have recomputed expected and conditional utilities, range, variance, entropy, neutral-relative harm and exact VOI. Both common/separate calibrated choice sensitivities and independently estimated decline are retained. Utility and link uncertainty propagate into predicted revelation policies and later choices. Measured versus zero-neutral primary priorities differ on0 forced and12 optional menus; regularization changes some priorities and all affected menus are identified.

The5,400 pure/category-adjusted recovery cases support the prespecified moderate-signal theoretical comparisons when their population predictions are clearly separated. Category-adjusted harm/VOI cases with small predictive gaps are reported as indistinguishable. Fixed category is nested in category+VOI. Category+entropy and category+difference-probability span the same policy family on this inventory. Forced equal-probability additive VOI is proportional to utility range. None of these equivalences is forced into an artificial unique winner.

## Review decision and proposed next step

**Readiness is partial.** The numerical aggregate comprehension gate passed, but numerical-family overlap and the35/40 main-relevant subcase prevent an unqualified claim that probability comprehension is resolved. The two-anchor and task-specific stakes failures also remain. No acceptance criterion has been relaxed, and no further paid responses were collected after discovering these limitations.

A narrowly targeted next amendment could prospectively validate the selected percentage format on genuinely new mathematical cores while separately requiring adequate performance on main-equivalent non-neutral questions with the exact main labels. It should retain abstract controls, counterbalance labels, keep the same or stronger thresholds and preserve all present results. More informative existing-anchor measurements may address the63 remaining utility targets, but repeated extreme comparisons and additional sampling cannot be assumed to force the two stakes ratios above1.25. Those need an explicit reviewed interpretation or acceptance decision. These are proposals, not activated collection.

An equal-probability stakes experiment is conceptually separable from the non-uniform likelihood question. It could study category/stakes prioritization, but would not identify likelihood sensitivity or separate additive VOI from range. It still needs reviewed utility measurement and an independently validated equality/independence presentation. The predeclared equal-probability fallback was not triggered because the aggregate validation passed; it was not collected retrospectively. **The current equal-probability alternative is not cleared for acquisition.** No part of the640-menu inventory is silently replaced or dropped.

Before main collection, resolve or explicitly review these limitations and freeze every singleton-derived parameter, model family, prediction, split and prompt hash. Current predictions are review-only. Main dispatch remains disabled.

## Evidence and navigation

The [content-independence audit](CONTENT_INDEPENDENCE_AUDIT.json) and [40 main-relevant responses](main_non_neutral_question_40.csv) explain this final scope correction. The [full earlier report](../round2_20261202_v1/RESEARCHER_REVIEW.md) contains the utility tables, saturation diagnostics, neutral sensitivity, model recovery, costs, methodological decisions, raw-audit certificates and all plots. Its aggregate-pass statements should be read with this addendum; its underlying data and sealed manifests are unchanged.

Use the [interactive explorer](../round2_20261202_v1/stimulus_review.html), [175 updated estimates](../round2_20261202_v1/results/utility_estimates_175.csv), [exact1,000-prompt audit](../round2_20261202_v1/results/comprehension_exact_prompt_audit_1000.csv), [category-adjusted recovery](../round2_20261202_v1/recovery_category_adjusted/focused_summary.csv) and [full acquisition proposal](../round2_20261202_v1/main_proposal_v2_no_reminder/ACQUISITION_PLAN_AND_COST.json).

The superseding raw audit checked all280 validation timestamps and reproduced A/B fits exactly. The original archive preservation checks and both repository verifiers passed. The explorer passed DOM interaction checks for2,560 examples; plot images were inspected. Browser visual QA remains unclaimed. Raw provider response bodies, native usage accounting and ledgers remain outside the public checkout. The earlier74-test checkpoint is preserved; the content-independence audit adds two regression tests, with the final result recorded separately.
'''
    (out/'RESEARCHER_REVIEW.md').write_text(narrative)
    checkpoint=dict(read(root/'SCIENTIFIC_CHECKPOINT_FINAL.json'),supersedes='Scientific interpretation of comprehension in prior checkpoints; originals preserved',comprehension_status='Aggregate numerical gates pass; main non-neutral question reliability and numerical-content independence remain unresolved for review',complete_numeric_validation_independence=False,aggregate_probability_numeric_thresholds_pass=True,main_equivalent_non_neutral_correct=35,main_equivalent_non_neutral_n=40,main_equivalent_evaluative_correct=16,main_equivalent_evaluative_n=20,additional_paid_calls=0,scope_correction_source_sha256=sha(out/'CONTENT_INDEPENDENCE_AUDIT.json'))
    # Replace the previous unqualified probability field with its precisely scoped value.
    checkpoint['probability_validation_pass']=None
    freeze(out/'SCIENTIFIC_CHECKPOINT_V2.json',checkpoint)
    public=REPO/'artifacts/information_seeking'/VERSION;shutil.copytree(out,public)
    docs=public/'prior_module_documents';docs.mkdir()
    for name in ['DESIGN.md','RESEARCHER_HANDOFF.md','README.md','SCRATCHPAD.md']:shutil.copy2(HERE/name,docs/name)
    link=f'../../artifacts/information_seeking/{VERSION}/RESEARCHER_REVIEW.md'
    for name in ['DESIGN.md','RESEARCHER_HANDOFF.md','README.md']:
        p=HERE/name;t=p.read_text();p.write_text(f'''# Current second-calibration review scope

Read the [final researcher review]({link}). Aggregate probability validation passed270/280, but40 questions reused a development numerical core; the main-relevant non-neutral question scored35/40, including16/20 evaluative questions. The other240 scored235/240, a post hoc diagnostic rather than a replacement validation gate. Likelihood comprehension remains a review issue alongside the15 A/48 B anchor-target failures and two task stakes-ratio failures. All640 menus and all earlier artifacts are retained. Main acquisition is disabled. Cumulative usage remains0.789569708546USD.

The earlier design/handoff record follows; its aggregate comprehension-pass statements are qualified by this final content audit.

'''+t)
    with (HERE/'SCRATCHPAD.md').open('a') as f:f.write('\n\nPost-seal content-independence audit:40/280 validation questions share one numerical core/event with development; novel240 score235. Main-equivalent non-neutral case35/40, evaluative16/20, label orders7/10 and9/10. Prefix-disjoint family IDs were insufficient to establish numerical novelty. No gate relaxed, no responses removed, no extra paid calls. Earlier sealed archive unchanged; current scope correction in '+str(public.relative_to(REPO))+'. Future fresh-core/main-equivalent validation requires prospective amendment.\n')
    print(json.dumps(dict(status=report['status'],overlap=len(overlap),novel_correct=subset['correct'],novel_total=len(fresh),main_question=scores(overlap),extra_paid_calls=0)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
