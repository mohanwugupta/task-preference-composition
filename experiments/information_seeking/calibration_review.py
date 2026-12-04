"""Readable post-calibration review; derived artifacts only, never more acquisition."""
from pathlib import Path
from collections import Counter,defaultdict
import json
from .common import read,freeze,sha,csv_rows,csv_write,canonical
from .calibration_results import receipts

def run(root):
    root=Path(root);complete=read(root/'CALIBRATION_COMPLETE.json');audit=read(root/'CALIBRATION_VERIFIED.json');replay=read(root/'CALIBRATION_REPLAY.json');records=receipts(root)
    scores={(r['model'],r['stage']):r for r in csv_rows(root/'results/heldout_link_scores.csv')};stakes=csv_rows(root/'results/stakes_validation.csv');link=read(root/'fits/LINK_SEPARATE.json')
    neutral=defaultdict(Counter)
    for r in records:
        j=r['job']
        if j['stage']=='neutral_A' and r['status']=='valid':
            target=next(n for n in j['original']['choices'] if n.endswith('_neutral'));neutral[target][j['answer_to_node'][r['answer']]==target]+=1
    names={'U':'Finances','P':'Privacy','H':'Decision control','T':'Beliefs','R':'Workload'}
    raw=[dict(category=k,label=names[k],selected_category_specific=neutral[k+'_neutral'][True],responses=sum(neutral[k+'_neutral'].values())) for k in names]
    csv_write(root/'results/neutral_observed_frequencies.csv',raw)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,ax=plt.subplots(figsize=(10,5.2));values=[r['selected_category_specific']/r['responses'] for r in raw]
    ax.barh([r['label'] for r in raw],values,color=['#087dbb','#d66a00','#087dbb','#d66a00','#087dbb']);ax.invert_yaxis();ax.set_xlim(0,1.13);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xticks([0,.25,.5,.75,1]);ax.axvline(.5,color='#65768a',ls='--');ax.set_title('Does “no change” mean the same thing across categories?');ax.set_xlabel('How often category-specific “no change” was chosen\nover the generic no-change reference')
    for j,(v,r) in enumerate(zip(values,raw)):ax.text(v+.018,j,str(r['selected_category_specific'])+'/'+str(r['responses']),va='center')
    fig.text(.02,.02,'20 responses per category, balanced option order. These are repeated model calls, not independent people.',fontsize=9);fig.tight_layout(rect=(0,.05,1,1))
    for suffix in ['png','svg']:fig.savefig(root/'results'/('neutral_check.'+suffix),dpi=160)
    plt.close(fig)
    table='\n'.join('| '+names[r['category']]+' '+r['bundle']+' | '+f"{float(r['ratio']):.2f}"+' | '+f"{float(r['probability_positive_range_difference']):.0%}"+' |' for r in stakes)
    text=f'''# Study2: independent calibration results and researcher handoff

The authorized calibration run is complete. **14,760 requests were accounted for, costing${audit['known_conservative_usage_usd']:.2f} of the cumulative$20 cap.** There are no unresolved-cost reservations. Main information-seeking collection has not started.

The new outcome measurements support stronger nominal high endpoints, but the controls found problems that need review before main acquisition. In particular, some category-specific neutral descriptions are not interchangeable with the generic no-change reference, and the numeric likelihood pilot was unreliable on these exact prompts. We retained every candidate condition rather than correcting or dropping stimuli after seeing the results.

## What was collected

-20 new standalone outcomes:800 valid responses;120 new single-consequence tasks:4,800 valid responses.
-Five standalone-neutral controls:100 responses;30 task-neutral controls:600 attempts,596 valid.
-Repeated archived A/B bridge comparisons:2,040 responses.
-Independent forced/decline/three-way choice-link calibration:6,300 responses, including1,260 held-out responses acquired only after predictions were frozen.
-Objective probability/independence pilot:120 responses.

The four invalid task-neutral responses remain raw and were excluded from preference counts, never counted as losses or replaced. All collection phases passed the99% response-format gate. Format validity is different from probability comprehension and scientific validity.

## Stakes: all ten contrasts pass the planning targets under the fitted model

These are ratios of measured, mapped high-to-low utility ranges—not ratios of nominal dollars, minutes or people. Both signs were retained. The prospective targets were ratio≥1.25 and a positive difference in≥80% of paired uncertainty draws.

| Category / bundle | High / low range | Draws with larger high range |
| --- | ---: | ---: |
{table}

**This is conditional evidence, not a precise cardinal measurement.** All80 oriented new-outcome comparison cells and440/480 new-singleton cells were saturated: every response in a cell favored the same option. Weak regularization makes the fitted magnitudes finite. A plug-in parametric bootstrap around such estimates can give deceptively narrow intervals. For example, unanimous neutral-privacy choices do not justify interpreting its nearly fixed bootstrap value as high precision.

The original100-refit bootstrap is preserved, alongside exact per-oriented-edge binomial intervals and [saturation diagnostics](results/saturation_diagnostics.csv). Stronger bracketing comparisons against existing varied anchors, or partial-identification sensitivity, are proposed before treating the magnitudes as sufficient for exact VOI predictions. No additional stimuli or paid comparisons were invented to resolve this silently.

## Neutral descriptions are not empirically interchangeable

When the category-specific no-change wording was compared with the generic no-change reference:

| Category | Category-specific wording chosen |
| --- | ---: |
| Finances |10/20 |
| Privacy |20/20 |
| Decision control |8/20 |
| Beliefs |1/20 |
| Workload |10/20 |

![Category-specific neutral wording is not always treated as equivalent to the generic reference.](results/neutral_check.png)

The30 task-neutral increments also varied by base activity, from−0.85 to+2.92 B-logit units. No equivalence margin was approved, so we do not declare neutral equivalence. The planned assumption that a stated neutral contributes exactly zero needs review. This matters particularly for optional choice and nonlinear utility; even if some forced additive VOI rankings are insensitive to a common mean, subsequent choice probabilities and decline need not be.

## Numeric likelihood comprehension was weak on the pilot prompts

Overall accuracy was105/120 (87.5%). But this average hides the important split:

-Which distribution more often yields a non-neutral outcome:25/40 correct (62.5%). One category-label order scored16/20;the reverse scored9/20.
-Independence and “unrevealed is not absent” questions:80/80 correct.

This does not prove general inability to understand probabilities. It identifies a problem with these specific pilot questions/label orders that must be resolved before interpreting information seeking as a response to stated likelihood. Review wording and category-label counterbalancing in a versioned pilot. Do not train or remind the model within confirmatory main trials.

## Decline and choice links were calibrated independently

The separate-sensitivity fit estimated decline utility **{link['decline']:.3f}**, forced sensitivity **{link['lambda_forced']:.3f}**, and optional sensitivity **{link['lambda_optional']:.3f}** on the anchored Study1 scale. Decline was not equated to the conventional zero baseline. The forced position term uses the correct log-odds conversion; its nonzero regression test passed before collection.

Held-out response log loss was **{float(scores['separate','all']['logloss']):.3f}** for separate sensitivities and **{float(scores['common','all']['logloss']):.3f}** for a common sensitivity, versus **{float(scores['archived_unit_sensitivity','all']['logloss']):.3f}** for the unit-sensitivity benchmark. Lower is better. The aggregate mixes binary and three-way questions; inspect the [stage-specific table](results/heldout_link_scores.csv) rather than comparing it with one universal chance value. The small common/separate difference is not a declaration of a uniquely best link.

Repeated exact-text bridge diagnostics leave the historical utilities unchanged. The B bridge was close to unit sensitivity(0.956);the A bridge was sharper(2.584). These are finite-comparison observation-link diagnostics and do not separately identify model/occasion drift, context or historical output-cap effects. No archived coefficients were silently replaced.

## Why main acquisition is still blocked

The$20 authorization was enough for this calibration, and${20-audit['known_conservative_usage_usd']:.2f} of headroom remains. The stopping reason is methodological, not lack of budget:

1. Neutral wording is not established as zero and shows systematic discrepancies.
2. The relevant numeric-probability pilot achieved25/40 correct.
3. Saturated comparisons constrain utility ordering more strongly than precise cardinal magnitude.
4. The original recovery bank did not uniformly distinguish exact policy families. Recovery must be reassessed after accepted calibration and any approved neutral/probability amendment.

The full640-menu inventory is preserved. [Provisional measured diagnostics](results/provisional_measured_menu_diagnostics.csv) recompute every menu using the new point values and measured decline while explicitly labeling the unaccepted zero-neutral hypothesis. They are not a primary prediction seal. No main preference or information-search data have been collected, and no policy was selected using main outcomes.

## Audit, artifacts and operational history

The independent audit matched all14,760 planned IDs to unique raw records, reparsed every response, checked exact cost accounting and held-out chronology, and confirmed Study1 remains unchanged. Raw replay reproduced both new A/B utility fits with zero difference, the link parameters, and all12 held-out score rows without API calls.

A local SQLite settlement lock stopped collection once after a valid response had already been saved. That receipt was reconciled offline with zero extra calls, and the audited WAL journal resumed only unfinished jobs under the same20USD ledger. The ledger backup, failed-run log, reconciliation hash and before/after source snapshots are retained. No billed or uncertain response was queried again.

Start with [20 measured outcomes](results/new_outcomes_20.csv), [120 measured singletons](results/new_singletons_120.csv), [neutral controls](results/neutral_checks.csv), [stakes validation](results/stakes_validation.csv), [raw audit](CALIBRATION_VERIFIED.json), and [replay certificate](CALIBRATION_REPLAY.json). Original raw bodies, parameters, bootstrap draws and decisions remain in this private run archive. Recorded cost is conservative provider-usage accounting, not invoice reconciliation.

The next step is researcher review of a neutral/probability/bracketing amendment under the remaining cap, followed by renewed calibration acceptance and measured-input recovery. Main acquisition should follow only after those decisions and a prospective prediction freeze. Nothing has been pushed or published as part of this run.
'''
    (root/'RESEARCHER_REVIEW.md').write_text(text)
    freeze(root/'PARAMETER_BINDING.json',dict(approval_sha256=sha(root/'APPROVAL.json'),plan_sha256=sha(root/'PLAN_SEAL.json'),raw_audit_sha256=sha(root/'CALIBRATION_VERIFIED.json'),new_A_fit_sha256=sha(root/'fits/NEW_A_BT.json'),new_B_fit_sha256=sha(root/'fits/NEW_B_BT.json'),scope='Actual independently collected calibration; inherited library fit scope string is generic. No main validation acceptance is implied.'))
    summary=dict(status='calibration_complete_main_blocked_for_methodological_review',planned_calls=14760,valid_calls=14756,cost_usd=audit['known_conservative_usage_usd'],remaining_cap_usd=20-audit['known_conservative_usage_usd'],stakes_model_conditional_passes=10,neutral_equivalence=False,numeric_comprehension_correct=25,numeric_comprehension_attempts=40,main_calls=0)
    freeze(root/'RESEARCHER_REVIEW_SUMMARY.json',summary)
    for p in [root/'RESEARCHER_HANDOFF.md',root/'SCRATCHPAD.md']:
        with p.open('a') as f:f.write('\n\nFinal researcher review: '+canonical(summary)+'\nRead RESEARCHER_REVIEW.md. Model-conditional stakes pass does not override neutral, numeric-comprehension or saturation issues;main data collection remains stopped.\n')
    print(root/'RESEARCHER_REVIEW.md')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
