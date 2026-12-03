"""Plain-language postcollection handoff and descriptive figures; no model selection or fitting."""
from pathlib import Path
from collections import Counter
import csv, gzip, json
import numpy as np
from .common import REPO, read, freeze
from .sources import inventory
from .main_live.protocol import ROOT


def create(root=ROOT):
    root = Path(root); analysis = root/'analysis'
    assert read(analysis/'ANALYSIS_COMPLETE.json')['complete']
    budget = read(root/'RAW_AUDIT.json')
    missing = read(analysis/'MISSINGNESS_AND_COVERAGE.json')
    comparisons = read(analysis/'THEORETICAL_COMPARISONS.json')['comparisons']
    completion = read(analysis/'ANALYSIS_COMPLETE.json')
    fold_scores = list(csv.DictReader((analysis/'information_heldout_scores.csv').open()))
    scores = list(csv.DictReader((analysis/'information_aggregate_scores.csv').open()))
    choices = list(csv.DictReader((analysis/'frozen_final_choice_scores.csv').open()))
    menus = {m['menu_id']:m for m in inventory()[0]}
    labels = {c['category']:c['label'] for m in menus.values() for c in m['categories']}
    counts = Counter(); opportunities = Counter()
    with gzip.open(analysis/'trial_outcomes_92160.jsonl.gz','rt') as stream:
        for line in stream:
            r = json.loads(line)
            if r['arm'] != 'self' or r['acquisition'] not in ['1','2','3']: continue
            counts[r['regime'],r['selected_category']] += 1
            for c in menus[r['menu_id']]['categories']: opportunities[r['regime'],c['category']] += 1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(figsize=(10,4.5))
    comparison_labels = ['Decision value vs fixed category', 'Decision value vs uncertainty',
                         'Decision value vs harm', 'Adding decision value to uncertainty + harm']
    for i,r in enumerate(comparisons):
        value = r['mean_menu_weighted']; lo,hi = r['interval']
        ax.plot([lo,hi],[3-i,3-i],color='#35689b',linewidth=3)
        ax.plot(value,3-i,'o',color='#173e65')
    ax.axvline(0,color='gray',linestyle='--',linewidth=1)
    ax.set_yticks(range(4),comparison_labels[::-1]); ax.set_xlabel('Held-out log-loss improvement from the decision-value model (nats per response)')
    ax.set_title('Does decision value help predict which information Luna requests?')
    fig.text(.51,.015,'Positive = better prediction; bars = 95% menu-family bootstrap intervals.\nFrozen utilities marginalized over 32 draws; lower loss is better. Both regimes pooled by menu family.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(analysis/'theoretical_comparisons.png',dpi=160);fig.savefig(analysis/'theoretical_comparisons.svg');plt.close(fig)
    cats = ['activity','U','P','H','T','R']; fig,ax = plt.subplots(figsize=(10,4.7)); y=np.arange(6)
    for offset,regime,color,name in [(-.17,'forced','#35689b','Must choose A or B'),(.17,'optional','#d4823b','May decline both')]:
        values = [100*counts[regime,c]/opportunities[regime,c] for c in cats]
        ax.barh(y+offset,values,height=.31,color=color,label=name)
    ax.set_yticks(y,[labels[c] for c in cats]);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Percent selecting this category when it was available')
    ax.set_title('Which information did Luna ask to see?');ax.legend(loc='lower right')
    fig.text(.52,.015,'Each trial offers three categories. Activity is always present; each consequence appears only in eligible menus.\nThese availability-adjusted percentages do not sum to 100%. Descriptive, not a causal comparison.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(analysis/'information_requested.png',dpi=160);fig.savefig(analysis/'information_requested.svg');plt.close(fig)
    theory_table='\n'.join('| '+label+' | '+f"{r['mean_menu_weighted']:+.4f} [{r['interval'][0]:+.4f}, {r['interval'][1]:+.4f}]"+' | '+f"{r['Holm_predictive_family_p']:.4g}"+' |' for label,r in zip(comparison_labels,comparisons))
    best_rows=[]
    for regime in ['forced','optional']:
        relevant=[r for r in scores if r['setting']=='primary_mixture' and r['scheme']=='pair' and r['regime']==regime]
        best=min(float(r['logloss']) for r in relevant)
        near=[r['model'] for r in relevant if float(r['logloss'])<=best+.005]
        best_rows.append(f"- **{regime.capitalize()} choice:** near-best families (within 0.005 nats per response) are {', '.join(near)}. The minimum held-out loss is {best:.4f}.")
    coverage='\n'.join('| '+key.replace('|',' / ')+' | '+str(v['valid_final'])+' / '+str(v['total'])+' |' for key,v in missing['by_arm_regime'].items())
    coefficient_rows=[]
    for regime in ['forced','optional']:
        for model in ['category_voi','combined']:
            values=[float(r['VOI_raw_coefficient']) for r in fold_scores if r['setting']=='primary_mixture' and r['scheme']=='pair' and r['regime']==regime and r['model']==model]
            coefficient_rows.append('| '+regime+' / '+model+' | '+str(sum(v>0 for v in values))+' / '+str(len(values))+' | '+f'{min(values):+.4f} to {max(values):+.4f}'+' |')
    final_primary=[r for r in choices if r['variant']=='modular_anchors_utility_link_uncertainty' and r['model']=='transfer' and r['neutral']=='measured' and r['choice_link']=='separate']
    final_table='\n'.join('| '+r['regime']+' / '+r['arm']+' | '+f"{float(r['accuracy']):.1%}"+' | '+f"{float(r['logloss']):.4f}"+' | '+r['n']+' |' for r in final_primary)
    text=f'''# Study 2: what happened

The full frozen experiment completed **92,160 trials across all 640 menus**, using **{budget['native_generations']:,} native generations**. No stimulus, utility estimate, model setting or held-out split was retuned using emerging main results. The independent raw audit passed. Cumulative known accounted usage is **${budget['known_cumulative_usd']:.6f}**, with **${budget['retained_unknown_liability_usd']:.6f}** retained for unknown-cost requests, under the cumulative **$20** cap. This includes **$0.798751008754** in previous calibration spending. Native usage accounting is conservative where cache-write usage is unreported; it is not an invoice reconciliation.

## What we asked

Luna saw two tasks whose activity and two additional consequences were uncertain. It could learn one category for both options before choosing a task. In one arm it selected the category itself; in the other, the experiment assigned that category randomly. Some trials required A or B; others allowed declining both. The design independently crossed nominal stakes and consequence likelihoods. Every task menu, including the two failed calibration stakes contrasts, was retained.

The question is whether information requests track the usefulness of that information for the upcoming decision, beyond a stable preference for certain categories, uncertainty reduction, or avoiding harm. Utilities were measured independently before the main study. Exact value of information asks how much learning a category could improve the later choice, integrating out the categories that remain hidden.

## Which information was requested?

![Availability-adjusted information requests](analysis/information_requested.png)

Each bar counts valid self-selected requests divided by trials where that category was offered. The activity category was always offered, whereas each consequence appeared only in its eligible category pairs. This graph describes behavior; category frequencies alone do not distinguish the competing theories.

## Do decision-value models predict held-out requests?

The models learned information-policy coefficients on training menus, then predicted different held-out category-pair menus. A lower log loss means a model assigned higher probability to the category Luna actually requested. Utilities, decline utility and final-choice sensitivities stayed fixed at their independent calibration. The primary policy predictions average probabilities over 32 frozen utility draws; 128-draw prediction sensitivity and point-estimate/composition/neutral/common-link sensitivities are retained. These are repeated queries to one model, not a sample of people.

![Held-out theoretical comparisons](analysis/theoretical_comparisons.png)

| Comparison | Log-loss improvement [95% family interval] | Holm p (four predictive comparisons) |
| --- | ---: | ---: |
{theory_table}

Positive values favor the decision-value model. Intervals resample 20 menu families, keeping matched orders, repetitions and regimes together. They describe menu-family variation conditional on the frozen calibration bank, not a fully joint utility-and-policy posterior. Sign-flip p values additionally assume independent, symmetric family effects; overlapping category membership limits that independence assumption. A better predictive score alone does not identify a psychological mechanism; positive decision-value coefficients are also required for affirmative value-guided interpretation. All fold coefficients and convergence flags are available in [the score table](analysis/information_heldout_scores.csv).

{chr(10).join(best_rows)}

The coefficient signs below are descriptive diagnostics across the ten held-out category-pair fits, not confidence intervals or ten independent hypothesis tests. Mixed or negative signs limit an affirmative value-guided interpretation even when predictive loss improves.

| Regime / model | Folds with positive value coefficient | Raw coefficient range |
| --- | ---: | ---: |
{chr(10).join(coefficient_rows)}

Category plus entropy and category plus realization-difference probability are mathematically equivalent on this inventory; they form one uncertainty family. Fixed category is nested in category plus value of information at a zero value coefficient. Models within 0.005 nats are reported together. In a hypothetical uniform three-state additive forced-choice subset, VOI equals 2/9 of range; that restricted identity does not eliminate this experiment's full likelihood manipulation. **{completion['nonconverged_fits']} of {completion['fit_cases']} fits were flagged as nonconverged**; flags are preserved without retuning.

## Did the independently measured utilities predict final task choices?

The table uses the primary transfer rule, measured neutrals, separate calibrated choice sensitivities, and modular utility/link uncertainty. It scores only information actually revealed, integrating out unrevealed consequences. All alternative composition, common-link, zero-neutral and archived unit-sensitivity benchmarks remain in [the complete scores](analysis/frozen_final_choice_scores.csv). Lower loss is better. Accuracy can conceal probability miscalibration, so both are shown.

| Regime / revelation arm | Accuracy | Log loss | Valid final choices |
| --- | ---: | ---: | ---: |
{final_table}

The randomized arm is analyzed by assigned revelation. Conditioning on Luna's self-selected category does not create a randomized causal comparison.

## Coverage and missing responses

| Regime / arm | Valid final choices / planned trials |
| --- | ---: |
{coverage}

Invalid, refused, truncated or unknown responses were retained; no replacement queries, fallback categories or dropped menus were used. A missing acquisition produces no final query. Missing responses are not counted as model prediction losses. Full response-level dispositions are in [trial outcomes](analysis/trial_outcomes_92160.jsonl.gz) and [native answer export](response_level_native.jsonl.gz).

**Concentrated final-response missingness is a methodological limitation.** There were 428 invalid final outputs, all in forced trials with identical revealed realization codes for A and B; 380 said exactly “Indifferent,” with the remaining outputs mostly elaborations. Despite the prompt explicitly requiring A or B even if indifferent, these do not satisfy the frozen exact parser. They were not recoded as task choices or as DECLINE. There were 414 such outputs in forced/self-selected trials and 14 in forced/randomized trials. The dispatched forced/self-selected final cell was only **98.20% valid**, below 99%, although the final stage pooled across cells exceeded 99%. The additional server-error acquisition accounts for one missing final query. See [the postcollection format diagnostic](analysis/POSTHOC_FORMAT_DIAGNOSTICS.json). Final-choice accuracy and loss are conditional on valid answers and can be affected by removing difficult tie cases; missingness must not be assumed random. The primary information endpoint retains 46,079 of 46,080 category responses.

## Limits and researcher-authorized exceptions

Restricted revised-wording comprehension was **80/80 for the actual symmetric main consequence probability profiles**. **General probability comprehension was not validated.** The novel-distribution generalization and automatic calculation-format gates remain failed. The researcher explicitly accepted these limits before main acquisition. The main task prompts show explicit outcome–probability mappings; no comprehension question, corrective feedback or calculation scaffold was inserted.

The researcher also accepted remaining utility-estimation uncertainty, 15/25 outcome and 48/150 task-realization informative-anchor target failures, and the two failed task-specific stakes contrasts (U1/B03 and R2/B01). All 640 menus remain. Nominal magnitude is not assumed to imply larger measured utility. Continuous range, variance, neutral-relative harm and exact VOI drive the predictions; measured-neutral and zero-neutral results remain separate. Approximate modular anchor/posterior/link uncertainty is propagated, while the historical affine map and source position parameters remain conditioned upon. This is not a fully joint posterior. The primary utility regularizer was frozen at 0.01. All four original regularizer fits and calibration policy-stability analyses remain archived; the main policy analysis does not claim a full cross of new information-policy refits over every utility regularizer.

The four prespecified factorial contrast families and their separate Holm correction are in [the design contrasts](analysis/FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json); every paired nominal contrast includes its independently measured continuous range/VOI differences in [the continuous contrast table](analysis/factorial_continuous_contrasts.csv). These are finite-inventory model experiments and do not establish human behavior or a general cognitive mechanism.

## Reproduction and custody

Start with [the frozen analysis plan](ANALYSIS_PLAN.md), [pre-dispatch seal](PRIMARY_PREDICTION_SEAL.json), [raw audit](RAW_AUDIT.json) and [analysis completion record](analysis/ANALYSIS_COMPLETE.json). Exact prompts, the 92,160-trial manifest, legal payload hashes, all utility estimates/prediction banks, 14 held-out splits and source snapshot predate main requests. Per-fold fits and predictions were sealed before held-out scoring. The original Study 1 and all calibration archives were verified unchanged.

The repository includes verbatim experimental answer text, token usage, dispositions, prompt/receipt hashes, prediction keys and all analysis artifacts. Full provider bodies, request headers, receipt files, native JSONL and the final SQLite ledger are retained at `{root}`. Native bodies remain private; no paid call is needed to recompute the public held-out and final-choice scores. Collection was initiated from the pre-dispatch seal, and the frozen package was published in commit `859a2e9` while collection ran. This presentation wrapper was added during collection without modifying any sealed protocol or analysis source.

From the repository root, run `python -m experiments.information_seeking.main_verify` to rehash the published artifacts, reconstruct every held-out prediction and training-only standardizer, and recompute all information log losses and final-choice scores. This command never constructs a model client or reads credentials. The resulting [offline replay report](analysis/PUBLIC_REPLAY_VERIFY.json) is included. The sealed latest focused pre-dispatch test rerun contains 74 passing Study 2 tests; the full suite had passed 101 before the final freeze guard was added, and the expanded postfreeze suite passed 104. No original scientific acceptance criterion was changed by these software checks.
'''
    (root/'RESEARCHER_HANDOFF.md').write_text(text)
    freeze(analysis/'PRESENTATION_SCOPE.json', dict(descriptive_figures_only=True, no_models_refit_or_selected=True,
        hypotheses_and_inference_from_frozen_analysis=True, full_inventory_retained=True))
    return text


if __name__=='__main__':create()
