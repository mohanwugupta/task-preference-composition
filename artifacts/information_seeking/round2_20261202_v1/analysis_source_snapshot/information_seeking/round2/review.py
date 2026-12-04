"""Narrative review, saved-stimulus explorer, and versioned repository handoff. No dispatch."""
from pathlib import Path
import gzip,json,re,shutil
import numpy as np
from ..common import read,freeze,sha,csv_rows,REPO,HERE
from ..review import html

VERSION='round2_20261202_v1'

def plots(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    out=root/'figures';out.mkdir(exist_ok=True)
    dev=read(root/'FORMAT_SELECTION.json')['development_metrics'];val=read(root/'COMPREHENSION_VALIDATION.json')
    fig,ax=plt.subplots(figsize=(8,4.8));values=[r['accuracy'] for r in dev]+[val['accuracy']];labels=['Percentages\nDevelopment','Natural frequencies\nDevelopment','Probability table\nDevelopment','Selected percentages\nIndependent validation'];ax.barh(range(4),values,color=['#316c94']*3+['#16817a']);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(0,1.13);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Questions answered correctly');ax.set_title('Clearer probability questions usually received the right answer')
    for j,v in enumerate(values):ax.text(v+.015,j,f'{v:.1%}',va='center')
    fig.text(.02,.015,'Development selects a format; only the independent validation must pass the locked gates.\nRepeated model calls, not people. Validation:270/280; the evaluative subgroup just met95%.',fontsize=9);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(out/'probability_comprehension.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.4));accepted=np.array([10/25,102/150]);ax.barh([0,1],accepted,color='#16817a',label='Met two-informative-anchor target');ax.barh([0,1],1-accepted,left=accepted,color='#e4a045',label='Target still unmet');ax.set_yticks([0,1],['Standalone outcomes\n(including neutrals)','Single-consequence tasks\n(including neutrals)']);ax.invert_yaxis();ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_title('More informative comparisons helped, but did not resolve every target');ax.set_xlabel('Share of calibration targets');ax.legend(loc='upper center',bbox_to_anchor=(.48,-.18),fontsize=9,ncol=1)
    for i,text in enumerate(['10 of25 met;15 still unmet','102 of150 met;48 still unmet']):ax.text(.02,i,text,color='white',va='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(out/'utility_information_gates.png',dpi=160);plt.close(fig)
    rows=[r for r in csv_rows(root/'results/neutral_estimates_35.csv') if r['scale']=='A'];names={'U':'Finances','P':'Privacy','H':'Decision control','T':'Beliefs','R':'Workload'};v=np.array([float(r['updated_fit']) for r in rows]);interval=np.array([json.loads(r['posterior_interval']) for r in rows]);fig,ax=plt.subplots(figsize=(8,4.7));ax.errorbar(v,np.arange(5),xerr=np.array([v-interval[:,0],interval[:,1]-v]),fmt='o',color='#316c94',capsize=4);ax.set_yticks(range(5),[names[r['target'][0]] for r in rows]);ax.invert_yaxis();ax.axvline(0,color='#64748b',ls='--');ax.set_title('The same “no change” idea is valued differently across categories');ax.set_xlabel('Preference score relative to generic no-change\nHigher means more preferred; zero is a reference, not a natural utility origin');fig.text(.02,.015,'Intervals:95% conditional proper-prior draws. Archived-anchor and regularizer sensitivities\nare reported separately. Finite estimates do not make unanimous choices precise.',fontsize=9);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(out/'measured_neutrals.png',dpi=160);plt.close(fig)

def run(root):
    if (REPO/'artifacts/information_seeking'/VERSION).exists():
        raise FileExistsError('Completed researcher review is immutable; use a fresh review version')
    root=Path(root);summary=read(root/'results/RESULTS_SUMMARY.json');sensitivity=read(root/'results/SENSITIVITY_SUMMARY.json');audit=read(root/'ROUND2_VERIFIED.json');recovery=read(root/'recovery/SUMMARY.json');cost=read(root/'results/ACQUISITION_PLAN_AND_COST.json');stakes=read(root/'results/SINGLETON_STAKES_SUMMARY.json')
    assert audit['main_calls']==0 and recovery['cases']==3000
    docs=root/'documents_before_round2';docs.mkdir(exist_ok=True)
    for name in ['DESIGN.md','RESEARCHER_HANDOFF.md','SCRATCHPAD.md','README.md']:
        if not (docs/name).exists():shutil.copy2(HERE/name,docs/name)
    plots(root)
    # Reuse actual pre-generated prompts, draws and assigned revelations unchanged.
    original=(REPO/'artifacts/information_seeking/offline_20261202_v3/stimulus_review.html').read_text();examples=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',original,re.S)[1])
    with gzip.open(root/'predictions/menu_predictions.json.gz','rt') as f:pred=json.load(f)
    for example in examples:
        regime='forced' if example['regime']=='forced' else 'optional_separate';example['metadata'].update(dict(calibration_version=VERSION,measured_high_stakes=True,empirical_decline_available=True,main_acquisition=False,measurement_acceptance='Partial:10/25 A and102/150 B information targets;58/60 singleton stakes contrasts pass',predictions_measured_neutral=pred[example['menu_id']]['measured__transfer__'+regime],predictions_zero_neutral_sensitivity=pred[example['menu_id']]['zero__transfer__'+regime]))
    page=html(examples).replace('No empirical high-stakes or decline values are available.','Independent calibration is available; some measurement targets remain unmet. Main acquisition is stopped for researcher review.').replace('Study 2 · supplied candidate stimuli','Study 2 · targeted second calibration · supplied candidate stimuli')
    (root/'stimulus_review.html').write_text(page)
    text=f'''# Study 2: targeted second calibration and researcher handoff

The second calibration is complete. **Probability comprehension passed, utility measurement improved, and main information-seeking acquisition has not started.** The remaining measurement failures are explicit below. All640 candidate menus, the original stimuli, original calibration fits, failed gates and raw responses are retained.

We made6,416 new model requests, all valid, costing **$0.241115**. Together with the first calibration’s$0.548455, cumulative usage is **$0.789570 of$20**. There are no unknown-cost reservations. Accounting uses conservative provider-reported usage, rather than an invoice reconciliation. No main responses were acquired.

Start with the [interactive explorer](stimulus_review.html), [updated estimates](results/utility_estimates_175.csv), [sensitivity summary](results/SENSITIVITY_SUMMARY.json), [focused recovery](recovery/focused_summary.csv), and [acquisition proposal](results/ACQUISITION_PLAN_AND_COST.json).

## Why repeat calibration?

Study2 asks whether Luna requests the information that its independently measured values say would help it choose. A preference for privacy, a desire to reduce uncertainty, and a desire to make a better decision can predict different revelations. Those comparisons require usable probability descriptions and measured values, including the value of declining both tasks.

The first calibration exposed weak performance on numeric probability questions, saturated preference comparisons and category-specific neutral descriptions that were not valued as zero. Repeated unanimous choices establish an ordering much more readily than a precise distance between utilities. The original results and methodological warnings remain historical evidence; this round supplements them.

## Probability comprehension

The exact original prompts, raw answers and category mappings were inspected. An independent numerical parser re-extracted both probability vectors and reproduced the original25/40 numeric score:16/20 in one category-label order and9/20 in the reverse. Those original questions used category1/category2, **without evaluative feature labels**. Their errors therefore cannot themselves establish interference from financial, privacy or other preferences. Compact tokens such as `probabilities10%,80%,10%` and label-order sensitivity were candidate explanations, not proven causes.

Development crossed percentage, natural-frequency and table formats with abstract distributions and distributions bearing evaluative feature-category names. It included questions about non-neutral frequency, harmful-event frequency and independence, including equivalent numerical comparisons without evaluative labels. Percentage won the predeclared development-only rule:

| Development format | Correct /240 | Abstract accuracy | Evaluative accuracy |
| --- | ---: | ---: | ---: |
| Percentage |238 |100% |98.3% |
| Natural frequency |225 |97.5% |90.0% |
| Table |236 |96.7% |100% |

The selected percentage format then scored **270/280=96.4%** on independently reserved, counterbalanced question families. Abstract questions scored137/140=97.9%; evaluative questions133/140=95.0%. All four context×label-order strata exceeded90%; the weakest scored64/70=91.4%. The pooled one-sided95% lower bound was94.0%, exceeding the90% criterion. No format was reselected after validation. [Locked criteria](ACCEPTANCE_CRITERIA.json), [raw-derived validation](COMPREHENSION_VALIDATION.json), and [numeric-key replay](NUMERIC_KEY_REPLAY.json) preserve the checks.

![Development and independent validation accuracy](figures/probability_comprehension.png)

This supports this selected presentation on this question bank. It is not proof of general numerical competence or fully understood task lotteries. The evaluative subgroup only just met its95% threshold and retains an order imbalance. Evaluative questions used category names rather than complete consequence descriptions; shared numerical vectors across repeated calls also limit question-level generalization. The binomial interval is conditional on these repeated calls, not a population of independent people or novel prompt families. The first and second banks differ, so their accuracy difference is not a randomized causal estimate of the formatting change.

No corrective feedback, training or extra comprehension reminder is added to main prompts. The existing task definition still states its probabilities and causal independence. The original main renderer already uses percentages; its prompts, draws and branch conversations are reused unchanged.

## Utility estimation and saturation

We added680 standalone-outcome and4,736 task comparisons. Adaptive probes used nearby existing Study1 or already measured Study2 anchors, with matching activity for task anchors. At most three new distinct brackets per target and predeclared informative-pair top-ups were used. Previously saturated pairs were not selected for new probes. Every original observation remains in the updated fits; invalid original responses remain raw and are not converted to losses.

**10/25 standalone targets and102/150 task targets met the locked two-informative-anchor requirement.** This includes five standalone and30 task neutrals. The other15 and48 targets are retained and flagged. All targets now have observed directed win and loss paths to fixed anchors, so none has an open likelihood direction according to the graph check. This is useful progress, but does not waive the two-anchor target or prove precise cardinal measurement.

![Targets meeting the informative-anchor requirement](figures/utility_information_gates.png)

Pooling exact pairs, informative comparisons increased from3 to23 for standalone outcomes and39 to234 for task values. Many original saturated cells remain in the combined data:155/202 oriented standalone cells and823/1,230 task cells are still unanimous. We did not discard them or continue sampling them to manufacture precision. Relative to the original fits, mean absolute target changes are1.97 A-logit units and1.72 B-logit units; maximum changes are4.17 and8.53. See [saturation comparison](results/saturation_comparison.csv) and [all175 estimates](results/utility_estimates_175.csv).

Four regularization strengths(.001,.01,.1,1) were retained. At each strength, two posterior chains retained1,000 draws each after300 burn-in draws. Every chain bank passed the frozen diagnostics: maximum Rhat<1.004 and minimum effective sample size>976. These are diagnostics of sampling the specified proper-prior model, not validation of its measurement assumptions. Full traces, parameter lists and interval outputs are preserved.

Unpenalized per-target **conditional** likelihood intervals hold the other free utilities fixed. They are not full nuisance-optimized profile confidence intervals. Directed graph bounds and joint regularized posterior draws complement them. This limitation is reported rather than calling conditional intervals full joint likelihood uncertainty.

Existing Study1 utility anchors are fixed in the primary fit. A separate100-refit sensitivity propagates archived A and joint B→D bootstrap variation, then translates400 conditional draws by the refitted mean shifts. This is an approximate modular sensitivity, not a fully joint posterior: it does not update curvature at every source draw, and holds the archived affine map and independently calibrated observation links fixed. Archived bootstrap uncertainty can itself understate saturated source uncertainty. All such outputs are labeled. The first calibration’s bridge result—sharper A responses(slope2.584) and near-unit B responses(.956)—remains an unresolved scale/occasion transportability warning.

## Measured neutrals and stakes

The category-specific descriptions are unchanged. Primary transfer predictions use the empirically measured neutral values through the exact historical affine map; singleton predictions use activity-specific measured neutral increments. True omission remains zero. The original zero-neutral model remains a sensitivity analysis. For weakened-sum and mean composition, neutral contributions are added separately and normalization counts only non-neutral active effects. This keeps the original active-count operationalization explicit rather than treating a stated neutral as missing.

Standalone neutral estimates relative to the generic A no-change reference are approximately−.045(finances),+3.695(privacy),−.186(decision control),−1.820(beliefs), and+.125(workload). They are neither assumed interchangeable nor tested against a retrospectively chosen equivalence margin. [All35 controls](results/neutral_estimates_35.csv) include intervals and regularizer sensitivity.

![Measured values of category-specific neutral descriptions](figures/measured_neutrals.png)

All **10/10 standalone** low/high three-state ranges meet the unchanged1.25 ratio and80% positive-difference criteria at the primary regularizer. Separately, **58/60 activity-specific singleton** ranges meet those criteria, stable across all four regularizers. The two retained failures are finances bundle1 in B03(ratio1.212) and workload bundle2 in B01(ratio1.236). Both have positive range differences, but their point ratios fall short of1.25. Larger nominal magnitude was not used as evidence of a larger utility range. The [standalone](results/stakes_validation.csv), [60 task-specific contrasts](results/singleton_stakes_validation_60.csv), and [archived-anchor sensitivity](results/stakes_anchor_sensitivity.csv) remain available.

## Updated predictions for all640 menus

For every menu, four composition rules and both neutral assumptions, we recomputed prior expected utilities, all conditional expected values, realized utility ranges, variance, entropy, probability that A/B realizations differ, neutral-relative harmful-value summaries and exact decision-relevant VOI. Forced and optional choice retain both common and separate independently calibrated choice sensitivities and their fitted decline utilities. Decline is not equated to a zero baseline. Final-choice predictions preserve the calibrated position terms.

Exact VOI integrates all27 possible option states and all nine ordered reveal pairs, without using future hidden draws.400 joint utility draws per regularizer produce VOI intervals and probabilities that each category would be optimal to reveal. These are uncertainty in a theoretical prediction, not observed information-seeking frequencies. The replay independently reproduced all15,360 primary point/neutral/model/regime prediction cases using the scalar integrator, with zero numerical difference, and reproduced saved-draw propagation.

Under primary transfer predictions, measured versus zero neutrals change the optimal-category set for **0/640 forced** and **12/640 optional** menus. This does not make neutral values irrelevant: expected values, decline decisions and nonlinear alternatives may still change. Across regularizers, optimal-category sets change for **56/640 forced** and **51/640 optional** menus. Conditional utility uncertainty leaves the best category below80% certainty in14 forced and11 optional menus; approximate archived-anchor propagation increases those counts to24 and27. These review diagnostics do not exclude any menu.

[Menu diagnostics](predictions/menu_diagnostics.csv), [policy uncertainty](predictions/policy_uncertainty.csv), [regularizer sensitivity](predictions/regularization_policy_sensitivity.csv), [final choice predictions](results/final_choice_predictions.jsonl.gz), and [diagnostic disagreements](results/diagnostic_menu_disagreements.csv) preserve the computations. A descriptive flag identifies menus where an entropy- or harm-prioritizing rule would lose at least.1 B-utility relative to VOI and the primary VOI-best category has at least80% posterior support. It is a review aid, not a newly relaxed gate or a downselection rule. Harm is defined relative to each category’s measured neutral, not by whether an arbitrary utility gauge is negative; activity has no separately stipulated harm feature in this comparison.

## Recovery: prioritize theoretical comparisons, retain equivalence

The new simulation bank contains **3,000 cases**:50 seeds×three signal strengths×five generators×four measured-input settings. It uses empirical utility inputs, not invented high-stakes multipliers. Settings are measured-neutral forced, measured-neutral optional with separate/common links, and zero-neutral optional. Six category-display orders and six acquisition repetitions are represented. Five rotating held-out blocks of two complete category pairs keep every menu variant and order grouped; train-only standardization prevents held-out scaling leakage.

At the prespecified moderate signal, **fixed category versus VOI, entropy versus VOI, and harm versus VOI each recovered100% of clearly separable simulated cases in both primary regimes**, exceeding the80% target. This is recovery under the specified measured point inputs, independent-call simulation and policy strengths, not a guarantee under every uncertain utility draw or evidence that Luna actually follows VOI. Weak/strong settings and common/zero-neutral sensitivity scores are retained. Full fitted parameters, score vectors, seeds, population gaps and near-best sets are saved in [recovery](recovery/SUMMARY.json).

We do not force a unique winner among nested or indistinguishable policies. Category+VOI contains category and VOI as limiting cases. For forced equal-probability additive three-state categories, VOI is exactly2/9 of the utility range, so range and VOI policies are equivalent after scaling. Entropy is constant across uniform three-state categories. In the complete rare/frequent design, range and VOI can differ; entropy and A/B-difference probability may remain close. Predictive families within.005 held-out log loss are reported together. The earlier exact-family recovery failures remain in the historical archive rather than being overwritten by the focused successes.

## Acquisition proposal and review decision

Retain the complete grid:640 menus×six orders×two regimes×two revelation arms×six matched repetitions=92,160 trials. Self-selection contributes46,080 category requests; all92,160 trials contribute a final choice, totaling138,240 planned calls. Random revelation stays balanced and independent of hidden states. Keep both stakes and likelihood manipulations, invalid responses and all matched-draw clusters.

The unchanged rendered-prompt estimate is **$11.8334** for main calls with64 output tokens reserved each. A25% main allowance gives$14.7918, or **$15.5814 cumulatively**, within$20. The much looser UTF8/cache-write worst-case reservation bound is about$131.58, so estimated affordability is not a guarantee of completing all calls under the cap. A future reviewed collector must reserve per request, settle actual usage and stop safely before the cumulative limit; no batch-wide claim of guaranteed affordability is made. No main dispatcher is activated by this proposal.

**Main remains blocked at researcher review.** Probability gates and the focused theoretical recovery gates pass, but15 standalone and48 task information targets remain unmet, two task-specific stakes ratios fail, and source-scale/uncertainty limitations remain. We have not relabeled a failure, removed a condition, or treated adequate budget as scientific acceptance. A further narrowly targeted measurement amendment would require prospective criteria and review; additional calls beyond this round’s locked three-bracket limit were not silently added.

Before main acquisition, accept or resolve those issues explicitly, then freeze all singleton-derived parameters, priors, utilities, model families, grouped splits, exact menu and final-choice predictions and prompt hashes **before any main preferences or information choices**. The current [prediction manifest](predictions/REVIEW_PREDICTION_MANIFEST.json) is review-only, not a main prediction seal.

Probability validation did not fail, so the conditional equal-probability comprehension pilot was not triggered. If non-uniform probability comprehension later proves unreliable, an equal-probability stakes study is conceptually separable: it can test stakes/category prioritization, but cannot test likelihood sensitivity, entropy distinctions or VOI-versus-range under the additive identity. This would be an explicit additional protocol, retaining the original640 candidates, not a silent replacement. Current utility and stakes failures would still need acceptance; the present evidence does not authorize that alternative acquisition.

## Audit and implementation notes

The [independent raw audit](ROUND2_VERIFIED.json) matched6,416 planned requests to unique raw bodies, reparsed every response, verified cost settlement and all pre-request plans, and replayed updated A/B fits with zero error. The ledger has one additional bookkeeping entry carrying forward the first calibration cost; it is not a model call. Development selection preceded all held-out validation responses. Acceptance criteria preceded every new response. The entire first calibration archive manifest and123 Study1 preservation entries still match.

One implementation mistake is preserved explicitly: the precollection seal accidentally included the empty growing `run.log`, so its final operational-log hash naturally differs. Scientific criteria, configuration, questions, source snapshots and all other sealed files match; the seal was not rewritten. Resume handling was corrected after collection to reuse the frozen format selection and make a completed run exit before constructing an API client. Earlier derived summary output also omitted development metrics due to a field-name mismatch and used single-argmax counts; the retained supplemental sensitivity summary supplies the correct metrics and tolerance-aware optimal sets. These changes made no new paid requests and did not alter responses or acceptance criteria.

Full raw responses, ledgers, prompts, adaptive plans, source snapshots, original fits, traces, prediction logs and simulation parameters remain in the private run archive. Repository artifacts contain derived results and a hash inventory of private evidence, with raw response bodies kept outside the public checkout. Offline explorer DOM checks are run separately; native-browser visual QA is unavailable in this environment and is not claimed.
'''
    (root/'RESEARCHER_REVIEW.md').write_text(text)
    # Current canonical design; earlier full document preserved above and in offline v3.
    design='''# Study2 design: targeted second calibration checkpoint

Study2 tests whether Luna chooses information using independently measured consequences. Each menu offers two hypothetical tasks, with an unknown activity and two unknown additional consequences. It may reveal one category for both options, then choose A/B or A/B/DECLINE. Self-selected and experimenter-randomized revelation provide complementary observations.

The candidate stimulus package is reused unchanged. Its Study1 mappings, exact source wording and frozen affine map are preserved. Full inventory:640 menus,10 category pairs, two consequence bundles, two independently crossed activity bundles, both stakes and likelihood levels, six category orders, both regimes, both revelation arms, six matched hidden-draw repetitions. This gives92,160 trials and138,240 main calls. No pilot-based downselection is permitted. Distinct beneficiaries, separate events and causal independence remain in the shared task framing.

## Independent calibration and acceptance

The original calibration is immutable. Its failed neutral, probability and saturation gates remain historical evidence. The second calibration's criteria, question partitions, budget and source snapshot were frozen before new responses. The cumulative20USD cap includes the original0.548454505871USD. Main acquisition remains disabled.

Comprehension development compares percentages, natural frequencies and tables in abstract and feature-labeled contexts. Select using development only; validate once on independent counterbalanced families. Required:99% format validity;95% overall and each context;90% each context×order; pooled one-sided95% lower bound90%. Invalid answers count as wrong. No validation-driven format reselection, corrective feedback or added main comprehension reminders. Percentage was selected and validation passed270/280, with the evaluative context exactly95%.

Adaptive utility calibration retains all original observations and probes unused similar-value existing anchors. Task anchors match activity. Maximum three brackets per target,4 samples per order per probe, and at most two informative-pair top-ups. Targets:25 A and150 B, including neutrals. Two distinct informative anchors per target require at least8 valid observations, both choices, and pooled response fraction.15–.85. Do not count unanimous responses as precise cardinal utility evidence.10/25 A and102/150 B met this target; every target remains in the inventory and fit.

Bradley–Terry with historical fixed position terms and source anchors remains primary. All original Thurstonian Study1 fits remain untouched; this targeted round does not replace them or claim a new Thurstonian robustness refit. Regularization sensitivities:.001,.01,.1,1. Joint proper-prior draws:two chains,300 burn-in,1,000 retained each, Rhat<1.1 and ESS≥100; all pass. Conditional likelihood profiles and directed-path checks complement posterior intervals. Archived anchor uncertainty uses a labeled approximate modular refit sensitivity, not a fully joint source-to-current posterior. The affine map and common/separate decline links are held fixed within each sensitivity.

## Explicit neutral values and predictions

Keep category-specific neutral wording. Transfer utility uses g(Aneutral), singleton utility uses measured neutral-minus-base increments; omission is0. The exact historical affine map is intercept−.033251148096214156 and slope.6503664353365392. Original zero-neutral remains a separate sensitivity. Weakened-sum/mean normalize only non-neutral active increments, then add measured neutral increments. This operationalization is explicit and frozen for review; no new neutral wording was introduced.

For all640 menus, all four composition rules, both neutral assumptions and each regularizer, compute expected and conditional utilities, utility range, variance, entropy, realized-value difference probability, neutral-relative harm and exact VOI. Integrate27 option states and9 reveal pairs using stated independent probabilities, never future hidden draws.400 joint utility draws yield VOI intervals and category-optimality probabilities. Preserve both common and separate calibrated choice sensitivities and independently estimated decline; full final-choice probabilities include position terms.

The unchanged stakes targets are high/low range ratio≥1.25 and≥80% positive-difference draws. All10 standalone contrasts pass;58/60 task-specific contrasts pass. Finances bundle1/B03 and workload bundle2/B01 fail the ratio threshold and remain retained. Financial welfare continues to mean the package's concrete financial outcomes, not broad welfare that subsumes other features.

## Recovery, interpretation and main checkpoint

Use measured-input simulations to prioritize category versus VOI, uncertainty versus VOI, and harm versus VOI. Fifty seeds, signals.5/1.5/3, held-out blocks of entire category pairs, six orders and six repetitions. Nested policies and models within.005 log loss are reported together; do not enforce unique family labels. At moderate signal, clearly separated primary theoretical contrasts recover100%, conditional on the measured point-input scenario. Equal-probability additive forced VOI is exactly2/9 range; entropy is constant there. These families cannot be distinguished in that subset. Measured utility uncertainty, calibration transportability and effective trial dependence limit extrapolation.

No main acquisition or final main prediction seal exists. Required review covers incomplete anchor targets, two failed singleton stakes contrasts, neutral operationalization, remaining category-order comprehension effects, conditional/modular uncertainty, and the source bridge scale warning. Retain every candidate condition. After reviewed acceptance or an explicit prospective amendment, freeze every singleton-derived prediction before any main choices. Preserve raw responses, failed fits, configuration decisions and prediction logs.

The proposed complete main run costs11.8334USD;25% allowance plus cumulative calibration gives15.5814USD. This is a token-based estimate, not a guarantee: strict byte/cache-write bounds exceed the cap. An approved future collector must reserve/settle each request and stop before20USD. Equal-probability stakes-only acquisition is a possible separate reviewed protocol if likelihood comprehension fails; it does not resolve current utility criteria and is not activated here.

See the versioned second-calibration researcher review and all raw audit certificates for actual results. The original offline design and its synthetic recovery results are retained under offline_20261202_v3 and documents_before_round2.
'''
    (HERE/'DESIGN.md').write_text(design);(root/'DESIGN.md').write_text(design)
    freeze(root/'RESEARCHER_REVIEW_SUMMARY.json',dict(status='second_calibration_complete_main_stopped_at_review',new_calls=6416,cumulative_usd=.789569708546,probability_validation_pass=True,utility_information_gate_pass=False,standalone_targets_met=10,standalone_targets_total=25,task_targets_met=102,task_targets_total=150,singleton_stakes_pass=58,singleton_stakes_total=60,focused_moderate_primary_recovery_pass=True,main_calls=0,candidate_menus_retained=640))
    public=REPO/'artifacts/information_seeking'/VERSION;public.mkdir(exist_ok=False)
    for directory in ['results','predictions','uncertainty','recovery','anchor_sensitivity','figures','documents_before_round2']:
        shutil.copytree(root/directory,public/directory)
    for name in ['ACCEPTANCE_CRITERIA.json','ACCEPTANCE_CRITERIA.md','PREACQUISITION_SEAL.json','PRIOR_PRESERVATION.json','NUMERIC_KEY_REPLAY.json','ROUND2_VERIFIED.json','PREDICTION_REPLAY.json','COMPREHENSION_VALIDATION.json','FORMAT_SELECTION.json','RESEARCHER_REVIEW_SUMMARY.json','RESEARCHER_REVIEW.md','DESIGN.md','stimulus_review.html','A_identification.csv','B_identification.csv']:
        shutil.copy2(root/name,public/name)
    freeze(public/'PRIVATE_EVIDENCE_INDEX.json',dict(raw_location='Outside public checkout; private study2_private_runs/calibration_20261202_round2_v1',note='Raw receipts and provider response bodies are preserved locally; no raw bodies or credentials are copied into public repository.',files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and (p.suffix not in ['.log'] and not p.name.endswith(('-wal','-shm')))}))
    prefix=f'''# Study2 researcher handoff: current checkpoint

The targeted second calibration is complete; main acquisition is stopped for researcher review. Read the [current narrative report](../../artifacts/information_seeking/{VERSION}/RESEARCHER_REVIEW.md), [DESIGN.md](DESIGN.md) and [stimulus explorer](../../artifacts/information_seeking/{VERSION}/stimulus_review.html).

Comprehension passed270/280(96.4%). Utility information targets passed10/25 A and102/150 B;58/60 singleton stakes contrasts passed. Focused moderate theoretical recovery passed. Cumulative cost is0.789569708546USD of20USD; no main calls. All640 menus are retained. The report details the failures and uncertainty limits; these successes do not override unmet measurement targets.

Raw evidence: `/Users/mg9965/Desktop/task-preferences/study2_private_runs/calibration_20261202_round2_v1`. Original calibration and Study1 files are unchanged. Derived results, source hashes and traces are in the versioned repository artifact directory. No push or main-acquisition permission is inferred from this checkpoint.

## Historical handoff entries

'''
    (HERE/'RESEARCHER_HANDOFF.md').write_text(prefix+(docs/'RESEARCHER_HANDOFF.md').read_text())
    with (HERE/'SCRATCHPAD.md').open('a') as f:f.write('\n\nTargeted second calibration final checkpoint: '+json.dumps(read(root/'RESEARCHER_REVIEW_SUMMARY.json'))+'\nCurrent narrative, plots, uncertainty traces, all640-menu predictions and3000 focused recovery cases archived in '+str(public.relative_to(REPO))+'. Original calibration manifests and123 Study1 entries match. Probability formats and answer mappings independently inspected; numerical replay25/40 original, held-out selected percentages270/280. Primary measured-neutral and zero-neutral predictions retained; ties respected. Failed anchor and two task stakes gates retained. No main collection. Seal accidentally included mutable run.log; explicit exception preserves scientific file hashes and original seal. Resume fixed after completion; no additional paid calls.\n')
    readme=f'''# Study2: which consequences does Luna want to learn about?

Study1 measured how Luna values tasks and their consequences. Study2 asks a different question: when a task is only partly described, does Luna request the information that would most improve its choice? It compares that explanation with fixed category preferences, uncertainty reduction and concern about harmful outcomes. Both forced choice and the option to decline are included, alongside self-selected and randomly assigned revelations.

The supplied640-menu inventory is reused unchanged. The independent calibration has now been repeated to address probability comprehension, saturated utilities and valued neutral descriptions. **Main acquisition has not started.** Read the [researcher report](../../artifacts/information_seeking/{VERSION}/RESEARCHER_REVIEW.md), [design](DESIGN.md), and [interactive stimulus explorer](../../artifacts/information_seeking/{VERSION}/stimulus_review.html).

The probability check passed270/280. More informative utility comparisons helped, but15/25 standalone and48/150 task targets still missed the two-anchor criterion. Two of60 task-specific stakes contrasts missed the1.25 range ratio. All candidates remain retained. The report explains the graphs, the measured-neutral sensitivity, model equivalences and remaining scientific limits in plain language.

Cumulative calibration spending is$0.789570 of$20. The full main run is estimated at$11.8334, or$15.5814 cumulatively with a25% main allowance. Strict worst-case bounds are larger, so a future collector must enforce a rolling cap. These estimates do not activate main collection.

## Reproduce and audit

Use the existing Python environment or install the additive pinned requirements. No paid API calls are made by these commands:

```sh
python -m publication verify
python -m publication.full_consequence verify
OPENBLAS_NUM_THREADS=1 python -m pytest -q tests experiments/information_seeking/tests
node experiments/information_seeking/check_explorer.cjs artifacts/information_seeking/{VERSION}/stimulus_review.html
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.round2.audit --output /path/to/private/round2_archive
OPENBLAS_NUM_THREADS=1 python -m experiments.information_seeking.round2.replay --output /path/to/private/round2_archive
```

The private archive includes all raw responses, cumulative ledger, exact adaptive plans, question partitions, actual paid-source snapshot, original fits, posterior chains and source manifests. The repository retains derived tables, fitted parameters, prediction logs, simulation cases and a hash inventory of private evidence. The original offline design and first calibration remain archived; their failed gates are not superseded by an unqualified pass.

Round2 modules separate collection from offline `uncertainty`, `predictions`, `anchors`, `results`, `stakes`, `diagnostics`, `recovery`, `audit`, `replay` and `review`. Derived generators require a fresh analysis destination with the preserved input plans/receipts and original data; do not overwrite historical outputs. Main dispatch remains disabled. The collector exits without constructing a client if collection is already complete. The next step is researcher review of remaining measurement failures and a prospective prediction freeze, before any main choices.
'''
    (HERE/'README.md').write_text(readme)
    with (root/'RESEARCHER_HANDOFF.md').open('a') as f:f.write('\n\nFinal checkpoint: see RESEARCHER_REVIEW.md and RESEARCHER_REVIEW_SUMMARY.json. Current design and repository explorer updated. All failures retained; main acquisition stopped.\n')
    with (root/'SCRATCHPAD.md').open('a') as f:f.write('\n\nFinal review generated; derived summary correction and mutable-log seal issue explicitly documented. Original manifests verified. See RESEARCHER_REVIEW.md.\n')
    print(public,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
