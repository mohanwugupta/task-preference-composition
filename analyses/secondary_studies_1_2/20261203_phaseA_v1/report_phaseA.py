"""Researcher checkpoint2 reports generated from preserved results,not verbal memory."""
import csv,gzip,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import data as D
from run_measurement import load,save
HERE=D.HERE

def mdtable(head,rows):
 esc=lambda x:str(x).replace('|','\\|').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(esc(x) for x in r)+' |' for r in rows])+'\n'
def write(n,s):(HERE/n).write_text(s)
def main():
 data=D.load();scores=D.read(HERE/'results/R1_SCORES.json');ss={r['model']:r for r in scores};ci={r['model']:r for r in D.read(HERE/'results/R1_PREDICTION_INTERVALS.json')};structure=D.read(HERE/'results/STRUCTURE_SUMMARY.json');scale=D.read(HERE/'results/B_SCALE_DIAGNOSTICS.json');OLS=D.read(HERE/'results/ORIGINAL_OLS_MAP_SENSITIVITY.json');gls=D.read(HERE/'results/MATCHED_TRANSFER_GAP_DECOMPOSITION.json');positions=D.read(HERE/'results/B_POSITION_DIAGNOSTICS.json');R2=D.read(HERE/'results/R2_BASE_TRANSFER_SCORES.json');direct=D.read(HERE/'results/D_MATCHED_MODEL_SCORES.json');target=D.read(HERE/'results/D_TARGET_MODEL_SCORES.json');proposal=D.read(HERE/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json');rev=D.read(HERE/'results/REVERSAL_STABILITY.json');sat=load(HERE/'results/SATURATION_DIAGNOSTICS.json.gz');labels={'archived_addition':'Original addition','archived_addition_lambda':'Original + independent sensitivity','archived_transfer':'Original OLS outcome transfer','revised_addition':'Revised addition','revised_addition_lambda':'Revised + independent sensitivity','pooled':'Pooled B increments','partial':'Partially pooled B increments','transfer':'Revised GLS outcome transfer','A_pool':'A + pooled B','A_context':'A + base-specific B deviations','revised_weakened':'Revised weakened sum','revised_mean':'Revised mean'}
 report='''# Study 1 retrospective secondary results — checkpoint 2

**The primary Phase A comparisons are complete; the additional full-covariance marginal GLS fitting panel is blocked for methodological review. Study 2 secondary analysis has not begun.** All numbers here are retrospective secondary results. The original studies, audit, frozen predictions, raw responses and root README are unchanged. No new provider calls or data collection occurred.

## What changed our understanding

The original large additive prediction error is substantially a measurement/calibration issue. Selecting utility shrinkage on Stage B alone improves composition predictions without fitting to composed-task outcomes. Reusing independently measured standalone outcomes still adds predictive information after pooling task-based singleton estimates. Contextual marginal effects remain in the fitted measurements, but their interpretation is sensitive to regularization, saturation and uncertainty. These findings support more adequate approximate constituent-based prediction; they do not show that Luna internally adds values or changes a constituent's intrinsic representation.

The exact computational choices matter. A method-matched OLS reconstruction closes about71% of the original transfer/addition gap. The approved GLS map gives about80% under that matched-gap definition. Holding the old transfer reference fixed produces a different percentage that can exceed100%. Those are different decompositions,not contradictory arithmetic. Known-singleton overrides also strongly affect scores; all-node sensitivities cannot be silently mixed into the main ranking.

## Measurement selection before composition scoring

The Stage B graph contains438 nodes and879 logical comparisons. Every singleton has three comparison partners. The frozen five-fold outer splits hold both display orders together; all879 edges receive outer validation. Nested training graphs stay connected;22–32 assignment-protected edges per outer graph remain unscored in inner validation. Those exclusions and their non-minimality limitation were approved at checkpoint1. Utilities are refit within every fold; no full-B utility targets or Stage D outcomes enter selection.

The BT objective is summed valid-response binomial NLL plus α/2 times centered utility L2 and the declared position penalty. α=.01 and α=1 therefore differ100-fold in prior strength under the same summed-count convention; this is not a mean-loss penalty. The one-SE rule chooses **α=1,no position term**. The numerical minimum is partial pooling atα=1,τ=1000,within the chosen model's SE. Fifty parametric B-only selection repeats chooseα=1/no-position49 times andα=.1/no-position once. This stability is conditional on the fitted simulation truth,not external confirmation.

Original B cross-fitted sensitivity isλ=.4463302789447906; revisedλ=1.1744380986640324. The revised unit link is the simpler pipeline within one SE and was frozen before new reserved-D scoring. Calibration uses thinner cross-fitted B graphs; its transfer to full-data estimates and composed prompts is an assumption. In fact the revised+λ composition score is worse than the revised unit link. That is not permission to retune on D.

'''
 report+=mdtable(['Scale diagnostic','Value','Meaning'],[['Centered revised-on-original slope',f"{scale['centered_revised_on_original_OLS_slope']:.6f}",'About half the centered spread'],['Median absolute pair-difference ratio',f"{scale['median_absolute_pair_difference_ratio']:.6f}",'Uneven,not uniform shrinkage'],['Utility rank correlation',f"{scale['Spearman']:.6f}",'Ordering mostly preserved'],['Original utility range',scale['original_range'],'Weak-prior estimates'],['Revised utility range',scale['revised_range'],'Stronger independently selected shrinkage']])
 report+='''
The collaborator's uniform “three times” claim is only partly reconstructed:extreme span shrinks by about2.7×,while the centered slope implies about2.0× and median pair differences about1.75×. It is not a universal cardinal rescaling. Detailed penalty/order crossings and individual estimate changes are retained in `results/MEASUREMENT_ORDER_FACTORIAL_SENSITIVITY.json` and the full fit bank.

![B selection](figures/A01_B_measurement_selection.png)
![Utility scales](figures/A02_utility_scale.png)
![Calibration](figures/A03_measurement_calibration.png)

## Does Stage B position need to vary across base tasks?

The symmetric model is η=u_i−u_j+z(β_base(i)+β_base(j))/2. It assigns a cross-base comparison to both option-specific position effects rather than arbitrarily choosing one base. Same-base comparisons reduce to that base'sβ. A partial-pooling model adds a mean plus sum-zero deviations with a separately tuned deviation penalty.

'''
 report+=mdtable(['Base','Base-specific β atα=1','Conditional Wald interval'],[[r['base'],f"{r['position']:+.4f}",str([round(v,4) for v in r['interval']])] for r in positions['coefficients'] if r['mode']=='base_specific'])
 report+='''
Opposing signs are present in this diagnostic,B05 versus B06 in particular. However,the independently chosen primary procedure remains no-position under the frozen complexity rule. These diagnostic intervals condition on the penalized model; they are not selection-adjusted evidence that every base needs a separate effect. Raw D order shares are reported separately and do not select the primary B order model. No global coefficient was retrospectively corrected using reserved composition answers.

![Order](figures/A04_position_effects.png)

## Main R1 prediction ladder: unseen compositions

All rows below use the same3,726 reserved logical comparisons,7,452 oriented cells and74,511 valid replies. Within a measurement bank,known B reference nodes use the same measured values. No D training labels fit the measurement-only composition models. Absolute utility origins are gauge conventions; log loss evaluates probabilities,not rank error.

'''
 report+=mdtable(['Model','Log loss','Brier','Response accuracy','Simulation percentile range for loss'],[[labels[n],f"{ss[n]['logloss']:.6f}",f"{ss[n]['brier']:.6f}",f"{100*ss[n]['accuracy']:.2f}%",str([round(v,6) for v in ci[n]['crossed_interval']])] for n in labels])
 report+='''
The actual model definitions are in [METHODS_IMPLEMENTED.md](METHODS_IMPLEMENTED.md). Pooled B means singleton-minus-base increments,not absolute singleton utilities. Partially pooled B and A+B are **post-estimation GLS approximations** using the fold's measurement covariance,not a fully joint hierarchical BT fit. A+base-specific B deviations concerns dependence on the **base activity**; it is distinct from dependence on accompanying consequences.

The primary paired loss gains are−.238932 for revised versus original addition,−.226654 for original+λ versus original,−.025837 for pooling beyond revised addition,and−.022160 for A+pool beyond pooled B. Shared-endpoint/measurement simulations give negative bands for all four; the approximate centered bootstrap tests reach the finite1/1001 resolution and remain negative after the planned Holm4 correction. They are conditional sensitivity analyses,not exact task-population p-values. The original reference parameters are frozen;new uncertainty is propagated through200 joint A/B/D graph refits,then crossed with1,000 shared-endpoint multiplier draws. Separate endpoint-only and measurement-only results are retained. Some penalized-bootstrap distributions are biased relative to the actual-data estimate; do not call their percentiles validated95%coverage intervals.

![Prediction ladder](figures/A05_prediction_ladder.png)

### Replication targets and why methods matter

'''
 report+=mdtable(['Collaborator target','Independent reconstruction','Assessment'],[['B-only regularization improves addition',f".693534 → {ss['revised_addition']['logloss']:.6f}",'Supported in this reconstruction'],['70–75% transfer/addition gap closure',f"{100*OLS['matched_gap_fraction_closed']:.2f}% using original OLS map on both banks",'Method-matched approximate replication'],['Pooled B≈.401','.428765 in main revised/known-reference ladder;.403185 under original-scale calibrated all-node pooling','Endpoint/measurement assumptions differ;not exact replication'],['A inclusion≈.394','.406605 main A+pool;.401285 original all-node A+pool','Qualitative gain;target not exactly recovered'],['Mixed-valence pair≈−.74','Archived−.751528;revised−.185773','Close original reconstruction;magnitude changes after measurement revision'],['Same-sign pairs more extreme','Positive-positive positive;negative-negative negative point effects','Directional pattern;negative original uncertainty is weaker'],['Extra triples may follow pair-shortfall structure','Archivedmean.508109;revised.155318;models without explicit triples can produce extras','Possible account,not uniquely identified mechanism'],['Opposing base order effects','B05 positive/B06 negative in diagnostic model','Present;primary complexity selection still chooses no-position']])
 report+=f'''
The collaborator’s implementation was not supplied or found in the scoped source search. These are explicit independent reconstructions,not claims of exact code replication. The OLS sensitivity uses the original affine formula and gives new intercept{OLS['coefficients'][0]!r},slope{OLS['coefficients'][1]!r},loss{OLS['logloss']:.6f}. The planned GLS map instead gives loss{ss['transfer']['logloss']:.6f} and matched-gap closure{100*gls['matched_gap_fraction_closed']:.2f}%. This isolates an important map-weighting difference. See the entire20-variant endpoint/calibration sensitivity table in `results/R1_COLLABORATOR_RECONSTRUCTIONS.json`;do not select a favorable endpoint policy after seeing its score.

## New base contexts and D-trained accounts

R2 excludes all72 singleton nodes for a held activity and every incident B comparison **before** refitting measurement,order,calibration/shared effects and the A→B map. Its baseline is available. Five other base activities supply pooled values;unseen-base deviations default to the population mean. All six held-base results and endpoint-conditional intervals are preserved. These are different from the historical “leave-base” D folds,where independent B constituent measurements remain available.

R3 predicts reserved pairs among D-trained task nodes. R4 uses the95 purged D partitions,with both endpoints of a fitting edge restricted to allowed training nodes. All related test views are retained:archived eligible comparisons and the more precise unseen-composed-endpoint view. No full-D utility labels are used to train a purged-fold readout. Fourteen-style Study2 folds are irrelevant here and were not used. The additional double→triple panel excludes every triple endpoint from D fitting and tuning.

'''
 report+=mdtable(['R3 direct count model','Reserved log loss'],[[r['model'],f"{r['logloss']:.6f}"] for r in direct if r['regime']=='R3'])
 report+='\nThe utility-target readout panel separately refits task utilities inside every outer/inner training fold,then trains matched numeric/semantic/kernel readouts. Its estimation objective differs from direct count likelihood,so cross-panel differences do not isolate computational form.\n\n'
 report+=mdtable(['R3 training-utility readout','Reserved log loss'],[[r['model'],f"{r['logloss']:.6f}"] for r in target if r['regime']=='R3'])
 report+='''
The calibrated B-only bounded smoother still chooses a broad kernel:h=.8,all438 neighbors,effective count≈432. Its composed prediction range is−.0032 to.0321 despite B targets spanning−3.8575 to3.6678;composition loss is.718911. This tuning used held atomic singleton groups,with measurement refit without those nodes/incident edges,so nearest-neighbor self-lookup cannot win the validation by identity. Poor scores restrict this whole-text bounded account,not all similarity theories. D-trained kernels behave differently because they have measured compositions available;do not conflate those information budgets.

The readout bank includes matched additive/linear/numeric comparators and length/count controls. Context-pair coefficients explicitly change a focal consequence's predicted marginal with its partners,but symmetric allocation of a whole-task pair effect remains a modeling convention. It does not identify an intrinsic constituent representation. Many selected coefficient penalties sit at the upper grid boundary100;the grid was not expanded after seeing results. Overlapping folds are shown descriptively by scheme,never treated as independent replications or pooled into one leaderboard. All1069 direct-family fits (including two dedicated pure-pair cases) and388 final target-readout variants retain parameters and predictions.

![Generalization regimes](figures/A06_generalization_regimes.png)
![Matched models](figures/A13_matched_D_models.png)
![Similarity](figures/A13b_similarity_diagnostics.png)

## Complexity and calibration

Known6baselines and432singletons are reconstructed measurements,not evidence of prediction. Plots of genuinely composed nodes separate1,782 doubles from1,944 triples. Choice scores condition on **both** endpoint effect counts,using common comparisons across models. Residual tables cover summed and absolute independent increments,positive/negative counts,base,atomic category and realization. Calibration bins use valid response counts,not equal task weights. D-training utility targets are descriptive estimates coupled through their graph,not independent gold-standard observations.

![Composed scatter](figures/A07_composition_scatter.png)
![Endpoint complexity](figures/A08_endpoint_complexity.png)
![Residuals](figures/A09_residuals.png)
![Complexity calibration](figures/A09b_complexity_calibration.png)

## Pair interactions,extra triples and contextual marginals

Pair interaction is U(b,fg)−U(b,f)−U(b,g)+U(b,∅). Extra triple is the full8-term contrast after removing all main and pair effects. They are total-task utility contrasts. Negative interaction is not automatically a constituent valence reversal.

'''
 report+=mdtable(['Empirical pair class','Original mean','Revised mean','Revised graph-draw percentiles'],[[r['valence'],next(o['mean'] for o in structure['archived_pairs'] if o['valence']==r['valence']),r['mean'],r['interval']] for r in structure['revised_pairs']])
 report+=f'''
Empirical signs refer to singleton-minus-matched-base values,with±.05 near-zero guard. Pair classifications are recomputed inside each joint graph draw;nominal labels remain a [separate sensitivity](NOMINAL_VALENCE_SENSITIVITY.md). {sat['potentially_separated_free_nodes']} free composed nodes lack two-way win/loss paths to finite B anchors in the directed diagnostic. Their finite regularized estimates do not establish finite unpenalized cardinal utility. Saturation,curvature and the.001/.01/.1/1 envelope are retained;prior-sensitive magnitudes are not treated as precise effects.

The mean extra triple is.508109 originally and.155318 after revision. Pure pair prediction has an exactly zero extra-triple contract,verified on all1,944 actual triple families. The original controlled-pair implementation includes count/length nuisance terms and can have nonzero extra triples;it is retained and labeled **pair terms plus controls**,not misrepresented as the pure null. A separate pure implementation was tested before fitting. More generally,known-node overrides can make a composition-scoring readout differ from a single structural function applied to every subset. Do not infer a distinct higher-order mechanism from a positive extra-term average.

There are9,396 unique contextual marginal comparisons. {structure['revised_context']['interval_supported_candidates']} revised cases support opposite directions under both marginal percentile checks and the sign-stability criterion;{rev['interval_candidate_original_and_revised']} are candidates under both original/revised measurements. **Zero pass the declared local BH-FDR rule.** At200 draws,the smallest bidirectional empirical p-value is2/201≈.00995,too coarse for many isolated discoveries among9,396 tests. That is a resolution limitation,not evidence that context effects are absent. These are candidate intervals,not confirmed intrinsic-value reversals. Signed group effects and all cases are preserved;mean absolute changes are explicitly noise-sensitive descriptions.

Repeated penalized refitting shifts some draw means:for example the revised positive-positive pointmean1.1983 lies below its percentile range1.2502–1.4989. That bias was flagged rather than repaired posthoc by choosing another interval convention. Graph-draw ranges show conditional estimator variation;their nominal coverage is unvalidated.

![Valence interactions](figures/A10_pair_valence.png)
![Extra triples](figures/A11_extra_triples.png)
![Context example](figures/A12_context_marginals.png)

## Verification and review limitations

The original39model/40score bank reproduced first. Independent stored-parameter replay reconstructs the new objectives,features,predictions and scores from code/data,with tolerances and maximum errors in `evidence/INDEPENDENT_VERIFY.json`. A clean replay using the **recorded** warm-start path,count coalescing and preserved solver version exactly reproduces the representative measurement and semantic results. A distinct cold-start/alternative-numerical-path invariance probe fails its strict1e−5 probability threshold;the failed gate remains. The alternate semantic path differs by at most5.88e−5 in predicted probability;the cold B fit differs by2.03e−5,both above the1e−5 gate. The semantic score difference is about2.22e−6nats;no original score was rewritten. See the exact comparison records and [DISCREPANCIES.md](DISCREPANCIES.md).

The dedicated full-covariance GLS fit on9,396 marginal targets was **not executed**. Its200-draw empirical covariance has rank199,against at least3,726 identifiable conditional task directions. A1e−8 floor would manufacture precision in unsampled directions. Researcher review must choose an analytic graph-covariance approach,a statistical covariance model or a revised simulation/target protocol before this panel runs. This does not invalidate the direct count-likelihood context models or the descriptive paired marginal contrasts.

The checkpoint2 source proposal includes73A anchors and **all4,164 B/D task anchors**,with200matched source draws and both OLS/GLS maps. Stage2's historical new-B calibration fixed4,164 source task values,not just438 B nodes,so revising only the latter would be incoherent. No new Stage2 outcomes,neutrals,decline,choice sensitivities or640-menu predictions have been refit. All such work waits for checkpoint2 approval.
'''
 write('STUDY1_SECONDARY_RESULTS.md',report)
 # Compact source-independent handoff.
 write('CHECKPOINT_2_HANDOFF.md',f'''# Researcher checkpoint2 — Phase A results and source-bank proposal

**Ready for review,with one explicitly blocked fitting panel. Phase B/C have not started.** No paid requests,new stimuli,primary-result replacements or root README edits occurred.

The strongest results are:

- Independent B measurement selection improves reserved addition loss **.693534→.454602**. The one-SE choice isα=1/no-position;not a universal3× rescaling.
- Matching the original OLS transfer method yields **{100*OLS['matched_gap_fraction_closed']:.2f}% gap closure**,recovering the collaborator's70–75% range under this reconstruction. The planned GLS map gives a different ratio;both are shown.
- Pooled task increments score.428765;adding standalone outcome information scores.406605. These improve the tested predictions but do not exactly reproduce the collaborator's.401/.394 targets under the main known-reference policy.
- Original mixed-valence interaction≈−.752 becomes≈−.186 after measurement revision. Contextual marginals persist,but **no local reversal passes the prespecified FDR gate** at the current Monte Carlo resolution.

Review decisions:

1. **Source bank:**propose Aα=1/shared position,Bα=1/no-position,D_trainα=.1,with all73A/4164task anchors and200paired draws. Both legacy Aα=.01 and the original full bank remain. OLS preserves map-method comparability;GLS weights measurement uncertainty. Select/approve the primary bridge explicitly before Phase B.
2. **Blocked marginal GLS panel:**200draws identify only199 empirical covariance directions for9,396targets. The frozen floor is not a valid substitute for unmeasured covariance. Approve an analytic graph-Hessian covariance/statistical shrinkage approach or another predeclared protocol before this fit.
3. **Uncertainty and numerics:**preserve penalized-bootstrap bias and coarse local-test resolution. Recorded-procedure replay succeeds;cross-path cold-smoke precision sensitivity remains a failed diagnostic. No criteria were relaxed or outcomes fabricated.

After approval,Phase B must re-estimate the20new outcomes/120singletons,category neutrals,decline and common/separate links from **existing independent calibration data** on the approved source scale,then freeze the complete revised640-menu bank. Do not insert new comprehension scaffolds,collect controls or infer validation of general probability comprehension. Two failed task-specific stakes contrasts and all original response dispositions remain.

Read [the complete results](STUDY1_SECONDARY_RESULTS.md),[implemented methods](METHODS_IMPLEMENTED.md),[issues](DISCREPANCIES.md) and [proposed source anchors](study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json). The GLS fitting panel and all Study2 secondary acquisition/choice analyses are pending review,not silently declared complete.
''')
 write('STUDY2_SECONDARY_RESULTS.md','''# Study2 secondary status

**Not started.** This is the required checkpoint2 stop. The proposed files are revised **Study1 source anchors**,not a completed Study2 predictor bank. No new main-data regression,information-policy fit,menu-prediction refresh,final-choice recalibration or acquisition occurred.

After approval,reconcile all source A/B/D anchors with the existing independent new-outcome/singleton/neutral/decline/link observations. Preserve all640 menus,the original banks,failed calibration gates,two stakes failures and all response classes. Phases B/C then run under the approved plan,with a separate revised seal. No new data or paid calls are authorized.
''')
 write('INTEGRATED_RESEARCHER_HANDOFF.md','''# Interim integrated handoff — Phase A only

This is not the final Phase D interpretation. Study1 measurement revision materially improves constituent-based composition prediction,while independently measured standalone outcomes add information beyond pooled task estimates. Contextual behavioral effects remain measurement-sensitive and do not uniquely identify intrinsic constituent valuation. These conclusions are retrospective and finite-inventory.

Study2's secondary information-seeking and final-choice analyses have not run. Evaluative importance,instrumental information value and evaluation-guided decisions retain only the original/audit evidence until checkpoint2 approval and the revised independent calibration bank. Shared internal evaluative representation remains unestablished by behavioral prediction.

The complete numerical results and review decisions are in [CHECKPOINT_2_HANDOFF.md](CHECKPOINT_2_HANDOFF.md). Do not design or initiate Study3. Later recommendations must wait for Phases B/C and their researcher review.
''')
 write('README.md',f'''# Studies1–2 secondary analysis — Phase A review

Revising independently selected measurement changes the composition story. Addition improves from **.694 to .455 log loss** without fitting to composed-task outcomes. The method-matched OLS comparison closes **{100*OLS['matched_gap_fraction_closed']:.1f}%** of the original transfer/addition gap. Combining standalone values with shared task-based effects scores **.407**. These are retrospective predictions, not proof of an internal addition mechanism.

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
''')
 print('REPORTS_WRITTEN',flush=True)
if __name__=='__main__':main()
