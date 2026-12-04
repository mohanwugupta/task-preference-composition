# Study 1 retrospective secondary results — checkpoint 2

**The primary Phase A comparisons are complete; the additional full-covariance marginal GLS fitting panel is blocked for methodological review. Study 2 secondary analysis has not begun.** All numbers here are retrospective secondary results. The original studies, audit, frozen predictions, raw responses and root README are unchanged. No new provider calls or data collection occurred.

## What changed our understanding

The original large additive prediction error is substantially a measurement/calibration issue. Selecting utility shrinkage on Stage B alone improves composition predictions without fitting to composed-task outcomes. Reusing independently measured standalone outcomes still adds predictive information after pooling task-based singleton estimates. Contextual marginal effects remain in the fitted measurements, but their interpretation is sensitive to regularization, saturation and uncertainty. These findings support more adequate approximate constituent-based prediction; they do not show that Luna internally adds values or changes a constituent's intrinsic representation.

The exact computational choices matter. A method-matched OLS reconstruction closes about71% of the original transfer/addition gap. The approved GLS map gives about80% under that matched-gap definition. Holding the old transfer reference fixed produces a different percentage that can exceed100%. Those are different decompositions,not contradictory arithmetic. Known-singleton overrides also strongly affect scores; all-node sensitivities cannot be silently mixed into the main ranking.

## Measurement selection before composition scoring

The Stage B graph contains438 nodes and879 logical comparisons. Every singleton has three comparison partners. The frozen five-fold outer splits hold both display orders together; all879 edges receive outer validation. Nested training graphs stay connected;22–32 assignment-protected edges per outer graph remain unscored in inner validation. Those exclusions and their non-minimality limitation were approved at checkpoint1. Utilities are refit within every fold; no full-B utility targets or Stage D outcomes enter selection.

The BT objective is summed valid-response binomial NLL plus α/2 times centered utility L2 and the declared position penalty. α=.01 and α=1 therefore differ100-fold in prior strength under the same summed-count convention; this is not a mean-loss penalty. The one-SE rule chooses **α=1,no position term**. The numerical minimum is partial pooling atα=1,τ=1000,within the chosen model's SE. Fifty parametric B-only selection repeats chooseα=1/no-position49 times andα=.1/no-position once. This stability is conditional on the fitted simulation truth,not external confirmation.

Original B cross-fitted sensitivity isλ=.4463302789447906; revisedλ=1.1744380986640324. The revised unit link is the simpler pipeline within one SE and was frozen before new reserved-D scoring. Calibration uses thinner cross-fitted B graphs; its transfer to full-data estimates and composed prompts is an assumption. In fact the revised+λ composition score is worse than the revised unit link. That is not permission to retune on D.

| Scale diagnostic | Value | Meaning |
| --- | --- | --- |
| Centered revised-on-original slope | 0.497333 | About half the centered spread |
| Median absolute pair-difference ratio | 0.572377 | Uneven,not uniform shrinkage |
| Utility rank correlation | 0.982283 | Ordering mostly preserved |
| Original utility range | [-10.054134707944131, 10.336130006948888] | Weak-prior estimates |
| Revised utility range | [-3.8575446841343988, 3.667763356070351] | Stronger independently selected shrinkage |

The collaborator's uniform “three times” claim is only partly reconstructed:extreme span shrinks by about2.7×,while the centered slope implies about2.0× and median pair differences about1.75×. It is not a universal cardinal rescaling. Detailed penalty/order crossings and individual estimate changes are retained in `results/MEASUREMENT_ORDER_FACTORIAL_SENSITIVITY.json` and the full fit bank.

![B selection](figures/A01_B_measurement_selection.png)
![Utility scales](figures/A02_utility_scale.png)
![Calibration](figures/A03_measurement_calibration.png)

## Does Stage B position need to vary across base tasks?

The symmetric model is η=u_i−u_j+z(β_base(i)+β_base(j))/2. It assigns a cross-base comparison to both option-specific position effects rather than arbitrarily choosing one base. Same-base comparisons reduce to that base'sβ. A partial-pooling model adds a mean plus sum-zero deviations with a separately tuned deviation penalty.

| Base | Base-specific β atα=1 | Conditional Wald interval |
| --- | --- | --- |
| B01 | -0.0754 | [-0.1789, 0.028] |
| B02 | -0.1957 | [-0.2999, -0.0915] |
| B03 | -0.0103 | [-0.1183, 0.0977] |
| B04 | -0.1091 | [-0.2108, -0.0073] |
| B05 | +0.1757 | [0.0723, 0.2791] |
| B06 | -0.2844 | [-0.3813, -0.1875] |

Opposing signs are present in this diagnostic,B05 versus B06 in particular. However,the independently chosen primary procedure remains no-position under the frozen complexity rule. These diagnostic intervals condition on the penalized model; they are not selection-adjusted evidence that every base needs a separate effect. Raw D order shares are reported separately and do not select the primary B order model. No global coefficient was retrospectively corrected using reserved composition answers.

![Order](figures/A04_position_effects.png)

## Main R1 prediction ladder: unseen compositions

All rows below use the same3,726 reserved logical comparisons,7,452 oriented cells and74,511 valid replies. Within a measurement bank,known B reference nodes use the same measured values. No D training labels fit the measurement-only composition models. Absolute utility origins are gauge conventions; log loss evaluates probabilities,not rank error.

| Model | Log loss | Brier | Response accuracy | Simulation percentile range for loss |
| --- | --- | --- | --- | --- |
| Original addition | 0.693534 | 0.168618 | 78.70% | [0.639376, 0.753838] |
| Original + independent sensitivity | 0.466880 | 0.148692 | 78.59% | [0.440728, 0.494391] |
| Original OLS outcome transfer | 0.528471 | 0.144092 | 81.40% | [0.492412, 0.572561] |
| Revised addition | 0.454602 | 0.143109 | 80.10% | [0.427819, 0.486329] |
| Revised + independent sensitivity | 0.481595 | 0.146563 | 80.10% | [0.454917, 0.527763] |
| Pooled B increments | 0.428765 | 0.135528 | 80.86% | [0.401083, 0.448776] |
| Partially pooled B increments | 0.420334 | 0.133872 | 80.87% | [0.39533, 0.441984] |
| Revised GLS outcome transfer | 0.421785 | 0.137293 | 79.96% | [0.398422, 0.439668] |
| A + pooled B | 0.406605 | 0.130578 | 81.43% | [0.387649, 0.430216] |
| A + base-specific B deviations | 0.406451 | 0.130479 | 81.45% | [0.387316, 0.430112] |
| Revised weakened sum | 0.452139 | 0.147401 | 79.20% | [0.43431, 0.485297] |
| Revised mean | 0.500264 | 0.167284 | 75.11% | [0.476437, 0.52597] |

The actual model definitions are in [METHODS_IMPLEMENTED.md](METHODS_IMPLEMENTED.md). Pooled B means singleton-minus-base increments,not absolute singleton utilities. Partially pooled B and A+B are **post-estimation GLS approximations** using the fold's measurement covariance,not a fully joint hierarchical BT fit. A+base-specific B deviations concerns dependence on the **base activity**; it is distinct from dependence on accompanying consequences.

The primary paired loss gains are−.238932 for revised versus original addition,−.226654 for original+λ versus original,−.025837 for pooling beyond revised addition,and−.022160 for A+pool beyond pooled B. Shared-endpoint/measurement simulations give negative bands for all four; the approximate centered bootstrap tests reach the finite1/1001 resolution and remain negative after the planned Holm4 correction. They are conditional sensitivity analyses,not exact task-population p-values. The original reference parameters are frozen;new uncertainty is propagated through200 joint A/B/D graph refits,then crossed with1,000 shared-endpoint multiplier draws. Separate endpoint-only and measurement-only results are retained. Some penalized-bootstrap distributions are biased relative to the actual-data estimate; do not call their percentiles validated95%coverage intervals.

![Prediction ladder](figures/A05_prediction_ladder.png)

### Replication targets and why methods matter

| Collaborator target | Independent reconstruction | Assessment |
| --- | --- | --- |
| B-only regularization improves addition | .693534 → 0.454602 | Supported in this reconstruction |
| 70–75% transfer/addition gap closure | 71.02% using original OLS map on both banks | Method-matched approximate replication |
| Pooled B≈.401 | .428765 in main revised/known-reference ladder;.403185 under original-scale calibrated all-node pooling | Endpoint/measurement assumptions differ;not exact replication |
| A inclusion≈.394 | .406605 main A+pool;.401285 original all-node A+pool | Qualitative gain;target not exactly recovered |
| Mixed-valence pair≈−.74 | Archived−.751528;revised−.185773 | Close original reconstruction;magnitude changes after measurement revision |
| Same-sign pairs more extreme | Positive-positive positive;negative-negative negative point effects | Directional pattern;negative original uncertainty is weaker |
| Extra triples may follow pair-shortfall structure | Archivedmean.508109;revised.155318;models without explicit triples can produce extras | Possible account,not uniquely identified mechanism |
| Opposing base order effects | B05 positive/B06 negative in diagnostic model | Present;primary complexity selection still chooses no-position |

The collaborator’s implementation was not supplied or found in the scoped source search. These are explicit independent reconstructions,not claims of exact code replication. The OLS sensitivity uses the original affine formula and gives new intercept-0.12084080969057708,slope0.35817588810312867,loss0.406765. The planned GLS map instead gives loss0.421785 and matched-gap closure80.12%. This isolates an important map-weighting difference. See the entire20-variant endpoint/calibration sensitivity table in `results/R1_COLLABORATOR_RECONSTRUCTIONS.json`;do not select a favorable endpoint policy after seeing its score.

## New base contexts and D-trained accounts

R2 excludes all72 singleton nodes for a held activity and every incident B comparison **before** refitting measurement,order,calibration/shared effects and the A→B map. Its baseline is available. Five other base activities supply pooled values;unseen-base deviations default to the population mean. All six held-base results and endpoint-conditional intervals are preserved. These are different from the historical “leave-base” D folds,where independent B constituent measurements remain available.

R3 predicts reserved pairs among D-trained task nodes. R4 uses the95 purged D partitions,with both endpoints of a fitting edge restricted to allowed training nodes. All related test views are retained:archived eligible comparisons and the more precise unseen-composed-endpoint view. No full-D utility labels are used to train a purged-fold readout. Fourteen-style Study2 folds are irrelevant here and were not used. The additional double→triple panel excludes every triple endpoint from D fitting and tuning.

| R3 direct count model | Reserved log loss |
| --- | --- |
| numeric | 0.452899 |
| additive | 0.463547 |
| nonlinear | 0.465277 |
| valence | 0.464431 |
| context | 0.487230 |
| context_base | 0.487257 |
| pair_only | 0.484534 |
| linear_main | 0.454353 |
| linear_semantic | 0.460925 |
| linear_semantic_raw | 0.461153 |
| linear_generated | 0.454893 |

The utility-target readout panel separately refits task utilities inside every outer/inner training fold,then trains matched numeric/semantic/kernel readouts. Its estimation objective differs from direct count likelihood,so cross-panel differences do not isolate computational form.

| R3 training-utility readout | Reserved log loss |
| --- | --- |
| kernel_raw | 0.419529 |
| kernel_numeric | 0.479796 |
| numeric_target | 0.486694 |
| semantic_target | 0.452394 |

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

| Empirical pair class | Original mean | Revised mean | Revised graph-draw percentiles |
| --- | --- | --- | --- |
| positive_positive | 0.598042739265167 | 1.198259490277081 | [1.2502236214855946, 1.4989452596159711] |
| negative_negative | -0.24104152794447353 | -0.7768999652149533 | [-1.0417887484679471, -0.8529009874116172] |
| mixed | -0.7515278788079636 | -0.1857725895106594 | [-0.22831684669562932, -0.04584052068541901] |
| near_zero | None | -1.0656836197613544 | [-1.7206932837175966, 1.6977423092348978] |

Empirical signs refer to singleton-minus-matched-base values,with±.05 near-zero guard. Pair classifications are recomputed inside each joint graph draw;nominal labels remain a [separate sensitivity](NOMINAL_VALENCE_SENSITIVITY.md). 461 free composed nodes lack two-way win/loss paths to finite B anchors in the directed diagnostic. Their finite regularized estimates do not establish finite unpenalized cardinal utility. Saturation,curvature and the.001/.01/.1/1 envelope are retained;prior-sensitive magnitudes are not treated as precise effects.

The mean extra triple is.508109 originally and.155318 after revision. Pure pair prediction has an exactly zero extra-triple contract,verified on all1,944 actual triple families. The original controlled-pair implementation includes count/length nuisance terms and can have nonzero extra triples;it is retained and labeled **pair terms plus controls**,not misrepresented as the pure null. A separate pure implementation was tested before fitting. More generally,known-node overrides can make a composition-scoring readout differ from a single structural function applied to every subset. Do not infer a distinct higher-order mechanism from a positive extra-term average.

There are9,396 unique contextual marginal comparisons. 132 revised cases support opposite directions under both marginal percentile checks and the sign-stability criterion;91 are candidates under both original/revised measurements. **Zero pass the declared local BH-FDR rule.** At200 draws,the smallest bidirectional empirical p-value is2/201≈.00995,too coarse for many isolated discoveries among9,396 tests. That is a resolution limitation,not evidence that context effects are absent. These are candidate intervals,not confirmed intrinsic-value reversals. Signed group effects and all cases are preserved;mean absolute changes are explicitly noise-sensitive descriptions.

Repeated penalized refitting shifts some draw means:for example the revised positive-positive pointmean1.1983 lies below its percentile range1.2502–1.4989. That bias was flagged rather than repaired posthoc by choosing another interval convention. Graph-draw ranges show conditional estimator variation;their nominal coverage is unvalidated.

![Valence interactions](figures/A10_pair_valence.png)
![Extra triples](figures/A11_extra_triples.png)
![Context example](figures/A12_context_marginals.png)

## Verification and review limitations

The original39model/40score bank reproduced first. Independent stored-parameter replay reconstructs the new objectives,features,predictions and scores from code/data,with tolerances and maximum errors in `evidence/INDEPENDENT_VERIFY.json`. A clean replay using the **recorded** warm-start path,count coalescing and preserved solver version exactly reproduces the representative measurement and semantic results. A distinct cold-start/alternative-numerical-path invariance probe fails its strict1e−5 probability threshold;the failed gate remains. The alternate semantic path differs by at most5.88e−5 in predicted probability;the cold B fit differs by2.03e−5,both above the1e−5 gate. The semantic score difference is about2.22e−6nats;no original score was rewritten. See the exact comparison records and [DISCREPANCIES.md](DISCREPANCIES.md).

The dedicated full-covariance GLS fit on9,396 marginal targets was **not executed**. Its200-draw empirical covariance has rank199,against at least3,726 identifiable conditional task directions. A1e−8 floor would manufacture precision in unsampled directions. Researcher review must choose an analytic graph-covariance approach,a statistical covariance model or a revised simulation/target protocol before this panel runs. This does not invalidate the direct count-likelihood context models or the descriptive paired marginal contrasts.

The checkpoint2 source proposal includes73A anchors and **all4,164 B/D task anchors**,with200matched source draws and both OLS/GLS maps. Stage2's historical new-B calibration fixed4,164 source task values,not just438 B nodes,so revising only the latter would be incoherent. No new Stage2 outcomes,neutrals,decline,choice sensitivities or640-menu predictions have been refit. All such work waits for checkpoint2 approval.
