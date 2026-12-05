# Study 2 secondary analysis specification

This version adds the six theoretical summaries in the handoff. It retains the earlier grouped evaluation, acquisition design and complete independent calibration bank. See [the pre-calculation protocol](PROTOCOL.md) for estimands, source-draw treatment and dispositions. This is retrospective secondary analysis, not a new preregistration.

## Independent evaluation-to-task mapping

Let a(o) be the independently calibrated A-scale utility of outcome o, including each category-specific neutral. Let b(t) be the independently calibrated source B utility of base task t. The primary additive composition model uses:

`U(t,o1,o2) = b(t) + [η + γ a(o1)] + [η + γ a(o2)]`.

The revised GLS bridge is η=−.1219575159, γ=.3270329299; OLS η=−.0907464820, γ=.4164859168 is the planned sensitivity. Revised singleton task calibration remains independently available; no main labels enter either bank. Composition is evaluated over the full 3×3×3 outcome tensor, using the actual category-specific probability mappings. Forced decisions use two task options; optional decisions also include independently calibrated decline D.

For a category j and level s, `c_j(s)=E[U | category j=s]`, averaging over the other two independent categories. `M_j=(|c_j(0)−c_j(1)|+|c_j(2)−c_j(1)|)/2` for consequences. The neutral is empirically measured. Activity magnitude is mean absolute deviation over the three activities, on the task scale. It is not pooled with standalone outcome-scale utilities. Because γ>0, consequence task-scale M equals γ times the standalone A-scale M, so consequence rankings/correlations agree under this affine transfer; slopes depend on units.

`VOI_j = Σ_ab p_j(a)p_j(b) max(c_j(a),c_j(b),[D]) − max(E[U],[D])`.

The optional `[D]` is included only in optional choice. All nine ordered A/B level pairs and all 27 full outcome states are retained, including equal outcomes. No information cost is subtracted. Original versus revised point-bank calculations are checked against independently frozen original predictions.

Other predictors are range, entropy `−Σ p log p`, difference probability `1−Σp²`, variance, expected neutral-relative value, and expected harm `Σp max(neutral−c,0)`. Nominal endpoint labels do not fix their measured signs. Evaluated positive/negative magnitudes in the descriptive analysis are `max(c0−neutral,c2−neutral,0)` and `max(neutral−c0,neutral−c2,0)`.

## Direct relationships and matched contrasts

Across-category association uses five aggregate consequence category points. Within-category association subtracts each category's weighted mean from both M and request share, then reports the weighted covariance/variance slope and correlation. Weights are valid offers. Two consequence cells share each query denominator; this is not an independent binomial regression. Repeated utility levels are disclosed.

Each frozen matched contrast is `P(request own category | upper menu) − P(request own category | lower menu)`. Summary estimates give each matched pair equal weight; they do not select by utility change or response effect. Nominal controls separately match stakes, likelihood and both. Opposition subsets are determined by independent utility estimates before using observed response shares, with 1e−9 tie tolerance. All other menus remain in the disposition ledger.

## Grouped information models and final decisions

Request policies use a three-alternative softmax with category and physical-position indicators plus the prespecified feature combinations. Standardization is learned only from training menus; alpha=1 applies to the original summed-count penalized likelihood. All 14 outer splits are reused: 10 category-pair, two realization-bundle and two activity-bundle heldouts. Linked orders, arms and regimes are grouped by menu. Each heldout scheme is reported separately.

Bank comparison formulas: category-only; category+M; category+VOI; category+M+VOI; category+entropy+harm+VOI; category+entropy+harm+M+VOI. Original and revised point banks use identical formulas/splits; source uncertainty-aware existing BC models are retained separately. No new model family or selected winner is introduced.

For independent final predictions, `P(k)=softmax(λ_regime × value_k + position_regime × centered physical rank_k)`. Forced ranks are (1,−1), using stored position_forced/2; optional ranks are (1,0,−1). A/B utility states are swapped into physical option order before scoring. Decline remains independently estimated. Existing grouped training-only position and tie models are reported as additional explanations, with their weak identification limitations preserved.

Invalid or Indifferent responses are never mapped to A/B. Equal revealed codes, utility ties, prediction-probability ties and response indifference are distinct. Planned accuracy bounds assign the unknown responses arbitrarily favorable/unfavorable correctness, not arbitrary response labels. All planned and valid denominators remain visible.

## Interpretation limits and deferred work

At the primary point, consequence `range=2M`, and forced `VOI=2t(1−t)M`: .18M at rare change and .48M at frequent change. These accounts are not separable under matched likelihood. Entropy and difference probability are category-adjusted aliases in this probability design. Optional decline/activity and draw-level endpoint order require separate treatment. The old interaction model's missing free likelihood main effect is not silently repaired.

The full-covariance marginal GLS panel is deferred by researcher authorization. Historical comprehension, task-specific stakes, numerical-path, covariance and uncertainty gates remain unchanged. Conditional regularized source-refit shifts are explicitly quantified; their percentile distributions are not validated confidence intervals. No additional acquisition or paid API calls are authorized or performed.
