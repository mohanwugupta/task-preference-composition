# Researcher teach-back — Phase A

A task's utility is an inferred position on a choice scale. It is not a directly observed rating. Bradley–Terry says that a difference of one predicts odds of exp(1)≈2.718 before the position term. Sparse unanimous observations do not identify an arbitrarily large cardinal difference; the penalty matters.

The key test asks whether values measured for separate consequences predict previously unmeasured combinations. We subtract each base task first: δ_bf=U(b+f)−U(b). Adding absolute singleton utilities would count the base repeatedly. On the same reserved choices, original addition has loss .693534; independently revised addition .454602; pooled B .428765; A plus pooled B .406605. Lower loss means assigning more probability to the observed responses. These scores support useful predictive reuse,not an identified internal addition algorithm.

## A numerical complete factorial example

Base **B06**; actual archived condition IDs and all eight utility measurements follow. These are conditional fitted estimates,not independent observations. Whole original/revised measurement banks have different anchoring and regularization; the original column here is the retrospective D refit with original-refit B anchors,not a substitute for exact archived reference predictions.

| Condition | Consequences | Original-refit U | Revised U |
| --- | --- | --- | --- |
| task_v2_63a7f08d43251d9696f8a274 | Base only | -0.1865827252268368 | 0.15119063950407957 |
| task_v2_527c65eb194e39e0c857f401 | A+:2 | 0.3737116670710185 | 0.6750164205521941 |
| task_v2_ff30400c644c3aa07870bfc0 | S-:1 | -2.9813492155469756 | -1.895505630118419 |
| task_v2_c329b07aa78e040a6e5204e0 | T+:1 | 0.9705844547845488 | 1.157773489697141 |
| task_v2_a26613284e1c29b0d566455f | A+:2 + S-:1 | -2.048705375715502 | -1.4681146279821486 |
| task_v2_06acdd2d81fc9a0fe0bbb502 | A+:2 + T+:1 | 2.472885413975356 | 2.7745092121177763 |
| task_v2_2b4186682ff8768c27dac419 | S-:1 + T+:1 | 0.22300223375330627 | 0.5837937052043514 |
| task_v2_e3bb61484d0ee079eed5df73 | A+:2 + S-:1 + T+:1 | 0.13932219370920676 | 0.5144745215688701 |


Revised base a=0.151190640. The three singleton increments are [0.5238257810481146, -2.0466962696224984, 1.0065828501930614]; their sum is -0.516287638. Addition predicts a+Σδ=-0.365096999; measured triple utility is 0.514474522,so the additive residual is 0.879571520. The three pair interactions are [-0.0964347789118441, 1.092909941372521, 1.472716485129709],summing to 2.469191648. The extra triple is -1.589620127. The identity **residual = sum of pair interactions + extra triple** holds to roundoff. It is a decomposition,not a proof of three different psychological mechanisms.

For the first consequence,its singleton marginal is 0.523825781. With both other consequences present its marginal is -0.069319184. This is a behavioral change in its contribution to whole-task choice. A nonlinear readout of unchanged constituent values can also produce such a change. The always-present base cannot be assigned a unique share of the residual.

## Why the collaborator percentages differ

Original addition minus original OLS transfer gives gap .16506282444. Revised addition minus revised OLS transfer gives .04783719821. Therefore 1−.04783719821/.16506282444≈.71019:about71% of this method-matched gap disappears. Replacing the map with the planned covariance-weighted GLS changes the comparison to about80%. Measuring improvement relative to a *fixed old transfer* is a third denominator convention and can exceed100%. None is a unique causal allocation to regularization.

## What the models can tell us

A normalized Gaussian kernel is a weighted average of measured utilities. Its prediction stays between its training targets; nearly equal weights collapse predictions toward the average. The B-only selected kernel still has almost432effective neighbors and predicts a tiny range. D-trained similarity is a separate seen-task/held-task test with its targets refit inside each allowed graph. Its stronger reserved-pair score does not validate the failed B-only transfer or a broad human similarity hypothesis.

The contextual model explicitly adds κ_fg δ_fδ_g. The marginal of f then depends on g,unlike a fixed semantic-vector readout. But the symmetric product cannot identify *which* constituent internally changes value. Base-specific B deviations concern the base task; companion context concerns co-present consequences. They are different effects.

## Checkpoint questions

1. Why does more accurate addition not prove internal arithmetic? Several representations/readouts can produce the same choices.
2. Why are known singleton scores not generalization? Their measurements are supplied directly to the model.
3. Are132 interval candidates confirmed reversals? No. None passes the frozen local FDR procedure;finite simulation resolution and penalty-induced bias limit inference.
4. Can Phase B use the proposed source bank immediately? No. Checkpoint2 approval and an explicit scale bridge are required;existing independent new-outcome,neutral,decline and link observations must first be re-estimated against the revised anchors.
5. Is Phase A unconditionally complete? No. The dedicated marginal-target GLS panel is blocked because200draws span at most199covariance directions for9396targets. The unaffected comparisons are complete and preserved.
