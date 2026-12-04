# Researcher checkpoint 1

The PRD explicitly requires: **“Return the proposed estimands, model equations, regularization grids, split definitions and planned figures before executing new fits.”** This package stops at that point. All later results remain retrospective.

Please review the [full plan](ANALYSIS_PLAN.md), especially these decisions:

1. Count-summed BT penalty grid10⁻⁴ through10⁴, including original.01; B-only nested selection and a distinct out-of-fold positive choice-sensitivity calibration. The utility and sensitivity scales are not jointly free.
2. Symmetric base-specific order effect z(β_i+β_j)/2, with shared, no-position and partially pooled alternatives. Cross-base edges are never arbitrarily attributed to one activity.
3. Graph-aware validation with explicit training-only protected edges. Outer training minimum degree2, nested training minimum degree1, connected to the anchor. All879 logical edges have outer validation coverage; the current nested construction protects22–32 edges in each outer-training graph (about3–5%). These are assignment-protected, not individually mandatory bridges; global minimality has not been proved. all experimental conditions remain in the study inventory.
4. Separate R1–R4 novelty regimes, equal endpoint availability and grouped uncertainty. Stage B-only selection determines the proposed primary revised bank; D results do not choose the measurement penalty.
5. Explicit behavioral marginal estimands and supported sign reversals, restricted similarity/nonlinear/valence/context models, and matched D-trained comparators. Pair-context terms are not identifiable from A/B singleton data alone.
6. Phase A returns revised estimates, collaborator-target discrepancies and the proposed Study2 bank, then **stops again**. Phases B/C reconcile anchors, neutrals, decline, links and source/order uncertainty only after that approval.

The collaborator's implementation is not available in the material located. We can independently reconstruct the specified targets, but cannot honestly promise exact replication of losses≈.401/.394 or the70–75% gap closure. No hyperparameters are selected to match those targets.

No Phase A results exist yet. No paid API calls, new stimuli, primary-result edits or Study3 design are included. Approval of this checkpoint would authorize Phase A only, under this plan. Any methodological amendment is versioned before its affected fits.

An additional mathematical overlap to preserve: when neutral lies between endpoint values, intrinsic endpoint magnitude M and utility range R satisfy R=2M. Their fitted coefficients may use different coordinates, but they cannot be counted as distinct evaluative mechanisms in those subsets.
