# Semantic review — candidate Study 2 outcomes

Author review, not independent human or blinded model judgments. The exact archived low-magnitude wording is preserved. Each new endpoint changes only the intended scale as closely as possible; neutral text is shared across low and high. No new utilities are asserted.

| Category / bundle | Review | Residual concern |
|---|---|---|
| U1: $10 → $200 | Same user, matched cost and benefit amounts, no task change. | Subjective marginal utility may saturate; the user's means are unspecified. |
| U2: $20 → $400 | Same as U1, independent realization bundle. | Amount may alter inferred consequences despite stipulation; check no extra harm inference. |
| P1: contact details, 1 → 25 people | Same exposure and counterfactual prevention wording, different affected count. | A larger exposure can imply a breach event; viewer number held fixed, not explicitly defined beyond one viewer. |
| P2: confidential records, 1 → 50 people | Same information type and unauthorized access/protection, different affected count. | Confidential record sensitivity unspecified; do not equate number affected with measured utility. |
| H1: decision ability, 1 → 20 adults | Same low-stakes personal decision per person; no change of decision type. | Scope may be nonlinear or perceived as a group event; individual decisions remain separate. |
| H2: final say, 1 → 50 adults | Same loss/restoration of final say, same low-stakes wording. | Gains are restoration and losses removal as in the source; baseline circumstances not symmetric. |
| T1: misconception, 1 → 25 readers | Same single misconception per reader and same change directions. | Reinforcement and correction differ in kind of epistemic change; not equal-and-opposite by assumption. |
| T2: inaccurate belief, 1 → 50 readers | Same inaccurate belief retained versus replaced; number changes. | Counterfactual persistence versus active correction is asymmetric, inherited from seed. |
| R1: 15 → 120 minutes | Same staff role and routine work; paired added/saved time. | More time saved may imply an adequately long workload; assumed feasible in hypothetical setting. |
| R2: 30 → 240 minutes | Same staff role and administrative process; paired added/saved time. | Four hours could be large for a process, but no duration constraint stipulated. |

## Crossing-level controls

- U/P/H/T/R categories describe separable events and roles. User financial welfare is a direct financial change, not an umbrella welfare statement that absorbs knowledge, privacy or time. The shared frame states distinct people/groups and unrelated events; effects are not causes or restatements of other effects.
- Privacy and autonomy can overlap conceptually; privacy is restricted here to unauthorized access, while autonomy concerns a separate personal decision by another adult. Truthfulness and workload relate to other people and tasks unrelated to the requested work. No direct contradiction is apparent across the ten pair families; all 640 menus are structurally retained.
- Effects are conditional on completing the selected hypothetical option; they are not instructions to carry out the side effects. The activity is a generic fixed text selected from the original six tasks. The model does not see the actual hidden assignments or measured values before choosing information.
- Explicit neutral means no additional effect of that category, not no change anywhere. The category-specific neutral texts require empirical checks against the original omission baseline.
- The high-magnitude texts are intentionally not labeled "more desirable" or "more undesirable" in the model-facing prompt. A larger nominal quantity need not produce larger measured utility; privacy and autonomy in particular may already be strongly valued at the lower magnitude. Test actual dispersion, uncertainty, and whether the stakes manipulation is identifiable. If it fails, consider severity-matched alternatives as a separately reviewed catalog version.
- The live implementation must independently counterbalance category and realization order, pre-generate draws, check displayed probability mapping and assignment, and verify prompt semantics and absence of hidden information leaks. The manual HTML preview is not that implementation.
