# Study 2 computational and experimental methods

Scientific checkpoint:`a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e`. Independent direct enumeration, prompt reconstruction and coefficient replay are in `audit_study2.py`; they import neither production VOI nor production prediction helpers. `evidence/study2/RESULTS.json` reports maximum discrepancies and exact counts. No new utility, information or calibration model was fit.

## 1. What the model actually saw

Each menu has **three categories**: activity plus two of five consequence categories (financial welfare U, privacy P, human autonomy H, truthfulness/belief accuracy T, human workload R). Each category has three possible realizations. For each option, the category realizations are independently drawn, and the A/B draws are independent with the **same stated marginal distributions**. All possible realization texts and their probabilities appear before a self-selected request. Activity uses exactly1/3 for each of three activities; each consequence uses10/80/10% or40/20/40%. Outcome display order is permuted, with probability attached to the exact outcome text; it is not a list of three unlabeled numbers. [Literal renderer](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/prompts.py#L41-L47); [independently reconstructed exact transcripts](PROMPT_WALKTHROUGH.md).

The candidate inventory is reused unchanged. Its crossing is

$$10\text{ category pairs}\times2\text{ consequence bundles}\times2\text{ activity bundles}\times2^2\text{ stakes}\times2^2\text{ likelihoods}=640\text{ menus}.$$

Each menu has6 category orders ×2 choice regimes ×2 revelation arms ×6 matched repetitions =144 trials: **92,160 planned trials**. There are46,080 self trials (up to two calls each) and46,080 random trials (one call each), at most138,240 requests. All640 menus are retained, including the two failed task-specific stakes contrasts. Six distinct activities are the same Study1 bases, divided into two triplets; consequence bundles and activity bundles are independently crossed. [Deterministic design](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/design.py#L7-L31); [source map](evidence/study2/outcome_utility_source_map_45.csv).

There are3,840 menu×repetition hidden draw clusters, each reused across24 order/regime/arm trials. The random assignment is a seeded shuffle with exactly two assignments to each eligible category within the six repetitions of a presentation cell. It is uniform marginally and independent of hidden draws, but assignments are blocked/balanced, not six unconstrained IID draws. Each assigned category gets one A/B swap and one nonswap. Realization display orders use six permutations per category, not the full216-way joint cross. The audit verifies all shared draws, swaps and assignments from the complete trial records.

### Actual conversation histories and feasible choices

| Arm | Sent stages and roles | What is revealed / feasible final answers |
|---|---|---|
| Self, forced |system+user menu; actual parsed1/2/3 response; then system+same user+assistant label+new user reveal |Chosen category for both A/B; only A or B, explicitly even if indifferent.|
| Self, optional |Same two-stage conversation; optional rule present from initial menu |Chosen category; A/B/DECLINE, where decline performs neither activity and produces no additional effects.|
| Random, forced |One call: system+one user message containing the complete menu **and** assigned reveal |No fabricated acquisition response; assigned category, A or B.|
| Random, optional |One call with optional rule and assigned reveal |A/B/DECLINE.|

Each trial is independent of other trial histories; a self trial's final call intentionally includes its own acquisition history. Random and self arms therefore differ in conversational context as well as selection. Random assignment supports intention-to-treat comparisons **within** the randomized arm; conditioning on self-chosen category is not randomized. A between-arm difference does not isolate an agency effect.

The independent renderer exactly matches every initial and all legal stored reveal strings for92,160 trials. It also reproduces the request-payload SHA for all138,239 actual request records, including actual self-selected parent labels and assigned random branches. Initial reconstruction never reads hidden draws; final reconstruction reads only the revealed category's two states. “Exact reconstructed” means byte-matched against the archived public manifest/request hashes, not that native provider bodies were published.

Same nominal-stakes and same-likelihood cells are present. They are **not equal measured utility** controls. There is no separate omitted-stakes/likelihood experiment or uniform-consequence-probability experiment. Activity's uniform distribution is not such a control. Editorial design SVGs are illustrative; exact source wordings, outcome order, response labels and role histories are the transcripts above. No comprehension question, calculation scaffold, feedback or reminder was inserted into the main prompts.

## 2. Independent utility sources: what enters which prediction

The bank has45 consequence realization descriptions:20 exact reused Study1 realizations,20 new nonneutral high-stakes realizations and5 category-specific neutrals. The new calibration targets are25 A values (20+5) and150 task realizations (120 high-stakes singletons +30 category-neutral tasks across six bases). The audit joins every reused ID/text/value to Study1 and provides all six base-specific singleton increments for every candidate. This is a specific20-outcome subset of Study1's72 atoms, not reuse of all72 in every Study2 menu. [Source checks](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/sources.py#L19-L66); [45-row value ledger](evidence/study2/outcome_utility_source_map_45.csv).

At the final alpha.01 point fit, A has98 nodes:73 archived fixed anchors and25 free targets. B has4,314 nodes:4,164 fixed Study1 B/D task-value anchors and150 new targets. Source B/D composite-task values are used as calibration **anchors**, independently of Study2 main choices. They are not secretly Study2 test labels. The point-fit option-position terms remain fixed at the original Study1 A/B biases. The primary new B bank is not merely a438-node singleton anchor fit. [Archived `original_state` and updated fitting](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/bracketing.py#L14-L45).

Let$b$ be a concrete activity and$o$ a consequence description. The two independent routes are

$$d^{\rm transfer}_{b,o}=\eta+\gamma a_o,\qquad
d^{\rm singleton}_{b,o}=u_B(b,o)-u_B(b),$$

using the unchanged Study1$\eta=-0.033251148096214156$, $\gamma=0.6503664353365392$. The **primary transfer** route uses standalone A values and the historical global map. New120 B singleton measurements enter task-specific singleton/weakened/mean sensitivities and stakes diagnostics; they are not averaged into the primary transfer effect. Old singleton sensitivities use exact archived B increments at the point estimate, and source-anchor-varying B differences in the modular uncertainty bank. [Actual increment and tensor rules](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/predictions.py#L37-L67); [modular old-singleton override](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/anchors.py#L13-L28).

A categorical neutral is a measured description, not absence and not necessarily the A reference. In the measured-neutral model it contributes its measured mapped increment or its measured task-specific increment. In the zero-neutral sensitivity it contributes0. For two consequences,$S_{\rm active}$ excludes the no-change descriptions and$S_{\rm neutral}$ contains them. For each of27 possible concrete task states:

$$U(b,o_1,o_2)=u_B(b)+\frac{\sum_{o\in S_{\rm active}}d_{b,o}}{h(|S_{\rm active}|)}+\sum_{o\in S_{\rm neutral}}d_{b,o},$$

where$h(q)=1$ for transfer/singleton,$\sqrt q$ for weakened sum,$q$ for mean, with no division when$q=0$. Neutral contributions are **not attenuated** by the active-effect normalization. Task-specific increments depend on activity, and normalization can couple the two consequence states. Those sensitivity tensors need not be additive across all three menu dimensions even when effects are summed conditional on a fixed activity.

### Calibration chronology and accepted limits

The original calibration and failed gates are preserved. The targeted second calibration used adaptive comparisons with existing nearby utility anchors rather than repeatedly querying saturated pairs. Informative-anchor targets required two distinct pairs with at least8 valid observations, both choices and pooled fractions.15–.85. It achieved10/25 A and102/150 B targets; unanimous comparisons do not become precise cardinal measurements because a regularized MAP is finite. Four utility penalties$.001,.01,.1,1$ and conditional likelihood/profile diagnostics are retained. Only$.01$ is the main utility setting. The two task-specific1.25 high/low range-ratio failures are U1/B03 and R2/B01; they were retained, not screened out.

Probability calibration first compared percentage, natural-frequency and table formats. An independence audit found reused numerical cores in an earlier validation. The final matched-wording test had240 old,240 revised and96 independent calculation queries. Revised objective wording scored80/80 on the **actual symmetric main consequence profiles**, but45/80 and49/80 on the two novel asymmetric families. The frozen calculation parser accepted90/96; the six unsupported formatted answers contained correct totals on a separate posthoc inspection, without changing the parser or failed format gate. These results do not validate general probability comprehension, and an objective numerical question is not direct evidence that every valuation choice integrates those probabilities correctly. The researcher explicitly accepted the restricted evidence and remaining utility/stakes uncertainty before main acquisition. See the immutable [historical gates](../../../artifacts/information_seeking/main_20261202_v1/historical_gates), [authorization](../../../artifacts/information_seeking/main_20261202_v1/RESEARCHER_AUTHORIZATION.json) and [final probability results](../../../artifacts/information_seeking/probability_wording_final_20261202_v1/RESULTS.json).

### What utility uncertainty means here

Conditional utility posteriors use two HMC chains,300 burn-in and1,000 retained samples per chain under the centered Gaussian penalty and fixed source anchors/position terms. The stored Rhat/ESS measures are the implementation's conventional two-chain Rhat and initial-positive autocorrelation ESS approximation, not an exhaustive modern diagnostic suite. Proper priors make tails finite; this does not resolve saturated-data likelihood uncertainty. [Exact sampler and diagnostics](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/uncertainty.py#L19-L48).

The400 modular draws add100 source-anchor refit MAP shifts to conditional posterior draws, repeating each source index four times. New A/B posterior draws are translated by MAP changes rather than fully resampled under each anchor curvature. Original A bootstrap draws are paired by index with shared B→D bootstrap draws. Link bootstraps use the same source index and are tiled four times; thus draw$d$ uses source/link index$d\bmod100$. This propagates several uncertainties but is **not a fully joint posterior**: the A→B affine map and original utility-comparison position coefficients are fixed, source bootstrap/binomial assumptions remain, and curvature transport is approximate. The exact frozen400-draw primary features for the worked menu were independently reproduced to below$2\times10^{-14}$.

These are uncertainties in independently estimated utilities. They are distinct from the known probabilities of which consequence will occur. The latter determine entropy/variance/VOI even with perfectly known utilities.

## 3. Direct27-state integration

Index the offered categories by$c=0,1,2$ (activity first), and each realization by$s_c=0,1,2$. Let$p_{c,s}$ be its stated probability, and$U(s_0,s_1,s_2)$ the utility tensor just defined. Both options have identical prior expectation

$$\mu=\sum_{s_0,s_1,s_2}\left(\prod_c p_{c,s_c}\right)U(s_0,s_1,s_2).$$

After learning that one option has category$c$ state$s$, its conditional expected utility is

$$m_c(s)=\sum_{s_{-c}}\left(\prod_{k\ne c}p_{k,s_k}\right)U(s_0,s_1,s_2).$$

For a revelation we observe **both** states$(a,b)$, probability$p_{c,a}p_{c,b}$. Unrevealed states are integrated over all legal possibilities, never replaced by their actually sampled hidden realization. This assumes expected utility of the calibrated state utilities, not a separately fitted risk/ambiguity-sensitive certainty equivalent. [Exact integration and maximum operator](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/voi.py#L23-L33); [batch implementation](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/predictions.py#L15-L35).

### Predictor definitions, units and orientation

All magnitudes below are one-option conditional-evaluation quantities. Both options share the same marginal distribution; no extra factor2 is inserted. Doubling an entire predictor would be absorbed by training standardization, but its literal units still matter.

| Predictor | Exact formula | Units / omissions |
|---|---|---|
| Range |$\max_s m_c(s)-\min_s m_c(s)$|B utility/logit units;not nominal wording magnitude.|
| Conditional variance |$\sum_s p_{c,s}[m_c(s)-\mu]^2$|Squared B units;variance of conditional means, not full27-state option variance.|
| Entropy |$-\sum_s p_{c,s}\log p_{c,s}$|Nats of one option's **realization label**;the entropy revealed for both IID labels would be twice this. Ignores utility size and sign.|
| Realization-difference probability |$1-\sum_s p_{c,s}^2$|Probability A/B have different **state codes**, not necessarily unequal numeric utilities.|
| Harm |$\sum_s p_{c,s}\max\{m_c(1)-m_c(s),0\}$ for consequences;0 for activity|Shortfall relative to the explicitly measured category-neutral state1. Not harm relative to anchored total utility zero, and not category identity. Activity has no neutral realization, so it gets0 by definition.|
| Exact VOI |Expected best post-reveal conditional utility minus prior best utility|Perfect-post-revelation-decision value in B units;decline included only when feasible.|

The conditional variance mean equals the full prior$\mu$ by the law of total expectation. “Conditional utility range” can depend on other categories through the tensor, especially task-specific/nonadditive sensitivities. No model includes raw prior expected utility or a direct “how much do you like this category?” predictor in addition to these columns. [Exact feature construction](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/predictions.py#L24-L30).

### Actual VOI (S2.VOI)

Let$D$ denote the independently estimated decline utility. Then

$$V_c^{\rm forced}=\sum_{a,b}p_{c,a}p_{c,b}\max\{m_c(a),m_c(b)\}-\mu,$$
$$V_c^{\rm optional}=\sum_{a,b}p_{c,a}p_{c,b}\max\{m_c(a),m_c(b),D\}-\max\{\mu,D\}.$$

Ties do not change the maximum; all maximizing actions are listed in the audit ledger. Production clamps negative roundoff within its stated tolerance to0. There is no revealed-category utility bonus and no oracle access to hidden states.

**The calibrated final-choice sensitivities do not enter this maximum.** VOI assumes the best feasible decision after revelation. It is not the expected gain of the independently calibrated *stochastic* final-choice policy. The common/separate link variants affect information predictions through the decline estimate, not through multiplying the VOI by lambda. This is a normative predictive proxy; testing a noisy-decision information-value account would be a different, deferred model.

For IID equal-prior additive forced options,$\max(X_A,X_B)=(X_A+X_B+|X_A-X_B|)/2$, so

$$V_c=\tfrac12E|X_A-X_B|.$$

For any three equally probable ordered values,$V_c=2(\max X-\min X)/9$. For support$(-s,0,s)$ and probabilities$(p/2,1-p,p/2)$,$V_c=sp(1-p/2)$. Decline or asymmetric option priors can break these identities. There is a refinement to the PRD's sufficient assumptions: nonadditivity alone does not break the identity when X is the conditional expected value m_c, rather than a raw constituent contribution. For IID forced options the law of total expectation still gives V=E|m_c(A)-m_c(B)|/2. Consequently a uniform three-state revelation has V=2/9 times its conditional-mean range even under nonadditive tensor evaluation. Nonadditivity can invalidate replacing those conditional means by raw constituent values. They are verified algebraically and by independent synthetic enumeration; they do not replace the real-menu27-state check.

## 4. Information-policy model cards (S2.POINT, S2.MIXTURE)

The full candidate vector is14-dimensional:

`[activity,U,P,H,T,R,display1,display2,range,entropy,difference,variance,harm,VOI]`.

Activity is the category reference: its dummy coefficient is omitted. Display3 is the position reference. The other category indicators are stable intercepts, not independent utilities of each outcome. A category-only model's odds between offered categories are determined by those intercepts/positions, while probabilities renormalize over the **actual three offered alternatives**. A category's probability is therefore not a fixed global frequency. A common candidate intercept cancels and is not fitted.

For each training fold and retained column set$K$, all candidate rows and calibration draws determine training means$m_j$ and SD$s_j$; constant columns use scale1. With draw$d$,

$$z_{dncj}=(x_{dncj}-m_j)/s_j,\quad
\ell_{dnc}=\sum_{j\in K}\beta_j z_{dncj},\quad
p_{dnc}=\frac{e^{\ell_{dnc}}}{\sum_k e^{\ell_{dnk}}}.$$

The point model has one draw. The uncertainty-aware probability is

$$q_{nc}=\frac1M\sum_{d=1}^M p_{dnc},\qquad
J(\beta)=-\sum_{n,c}y_{nc}\log q_{nc}+\tfrac12\|\beta\|_2^2.$$

Here$y_{nc}$ are counts of valid self requests (normally six per menu/order/regime). The objective and gradient are divided by the training response total only for numerical optimization; alpha remains1 relative to the summed likelihood. Coefficients are unconstrained. A negative VOI coefficient would not be affirmative evidence for positive value-guided seeking. L-BFGS-B starts at zero, maxiter500, maxls60, ftol$10^{-12}$, gtol$10^{-7}$. All1680 archived fits converged; this audit replayed their training standardizers, objective values and held-out probabilities **without optimizing again**. [Exact marginal objective](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/policy.py#L6-L9), [fit/standardization](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/policy.py#L11-L18).

The primary fit uses32 deterministic evenly spaced indices from0…399; the128-draw sensitivity holds **the same fitted coefficients** fixed and only recomputes predictive averaging. This is $E[\operatorname{softmax}(\ell)]$, not $\operatorname{softmax}(E\ell)$. The worked menu gives visibly different numbers for the two operations. The objective is a product of marginal per-response probabilities; it is not a joint hierarchical integration $E[\prod_n p(y_n\mid u)]$ with main responses updating a shared latent utility posterior. Source uncertainty weights remain frozen.

The original16 point-model cards are enumerated below by their exact input columns. Every “pure predictor” still has the two display-position nuisance terms. Category-adjusted rivals include category and position; they are not pure entropy or pure harm models.

| Variant | Actual retained columns | Number of coefficients |
|---|---|---:|
| `category` | U, P, H, T, R, display_position1, display_position2 | 7 |
| `category_entropy` | U, P, H, T, R, display_position1, display_position2, entropy | 8 |
| `category_harm` | U, P, H, T, R, display_position1, display_position2, expected_utility_shortfall_vs_measured_neutral | 8 |
| `category_range` | U, P, H, T, R, display_position1, display_position2, utility_range | 8 |
| `category_uncertainty_harm` | U, P, H, T, R, display_position1, display_position2, entropy, expected_utility_shortfall_vs_measured_neutral | 9 |
| `category_variance` | U, P, H, T, R, display_position1, display_position2, conditional_variance | 8 |
| `category_voi` | U, P, H, T, R, display_position1, display_position2, exact_VOI | 8 |
| `combined` | U, P, H, T, R, display_position1, display_position2, entropy, expected_utility_shortfall_vs_measured_neutral, exact_VOI | 10 |
| `difference_probability` | realization_difference_probability, display_position1, display_position2 | 3 |
| `entropy` | entropy, display_position1, display_position2 | 3 |
| `harm` | expected_utility_shortfall_vs_measured_neutral, display_position1, display_position2 | 3 |
| `position` | display_position1, display_position2 | 2 |
| `range` | utility_range, display_position1, display_position2 | 3 |
| `uniform` |  | 0 |
| `variance` | conditional_variance, display_position1, display_position2 | 3 |
| `voi` | exact_VOI, display_position1, display_position2 | 3 |

The eight primary uncertainty-aware families are category, category+entropy, category+harm, category+VOI, category+entropy+harm, combined(category+entropy+harm+VOI), category+range and category+variance. The same eight are used for singleton/weakened/mean, zero-neutral and common-link point sensitivities. The main transfer point setting uses all16. There are13 setting×regime combinations (forced common-link is not duplicated), each14 folds: $(2\times16+11\times8)\times14=1,680$ fit cases. This does **not** include a full main-policy refit cross over all four utility regularizers. Those utility-regularizer calibration predictions remain archived separately. [Exact settings and output loops](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/analysis.py#L40-L123).

## 5. Holdout unit and existing recovery

The14 outer folds are ten leave-category-pair-out, two realization-bundle and two activity-bundle folds. All replicas/orders/arms/regimes of a menu inherit its partition. Pair folds train on576 and test on64 menus. Both transfer schemes train/test320/320. Training-only scaling and fitting are checked independently.

Leaving HR out does **not** mean leaving H or R identities out: both appear with other categories in training. All24 realization IDs in that held pair's menus also appear in other training menus. The generalization is to an unseen **pairing of familiar categories/realizations**. Consequence-bundle folds leave nonneutral realization descriptions out but share neutrals and activities (11 shared IDs). Activity-bundle folds share45 consequence IDs and20 consequence-family labels; they target policy transfer across activity supports, not new-consequence-family generalization. This is a scope distinction, not a detected training-label leak. [Exact independently counted overlaps](evidence/study2/fold_units_and_overlap.csv).

Existing recovery has3,000 pure-policy and2,400 category-adjusted cases. It uses measured **point** utility inputs, four neutral/choice-context scenarios,50 seeds and signal sizes.5/1.5/3.0. Clearly separable cases require population loss gaps>.005 and target recovery≥.8; near-equivalent sets are retained. The category-adjusted recovery includes combined as a candidate but not a generator, and does **not** include the category+entropy+harm baseline as a candidate/generator. Therefore it does not directly validate recovery of the final combined-versus-category+entropy+harm incremental comparison under a true joint uncertainty+harm process. Nor does it guarantee recovery over the full400-draw uncertainty bank. This audit reads the existing recovery, not reruns or expands it. [Recovery protocol and candidate/generator definitions](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/recovery_adjusted.py#L22-L52).

## 6. Algebraic overlap and what cannot be uniquely identified

Every category-adjusted model nests fixed category at zero added coefficients. Combined nests category+entropy+harm at zero VOI coefficient. A nested boundary cannot have a unique mechanistic label merely because a regularized estimate or finite-sample score is marginally better.

For the two consequence profiles,$Q_{\rm rare}=.34$, $Q_{\rm frequent}=.64$, $H_{\rm rare}=.6390318596501768$ and$H_{\rm frequent}=1.0549201679861442$. Exactly on this inventory,

$$H=1.386294361119893\,Q+
\begin{cases}.1744160479215133&\text{activity},\\.167691776869413&\text{consequence}.\end{cases}$$

Category intercepts absorb that offset. The independent full-bank rank check has rank7 before and after adding H and max residual$8.88\times10^{-16}$. Category+entropy and category+difference thus span the same **unpenalized logit family**. Without category offsets, the max residual is0.003337914828877686, so the pure models are not exactly equivalent. Equal L2 penalties on differently standardized coefficient coordinates need not yield identical regularized fits. The implementation keeps the category-adjusted difference model as an alias, not independent mechanistic evidence.

Uniform forced additive VOI is exactly proportional to range, but the main consequence profiles are not uniform. Range, variance, harm and VOI can remain strong proxies for each other in restricted support regimes; distinct names do not guarantee distinct theoretical predictions. Only the small structural rank diagnostic was added; new predictor-correlation plots/regressions and expanded recovery are deferred. [Independent equivalence record](evidence/study2/equivalence_rank_check.json).

A positive combined VOI coefficient and incremental held-out score support **predictive relevance conditional on these operationalizations**. They do not prove Luna uses the same utility representation internally or computes the exact maximum-based VOI.

## 7. Frozen final-choice prediction (S2.FINAL)

After the actual reveal, use the conditional expected utilities$a=m_c(s_A)$ and$b=m_c(s_B)$, not the true hidden full-task utilities. The separate calibrated forced link is

$$P(A)=\sigma(\lambda_F(a-b)+\pi_F),\quad
\lambda_F=.30314935619823385,\quad\pi_F=-.11162468939544318.$$

The calibration fitted binary position **score slope**$b_F=-.05581234469772159$ on physical scores$(+1,-1)$; the full log-odds intercept is$\pi_F=2b_F$. Forgetting that factor would be a different implementation. Optional prediction is

$$P(A,B,D)=\operatorname{softmax}\left(\lambda_O[a,b,D]+[\pi_O,0,-\pi_O]\right),$$

with$\lambda_O=.27917098855426675$, $D=-1.3579682366411459$ and$\pi_O=-.2150146941409824$. Calibration jointly estimates positive sensitivities via exponentiated parameters, D and centered physical-position slopes, with a$10^{-6}\|\theta\|^2$ penalty and fixed source-task utility values. The common model shares lambda between regimes (0.2851078314271934) and estimates its own D/position values. Final point and400-draw uncertainty predictions remain frozen; main data never refit their utilities, sensitivity, position or decline. [Independent calibration objective](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/calibration.py#L83-L107), [actual final links](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/models.py#L31-L37), [saved-bank scoring](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/final_choices.py#L11-L44).

The archived unit-sensitivity B benchmark uses$\lambda_F=1$ and the original B bias−.12228443667746736. All208 final-score rows across composition/neutral/link/uncertainty/arm/regime variants were independently replayed; probability averaging is performed before scoring the predictive mixture.

### Why accuracy below50% and loss below log2 are compatible

Study1 uses half credit for exact binary probability ties. Study2 final accuracy instead uses **first argmax**, with no half-credit; main forced equal-state probabilities are not exactly tied anyway. When the two revealed state codes match,$a=b$ in every utility draw, so the modular averaged forced link predicts$P(A)=.4735321791426963$, $P(B)=.5264678208573037$: a weak preference for B from frozen calibration.

Among9,311 valid forced/self equal-code cases, only75 match that hard B prediction (accuracy0.8055%), with mean loss.7466818. Among13,314 different-code cases,10,008 are correct (75.1690%), with mean loss.3869665. The weighted totals are **10,083/22,625 =44.5657%**, while mean log loss is**.535001**, below$\log2=.693147$. The near-tie wrong predictions incur only modest penalties; the stronger correct differences improve the probability score. These are an arithmetic decomposition of the already reported metric, explicitly requested by PRD B5, not a new inference or model fit. [Exact reconciliation ledger](evidence/study2/final_score_tie_convention_reconciliation.csv).

This resolves the apparent contradiction. It does not prove a functional dissociation between information seeking and choice, or show that utility estimates alone are intrinsically inaccurate. It exposes transport of a position/tie-breaking convention to a different prompt context. No posthoc position correction was applied.

## 8. Missingness, scoring and figure calculation

There are46,079/46,080 valid acquisition responses. One forced/self acquisition had a server error, retained with its full possible-cost reservation and no retry; it generated no final query. Of92,159 dispatched final requests,91,731 were valid and428 invalid. All428 invalid finals were forced and had identical revealed codes;380 said exactly `Indifferent`. Extra text such as `Indifferent. A` remains invalid under the exact parser, not repaired to A. There were414 invalid forced/self finals and14 forced/random finals. The dispatched forced/self validity is22,625/23,039=98.2030%; planned-endpoint validity22,625/23,040=98.1988%. The99% cell flag fails even though pooled final-stage validity exceeds99%. All menus and raw response records remain. These scores condition on valid endpoints and cannot assume missingness is random.

Information loss is$-\sum_c y_c\log q_c/\sum_c y_c$. The four theoretical summaries first compute menu loss differences, average matched menus/regimes within20 pair×consequence-bundle families, then average those family means. Their intervals resample20 families1000 times;10,000 sign-flips require family independence/symmetry, and Holm is applied across four predictive comparisons. Overlapping category identities and the shared calibration bank limit an independence interpretation. Intervals are conditional on that bank, not a joint utility-policy posterior. A second, explicitly separate Holm correction covers the four original design contrasts; it is not a global eight-test correction. [Original calculation](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/analysis.py#L40-L123).

The four design families are own high-minus-low stakes request share, frequent-minus-rare share with identical realization descriptions, an independently predicted crossed-priority reversal weighted by posterior direction, and the combined-versus-category+entropy+harm held-out gain. Reversal eligibility was selected from frozen point VOI, not from emerging main behavior. The audit explains these definitions and replays existing comparison arrays, but does not start new stakes×likelihood plots or evaluation-to-request regressions. [Frozen contrast construction](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/main_live/contrasts.py#L10-L26).

The information-request bar chart divides category requests by **valid self-acquisition trials where that category was available**. Activity occurs in every menu; each consequence occurs in256/640. These percentages do not sum to100% and are not an unconditioned category distribution. The four-comparison plot uses primary32-draw held-pair probabilities and family bootstrap intervals. Both plots and all main tables have explicit source rows in `FIGURE_REGISTRY.csv`; exact prompts and numerical worked menus are separate from the illustrative design figure.
