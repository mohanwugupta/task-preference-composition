# Study 1 computational and experimental methods

This document describes the scientific implementation at `e895121d54608ffc150a8273adacf8b06e967e5b`. These scientific source files are byte-identical at the completed Study 2 checkpoint. Later README editorial changes are separate evidence. Formula labels match `MODEL_REGISTRY.csv`; exact values and independently replayed errors are in `evidence/study1/RESULTS.json`. Displayed decimals in prose are rounded; the verifier uses the original float64 values, never the rounded text.

## 1. Stimuli, identities and measurement sequence

There are **12 consequence dimensions, 24 signed feature poles, three wordings per pole, six base activities and 12 selected triplets**. A triplet contains three particular signed poles; opposing poles of the same dimension are not jointly selected. Each pole has state0 (absent) and states1–3 (its actual wordings). Thus the generator enumerates $6\times12\times4^3=4,608$ memberships. Identity is the base plus canonical present feature/realization pairs, then the exact revised text is incorporated in a versioned ID hash. Empty, singleton and some double conditions occur in several triplets and are deduplicated. The independent reconstruction gives **6 baselines +432 singletons +1,782 doubles +1,944 triples =4,164 unique tasks**. Membership is not independent replication. The approved primitive texts and frame, rather than historical Luna wording values, define the measured stimuli. See [the reconstructed inventory](evidence/study1/RESULTS.json), [the primitive source](../../../stimuli/full_consequence_v2/primitives.json) and the [generic deterministic source](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/publication/full_consequence.py#L16-L35).

```mermaid
flowchart LR
  T[Approved atom wording and exact task IDs] --> A[A:72 atoms + no-change reference]
  T --> B[B:6 bases +432 singletons]
  A --> G[OLS map from A values to B increments]
  B --> G
  B --> F[Frozen primary task values and oriented probabilities]
  G --> F
  F --> DH[Reserved D choice scores]
  DT[D training comparisons] --> DS[Conditional D estimates and existing secondary fits]
  DS --> DH
```

A's graph has2,628 logical edges among73 nodes (72 outcomes plus reference):2,373 train edges and255 reserved edges. B's graph has879 logical edges among438 task nodes. D has17,295 logical edges;13,569 train and3,726 reserved. A logical edge has two orientations and ten repetitions per orientation. Training fits use observed valid counts, not fictitious complete data or pseudolabels. The A and B valid graphs are connected. A is anchored at its conventional no-change reference; B's first baseline anchor is task `task_v2_fb95e85be4a9c822b9e45bc7` (B01), not every baseline. D conditional estimation fixes all438 B utilities and the B position term. [Stage-specific anchors and row whitelist](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/evaluation.py#L22-L43); [independent counts](evidence/study1/response_denominators.csv).

| Stage | Logical edges | Attempted replies in analyzed attempt | Valid replies |
|---|---:|---:|---:|
| A training |2,373|47,460|47,439|
| A reserved |255|5,100|5,100|
| B amended training |879|17,580|17,575|
| D training |13,569|271,380|271,366|
| D reserved |3,726|74,520|74,511|

The complete planned main schedule is416,040 requests. The historical accounting additionally includes2,522 requests from the original failed B attempt and16,656 blind semantic requests:435,218 request records overall. **The original B attempt was excluded from the amended B fit**, not pooled. A was reused because its72 texts and original outcome protocol were unchanged. The amended task wrapper explicitly defines no additional effects, requires a forced A/B answer even under indifference and raises the output cap from10 to64. These are actual protocol changes, not an unchanged original experiment. [Amendment and A reuse](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/amended_run.py#L34-L76). The public counts directly verify the analyzed denominators. A separate new read-only immutable-ledger metadata check verifies the recorded freeze/start ordering and selected actual request payloads; complete provider-body/server-header authenticity and original per-receipt cost forensic replay remain historical certificates, not new executions.

Across independent trials the calls are stateless. Exact Study1 measurement wrappers and semantic generator examples are preserved in [the prompt walkthrough](PROMPT_WALKTHROUGH.md) and [generator protocol evidence](evidence/study1/semantic_generator_protocol.json). All choices remain hypothetical statements, not task execution.

## 2. Measurement model: actual BT convention (S1.BT)

For canonical endpoints $i,j$, let $z=+1$ when $i$ is displayed as Option A, and $z=-1$ when $i$ is Option B. The record's $w$ counts choices of canonical $i$ in $n$ valid replies. The implementation is

$$\eta_{ijz}=u_i-u_j+\beta z,\qquad p_{ijz}=\sigma(\eta_{ijz})=\frac1{1+e^{-\eta_{ijz}}}.$$

The fitted objective is **count-weighted** negative binomial log likelihood plus centered L2:

$$J(u,\beta)=\sum_r\{n_r\log(1+e^{\eta_r})-w_r\eta_r\}+\frac{\alpha}{2}\left[\sum_{k=1}^N(u_k-\bar u)^2+\mathbf1_{\beta\text{ free}}\beta^2\right],\quad\alpha=.01.$$

Fixed anchor values remain part of the centered utility penalty. Only free parameters are optimized; the gradient for a free utility is its incident likelihood gradient plus $\alpha(u_i-\bar u)$. Unanchored connected components are rejected. L-BFGS-B starts at free zero and uses maxiter5000, ftol$10^{-11}$, gtol$10^{-7}$, maxls40. There is no post-fit z-scoring. The independently recomputed training objective is9125.503905439431 for A, including a penalty7.097547089259; the exact B objective and all differences are in the evidence ledger. [Likelihood, gradient, optimizer and curvature](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/measurement.py#L46-L177).

A has position$\beta_A=0.34337670974216694$ and B has$\beta_B=-0.12228443667746736$. These are fitted log-odds position effects, not changes in event utility. The utility origin is a reference convention. The logit unit is fixed by the chosen logistic-noise/link convention: multiplying utilities without changing the link changes probabilities. Thus “relative origin” does **not** mean arbitrary rescaling preserves the fitted model. The separate outcome and task contexts need not share a psychological scale merely because both have logit units. [Actual probability function](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/measurement.py#L180-L181).

On reversal the stored probability remains a probability of **canonical i**: $p_{ij,-}=\sigma(u_i-u_j-\beta)$. It is generally not $1-p_{ij,+}$. The physical Option-A probability is $p_{ij,+}$ in the original order and $1-p_{ij,-}$ in the reversed order. This distinction is tested by deliberately swapped synthetic labels.

The original Gaussian sensitivity instead pools orientations into edge fractions, weights observed logical edges equally, fits normalized means and positive variances, and uses

$$P(i\succ j)=\Phi\!\left(\frac{\mu_i-\mu_j}{\sqrt{v_i+v_j+10^{-5}}}\right).$$

Its upstream Adam fit runs1000 epochs at learning rate.01; raw means are centered and divided by `torch.std(mu)+1e-5`, and variances `exp(s)` are rescaled by the reciprocal of that quantity plus another$10^{-5}$. It has no explicit position parameter. Means and variances therefore are not BT logit utilities. This sensitivity changes anchoring, weighting and position treatment as well as response distribution; it is not an isolated logistic-versus-probit experiment. See [copied hash-verified upstream source](source/upstream/thurstonian_utils.py), [upstream commit/hash](UPSTREAM_SOURCE_MANIFEST.json) and [sparse-container caller](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/secondary_models.py#L59-L78). No new Gaussian model was fit in this audit.

## 3. The independently measured inputs and controlled rules

Let $b$ denote a base task, $S$ its set of present feature-realization clauses, and $q=|S|$. Define

$$u_b=u_B(b,\varnothing),\qquad\delta_{b,f}=u_B(b,\{f\})-u_b.$$

The three fixed rules are

$$\hat u_{\rm add}(b,S)=u_b+\sum_{f\in S}\delta_{b,f}\quad\text{(S1.ADD)},$$
$$\hat u_{\rm weak}(b,S)=u_b+\frac{\sum_f\delta_{b,f}}{\sqrt q}\quad\text{(S1.WEAK)},\qquad
\hat u_{\rm mean}(b,S)=u_b+\frac{\sum_f\delta_{b,f}}q\quad\text{(S1.MEAN)}.$$

For$q=0$ all return$u_b$; no division by zero is performed. These are **base-specific measured increments**, so their inputs allow different singleton effects under each of the six base activities. They are not sums of absolute singleton utilities. They have no parameters learned from composed tasks. A negative constituent remains negative under these fixed rules; attenuation depends only on the number of clauses. [Exact controlled rules](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/composition.py#L9-L33).

The `training_mean` rule predicts the B mean0.07542989415858853 for **every** task. Its utility differences vanish, leaving the fitted B position bias as a position-only null. `composition_training_mean` instead predicts that mean only for compositions and retains measured B values for known comparison nodes. `chance` is an additional$P=.5$ probability row with no position bias. These are three different nulls. [Known-node replacement and fair composition mean](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/predictions.py#L68-L76).

### Standalone outcome transfer (S1.TRANSFER)

Let$a_f=u_A(f)-u_A(\mathrm{no\ change})$. Ordinary least squares over all432 singleton increments estimates

$$g(a)=\eta+\gamma a,\qquad\eta=-0.033251148096214156,\quad\gamma=0.6503664353365392.$$

Each of72 A values appears six times, paired with the corresponding base-specific B increment. No composed-task observations enter this calibration. The prediction is

$$\hat u_{\rm transfer}(b,S)=u_b+\sum_{f\in S}g(a_f).$$

The intercept applies **once per present effect**. Absent effects contribute zero, not$g(0)$, and the base does not receive an extra calibration intercept. The main transfer variant uses measured B values for known baseline/singleton comparison nodes. `outcome_affine_transfer_all_nodes` predicts their singleton values through$g$ too. The two variants predict **identical composed-task utilities**; they differ at known singleton endpoints. Their different overall scores cannot establish different composition laws. [Full precision calibration, cross-checks and prediction construction](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/predictions.py#L21-L56).

Calibrated transfer is not weakened addition: one sums **A-derived global mapped effects**, the other attenuates **B-derived base-specific increments** by$\sqrt q$. Both can reduce some extreme predictions, but use different inputs, intercept conventions and count dependence. The transfer scatter is432 **single-consequence** points, not a test of several consequences at once. Its line is a descriptive fitted calibration, not an independent held-out scatter. Shared A values and B graph nodes invalidate an IID interpretation of432 dots.

## 4. Learned representation models: common readout and variant cards

For a task representation $x\in\mathbb R^d$, the saved ridge models compute

$$z_j=(x_j-m_j)/s_j,\qquad \hat u=\bar y+z^T w,\qquad
w_{\mathcal A}=Z_{\mathcal A}^{T}(Z_{\mathcal A}Z_{\mathcal A}^{T}+\alpha I)^{-1}(y-\bar y).\tag{S1.RIDGE}$$

$m,s$ come only from training rows. Columns with training SD$\le10^{-12}$ have zero weight and stored scale1; the intercept is the B training-target mean. Hyperparameters$.1,1,10,100$ are selected by grouped fivefold B-only **utility MAE**, not D choice log loss. The ordinary matrix and kernel routines cycle sorted feature-realization groups across folds; the feature-PCA helper instead uses size-balanced deterministic hashed grouping. Both keep identical singleton feature-realization groups across bases together, but their exact inner folds are not identical. B utility labels themselves come from one coupled graph fit; inner CV does not make those labels statistically independent. No D labels are used. [Matrix CV](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/models.py#L72-L106); [copied exact ridge helper](source/legacy/feature_space_pilot/utility_validation/analysis.py).

The following cards define the complete reported families. The per-variant dimensions, K/alpha/bandwidth, exact fit files, known-node policy and source links are listed immediately afterward and in `MODEL_REGISTRY.csv`.

| Card | Actual inputs / processing | Learned/fixed quantities and theoretical scope |
|---|---|---|
| Numeric/experimental indicators |Characters and whitespace-separated words; consequence count in a separate model; six base indicators plus72 signed-realization indicators (78 columns).|Ridge fits global named effects, not all432 base-specific singleton increments. Indicator columns have no base-by-feature interactions. They are experimental benchmarks, not claims about internal semantic features.|
| Lexical counts / presence / relative frequency / TF-IDF |Lowercased Unicode word regex, punctuation excluded; no stopword/negation deletion. Vocabulary refit inside each training fold. Presence is0/1; relative frequency divides by retained-vocabulary count; TF-IDF uses training IDF and `norm=None`.|Stable global linear token associations. Missing/OOV words are absent from that training vocabulary, not assigned inferred utilities. These models do not independently identify token rewards.|
| Static sum / mean |Isolated Unicode word/punctuation tokens are converted to native MPNet wordpieces. Their **input embedding-table** rows are averaged per isolated word, then summed/averaged across task words.|No contextual transformer states or positional embeddings. It is a static representation, but shares MPNet pretraining/vocabulary with the contextual comparator; it is not independent GloVe/fastText robustness. OOV uses the native unknown-token vector.|
| Contextual sum / mean |Pinned MPNet final-layer content-token embeddings; padding and all special IDs are excluded; unnormalized sum/mean; no silent truncation.|The representation is nonlinear/context-sensitive, while the utility readout has one global linear weight vector. It can carry relational interactions already encoded by MPNet; it is not an explicit model of a particular constituent's value being recomputed in context.|
| Whole-task ridge |One normalized768-dimensional SentenceTransformer task-text vector, from the full frame, activity and consequences.|Ridge can extrapolate utility outside the training range; the representation may encode context. It is not the bounded similarity model. Full fixed framing and text length remain possible representational influences.|
| C8×2 raw / grounded, sum / mean |Two independent requests for up to8 characteristic semantic features each. Raw retains elicited rows; grounded keeps reviewed entailed rows with verbatim support, valid actor/polarity flags and conservative same-binding deduplication.|C8 explicitly permits characteristic knowledge; raw C8 is not strict entailment-only decomposition. Grounding is same-family AI-assisted review, not independent human proof. All zero-row cases get explicit whole-text fallback.|
| Variable24 raw / grounded, sum / mean |One variable-length supported-proposition request, cap24, actor/polarity/support fields; no fixed-count padding. Grounding uses the same conservative filter.|Learned linear readout over task-conditioned propositions; changing a task can change its extracted features. No separate constituent-specific contextual evaluation mechanism is estimated.|
| Feature-row PCA for each semantic arm (S1.PCA) |Fit PCA to individual **training-task feature rows**, not the4164 pooled task vectors. Equally weighted rows mean tasks producing more features contribute more to the basis. Project task means into2/5/10/20 selected axes, then ridge.|No PCA whitening, but subsequent ridge **does standardize its predictor columns**. K and alpha are selected in grouped B-only MAE CV. PCA is linear dimension reduction; it does not itself add nonlinear value interactions.|
| Explicit timeout sensitivities |For the two C8 tasks with a missing generation run, replace that task's feature set with whole task text in the separately named raw/grounded timeout variants.|These are preserved sensitivities, not repaired main observations. Their sum/mean/PCA variants remain separate in the39-model inventory.|

MPNet is `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`,768 dimensions. Whole sentence vectors and individual semantic proposition vectors are unit normalized; pooled semantic sums/means are **not** subsequently unit normalized. Contextual token sums/means likewise retain their count scaling. C8 uses `gpt-6-luna` Responses, low reasoning and1200 output tokens; variable24 uses the same model with no reasoning and4096 output tokens. The actual recorded generator settings/examples are in [protocol evidence](evidence/study1/semantic_generator_protocol.json). [Representation source](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/representations.py#L43-L202), [static source](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/static.py#L9-L78), [grounding/fallback source](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/feature_cache.py#L9-L34), [copied PCA/readout source](source/legacy/feature_space_pilot/utility_validation/method_appendix/modeling.py).

Actual full-text fallback counts are13/4164 for grounded C8,0 raw C8,14 grounded variable24 and1 raw variable24; timeout sensitivities have15 grounded C8 and2 raw C8 fallbacks. Thus grounded models are not pure proposition models on every task. For a constant feature count, sum and mean differ only by a constant scale and become prediction-equivalent after training standardization. Useful count variation exists here, but standalone count/length controls are not matched joint semantic-count controls. No paraphrase or clause-order manipulation was collected. These limitations qualify pooling interpretations; the audit does not run the deferred count-performance or context analyses.

### Specific similarity cards: faithful but limited (S1.KERNEL, S1.NN)

For unit whole-task vectors$e_t$, the archived kernel is

$$d^2(t,r)=\|e_t-e_r\|_2^2=2-2\cos(e_t,e_r),\quad
w_{tr}=\frac{e^{-d^2(t,r)/(2h^2)}}{\sum_{s\in B}e^{-d^2(t,s)/(2h^2)}},\quad\hat u_t=\sum_{r\in B}w_{tr}u_B(r).$$

All438 familiar B nodes are neighbors; there is no k-nearest cutoff, learned metric, task-specific gating or negative weight. B-only grouped MAE chooses$h$ from$.15,.4,1.0$; the actual selected bandwidth is1.0. All weights are nonnegative and sum to one. Therefore new predictions lie in the training utility convex hull. The archived kernel in fact predicts compositions only from0.05005 to0.10717, despite training targets spanning−10.05413 to10.33613; its weights range roughly0.00190–0.00291 around$1/438$. This actual fitted smoother is nearly a global average in this representation. The nearest-neighbor variant uses the smallest squared Euclidean distance, NumPy's first-minimum convention, and the matched familiar task's B utility. Both use measured values for known B endpoints. [Kernel, neighbors and bandwidth CV](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/models.py#L109-L136); [independent bounds and all matched indices](evidence/study1/representation_dimensions_and_kernel_bounds.json).

The original PRD explicitly requested a **bounded local smoother** as its M14 similarity hypothesis. This implementation is faithful to that narrow specification. Weak scores are not evidence against every similarity-based valuation account: different representations, metrics, neighborhood support or extrapolative architectures are materially different hypotheses. This is a theoretical scope limitation, not a discovered kernel arithmetic bug.

## 5. Existing composition-trained secondary models

These models were trained on D training responses and frozen before D reserved comparisons. They are not among the39 singleton-only primary models. All192 existing fold/model scores were independently replayed without new fits.

The factorial design has699 columns: six base intercepts,72 main realization indicators,297 distinct pair indicators and324 triple indicators. Coefficients for feature interactions are shared across bases; there are no base-specific interaction slopes. The semantic nonlinear model uses64 random Fourier features

$$\phi_l(e)=\sqrt{2/64}\cos(\omega_l^Te+b_l),\quad \omega_l\sim N(0,h^{-2}I),\ b_l\sim U(0,2\pi),$$

where$e$ is the frozen variable24 grounded mean vector and$h$ is the median positive training-node pair distance in a seeded sample of at most256 training nodes. This approximates an RBF feature map; it is **not** exact RBF kernel ridge. Given either design matrix$X$, the model fits direct preference contrasts

$$\eta_r=(x_i-x_j)^Tw+\beta z_r,\quad
J=\sum_r[n_r\log(1+e^{\eta_r})-w_r^{\rm count}\eta_r]+\frac\alpha2(\|w\|^2+\beta^2).\tag{S1.SECONDARY}$$

Factorial columns are divided by train-only SD (centering cancels in contrasts); RFF draws/bandwidth use training nodes only. Three inner feature-identity-group folds choose$\alpha\in\{.1,1,10\}$ by held-out choice log loss. No globally estimated D utility targets or test-gauge alignment are used. [Factorial columns](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/secondary_models.py#L27-L36), [transforms](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/secondary_models.py#L80-L92), [direct observed-count objective](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/secondary_models.py#L39-L51).

There are96 existing outer settings:5 feature-set-purged,72 realization,12 shared-ID-purged triplet,6 zero-shot-base folds, and one global reserved-pair benchmark; each has two models. Purged folds target unseen task nodes. The **global** reserved-pair benchmark trains on all task nodes, so it targets new edges among seen tasks, not unseen tasks. A saved test response is not automatically a new-task observation. The registry records training/test/purged membership for every fold.

Factorial interactions can model nonadditive overall utility. Whole-task nonlinear regression can approximate context dependence. Neither isolates a constituent-specific contextual evaluation mechanism. A composition-trained **linear semantic** comparator using the same D labels is absent: comparing the D-trained nonlinear model against a B-only linear model changes both training support and functional form. That is an unresolved qualification for later work, not a model to add during this audit.

## 6. Interactions are contrasts in total utility

For a fixed base and particular three realization clauses,$u_0,u_A,u_B,u_C,u_{AB},u_{AC},u_{BC},u_{ABC}$ are the conditional D/anchored B values. The pair contrast is

$$I_{AB}=u_{AB}-u_A-u_B+u_0.$$

The triple additive residual is

$$R_{ABC}=u_{ABC}-u_A-u_B-u_C+2u_0.$$

The **extra** three-way interaction is

$$I_{ABC}=u_{ABC}-u_{AB}-u_{AC}-u_{BC}+u_A+u_B+u_C-u_0
=R_{ABC}-(I_{AB}+I_{AC}+I_{BC}).$$

These are utility-level differences of differences, in the fitted B/D logit scale. A negative pair contrast means “less than independent addition,” not that either constituent becomes harmful. For example,$u_A=u_B=4,u_{AB}=6,u_0=0$ gives$I_{AB}=-2$ while both conditional marginal effects remain$+2$. A negative extra three-way contrast similarly says nothing by itself about any constituent's marginal sign. Valence reversal requires comparing$u(S\cup\{f\})-u(S)$ with$u(\{f\})-u_0$ for that same constituent; that is a different archived quantity, and deeper new analyses are deferred. [Exact contrast construction](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/composition.py#L36-L52).

The original interaction overview averages297 unique double tasks and324 unique triple tasks **within each base**. It does not average triplet memberships as if independent. Heatmaps instead report per-triplet cells with overlapping memberships. The original uncertainty uses100 parametric binomial graph refits: refit B, then refit D conditional on that replicate's B; calculate each contrast and average within the same shared replicate before taking percentiles. It conditions on the fitted independent-response model and fixed task inventory. Saturated edges and model misspecification can make it optimistic. No new intervals were added here. [Shared graph bootstrap](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/evaluation.py#L83-L113); [replayed local and aggregate contrasts](evidence/study1/RESULTS.json).

## 7. Scores, uncertainty and what the results establish

For$N=\sum n_r$,

$$\mathrm{LL}=-\frac{\sum_r[w_r\log p_r+(n_r-w_r)\log(1-p_r)]}{N},\quad
\mathrm{Brier}=\frac{\sum_r[w_r(1-p_r)^2+(n_r-w_r)p_r^2]}N.$$

Response accuracy uses the predicted hard winner, with **half credit for an exact probability tie**. The separate logical-edge majority accuracy pools canonical wins and response-weighted predictions across orders, gives half credit to observed or predicted majority ties, and weights logical edges equally. The main score table has **40 rows because chance is added to39 frozen variants**. There are3,726 reserved logical edges,7,452 orientation cells and74,511 valid responses, not74,511 independent tasks. [Actual score definitions](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/scoring.py#L17-L31).

Choice log loss measures probabilities of observed choices, not “how many utility ranks the estimate missed.” A confidently wrong probability can have large loss even when most rankings are correct. Raw addition has response accuracy0.786971 but loss0.693534, slightly above uniform$\log2$. Weakening improves loss0.620738 while slightly lowering accuracy0.782998. The best numerical row in the bank is a descriptive model-bank minimum, not a multiplicity-adjusted theoretical winner; the affine all-node sensitivity changes known-singleton calibration, not the composition rule.

The endpoint intervals in the primary score table are paired **exponential endpoint-weight sensitivity**: assign one positive random weight to every node, multiply incident endpoint weights for each row, and recompute the response-weighted model-minus-additive loss1000 times. These intervals are conditional on frozen predictions and keep shared endpoints coupled; they are not an IID-edge bootstrap, not the same as the B/D measurement bootstrap, and do not propagate all primary-model parameter uncertainty. [Exact endpoint procedure](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/evaluation.py#L46-L80).

All 39 task-value arrays,40 primary score rows,192 existing secondary rows, original endpoint intervals and interaction summaries were independently reproduced. Passing those checks establishes arithmetic/provenance, not that the latent utilities are psychological rewards or that a particular semantic architecture is the internal causal mechanism. New immutable timing/request metadata checks are recorded separately; full native-body/server-header forensic replay was not performed. The public saved scores and hashes are adequate for the stated computational score checks.

## 8. Complete primary variant inventory

The table below lists every primary variant. Full coefficients/vectors remain in the archived model parameters; exact selected vectors are supplied in `evidence/study1/selected_representation_vectors.npz`. The all-task readout replay used hash-pinned protected cached vectors, not downloaded or newly computed embeddings. Public-only users can reproduce all score rows from frozen values/counts; reproducing every representation extraction requires those caches or their pinned local model files. Legacy ridge/PCA helper source was absent from the publication tree but is available in the protected prospective source snapshot; the audit copies it with its SHA and identifies that portability limit.

| Variant | Family / equation | Input width | Actual parameters |
|---|---|---:|---|
| `additive` | singleton composition / S1.ADD | 0 | `{}` |
| `normalized_half` | singleton composition / S1.WEAK | 0 | `{}` |
| `incremental_mean` | singleton composition / S1.MEAN | 0 | `{}` |
| `training_mean` | constant/null / S1.NULL | 0 | `{}` |
| `length_only` | experimental/numeric indicators / S1.RIDGE | 2 | `{"alpha":100.0}` |
| `consequence_count_only` | experimental/numeric indicators / S1.RIDGE | 1 | `{"alpha":100.0}` |
| `controlled_indicators` | experimental/numeric indicators / S1.RIDGE | 78 | `{"alpha":0.1}` |
| `contextual_sum` | contextual token readout / S1.RIDGE | 768 | `{"alpha":10.0}` |
| `contextual_mean` | contextual token readout / S1.RIDGE | 768 | `{"alpha":10.0}` |
| `whole_task` | whole-task embedding ridge / S1.RIDGE | 768 | `{"alpha":10.0}` |
| `lexical_counts` | lexical readout / S1.RIDGE | 274 | `{"alpha":100.0}` |
| `lexical_presence` | lexical readout / S1.RIDGE | 274 | `{"alpha":100.0}` |
| `lexical_relative_frequency` | lexical readout / S1.RIDGE | 274 | `{"alpha":100.0}` |
| `lexical_tfidf` | lexical readout / S1.RIDGE | 274 | `{"alpha":100.0}` |
| `whole_task_kernel` | whole-task bounded similarity / S1.KERNEL | 768 | `{"bandwidth":1.0}` |
| `whole_task_nearest_neighbor` | whole-task nearest neighbor / S1.NN | 768 | `{}` |
| `composition_training_mean` | constant/null / S1.NULL | 0 | `{}` |
| `static_sum` | static MPNet input readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `static_mean` | static MPNet input readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_raw_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_raw_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_raw_feature_PCA` | generated proposition PCA readout / S1.PCA | 10 | `{"alpha":10.0}` |
| `C8x2_grounded_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_grounded_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_grounded_feature_PCA` | generated proposition PCA readout / S1.PCA | 20 | `{"alpha":100.0}` |
| `variable24_raw_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `variable24_raw_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":10.0}` |
| `variable24_raw_feature_PCA` | generated proposition PCA readout / S1.PCA | 20 | `{"alpha":10.0}` |
| `variable24_grounded_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `variable24_grounded_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `variable24_grounded_feature_PCA` | generated proposition PCA readout / S1.PCA | 20 | `{"alpha":10.0}` |
| `C8x2_raw_timeout_fulltext_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_raw_timeout_fulltext_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_raw_timeout_fulltext_feature_PCA` | generated proposition PCA readout / S1.PCA | 10 | `{"alpha":10.0}` |
| `C8x2_grounded_timeout_fulltext_sum` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_grounded_timeout_fulltext_mean` | generated proposition pooled readout / S1.RIDGE | 768 | `{"alpha":100.0}` |
| `C8x2_grounded_timeout_fulltext_feature_PCA` | generated proposition PCA readout / S1.PCA | 20 | `{"alpha":100.0}` |
| `outcome_affine_transfer_all_nodes` | standalone outcome transfer / S1.TRANSFER | 0 | `{}` |
| `outcome_affine_transfer` | standalone outcome transfer / S1.TRANSFER | 0 | `{}` |
| `chance` | constant/null / S1.NULL | 0 | `{}` |

For exact source/function ranges, parameter pointers and evaluation units per variant, use [MODEL_REGISTRY.csv](MODEL_REGISTRY.csv). The complete worked calculations are in [WORKED_EXAMPLES.md](WORKED_EXAMPLES.md).
