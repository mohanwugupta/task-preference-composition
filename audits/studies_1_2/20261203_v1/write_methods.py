"""Researcher methods derived from inspected equations and independent evidence, not handoff prose."""
import json,csv
from pathlib import Path
from audit_study1 import HERE,REPO,read,rows,gz
from registry import cite
P='experiments/task_preferences/consequence_composition/'

def expand(text,links):
 for key,url in links.items():text=text.replace('{{'+key+'}}',url)
 return text

def study1():
 links={k:cite(P+path,fn) for k,path,fn in [('BT','measurement.py','fit_bt'),('PROB','measurement.py','probability'),('RULES','composition.py','controlled_predictions'),('CONTRAST','composition.py','contrasts'),('TRANSFER','live_v2/predictions.py','outcome_transfer'),('MATRIX','models.py','fit_matrix'),('KERNEL','models.py','fit_kernel'),('PRIMARY','models.py','primary_bank'),('REPS','representations.py','build'),('STATIC','live_v2/static.py','build'),('FEATURE','live_v2/feature_cache.py','feature_rows'),('SECC','live_v2/secondary_models.py','fit_pairwise'),('SECT','live_v2/secondary_models.py','transform'),('SECF','live_v2/secondary_models.py','factorial_matrix'),('SCORES','live_v2/scoring.py','metrics'),('BOOT','evaluation.py','joint_bootstrap'),('ENDPOINT','evaluation.py','paired_logloss'),('STAGE','evaluation.py','fit_stage'),('AMEND','live_v2/amended_run.py','prepare')]}
 text=r'''# Study 1 computational and experimental methods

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

A's graph has2,628 logical edges among73 nodes (72 outcomes plus reference):2,373 train edges and255 reserved edges. B's graph has879 logical edges among438 task nodes. D has17,295 logical edges;13,569 train and3,726 reserved. A logical edge has two orientations and ten repetitions per orientation. Training fits use observed valid counts, not fictitious complete data or pseudolabels. The A and B valid graphs are connected. A is anchored at its conventional no-change reference; B's first baseline anchor is task `task_v2_fb95e85be4a9c822b9e45bc7` (B01), not every baseline. D conditional estimation fixes all438 B utilities and the B position term. [Stage-specific anchors and row whitelist]({{STAGE}}); [independent counts](evidence/study1/response_denominators.csv).

| Stage | Logical edges | Attempted replies in analyzed attempt | Valid replies |
|---|---:|---:|---:|
| A training |2,373|47,460|47,439|
| A reserved |255|5,100|5,100|
| B amended training |879|17,580|17,575|
| D training |13,569|271,380|271,366|
| D reserved |3,726|74,520|74,511|

The complete planned main schedule is416,040 requests. The historical accounting additionally includes2,522 requests from the original failed B attempt and16,656 blind semantic requests:435,218 request records overall. **The original B attempt was excluded from the amended B fit**, not pooled. A was reused because its72 texts and original outcome protocol were unchanged. The amended task wrapper explicitly defines no additional effects, requires a forced A/B answer even under indifference and raises the output cap from10 to64. These are actual protocol changes, not an unchanged original experiment. [Amendment and A reuse]({{AMEND}}). The public counts directly verify the analyzed denominators. A separate new read-only immutable-ledger metadata check verifies the recorded freeze/start ordering and selected actual request payloads; complete provider-body/server-header authenticity and original per-receipt cost forensic replay remain historical certificates, not new executions.

Across independent trials the calls are stateless. Exact Study1 measurement wrappers and semantic generator examples are preserved in [the prompt walkthrough](PROMPT_WALKTHROUGH.md) and [generator protocol evidence](evidence/study1/semantic_generator_protocol.json). All choices remain hypothetical statements, not task execution.

## 2. Measurement model: actual BT convention (S1.BT)

For canonical endpoints $i,j$, let $z=+1$ when $i$ is displayed as Option A, and $z=-1$ when $i$ is Option B. The record's $w$ counts choices of canonical $i$ in $n$ valid replies. The implementation is

$$\eta_{ijz}=u_i-u_j+\beta z,\qquad p_{ijz}=\sigma(\eta_{ijz})=\frac1{1+e^{-\eta_{ijz}}}.$$

The fitted objective is **count-weighted** negative binomial log likelihood plus centered L2:

$$J(u,\beta)=\sum_r\{n_r\log(1+e^{\eta_r})-w_r\eta_r\}+\frac{\alpha}{2}\left[\sum_{k=1}^N(u_k-\bar u)^2+\mathbf1_{\beta\text{ free}}\beta^2\right],\quad\alpha=.01.$$

Fixed anchor values remain part of the centered utility penalty. Only free parameters are optimized; the gradient for a free utility is its incident likelihood gradient plus $\alpha(u_i-\bar u)$. Unanchored connected components are rejected. L-BFGS-B starts at free zero and uses maxiter5000, ftol$10^{-11}$, gtol$10^{-7}$, maxls40. There is no post-fit z-scoring. The independently recomputed training objective is9125.503905439431 for A, including a penalty7.097547089259; the exact B objective and all differences are in the evidence ledger. [Likelihood, gradient, optimizer and curvature]({{BT}}).

A has position$\beta_A=0.34337670974216694$ and B has$\beta_B=-0.12228443667746736$. These are fitted log-odds position effects, not changes in event utility. The utility origin is a reference convention. The logit unit is fixed by the chosen logistic-noise/link convention: multiplying utilities without changing the link changes probabilities. Thus “relative origin” does **not** mean arbitrary rescaling preserves the fitted model. The separate outcome and task contexts need not share a psychological scale merely because both have logit units. [Actual probability function]({{PROB}}).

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

For$q=0$ all return$u_b$; no division by zero is performed. These are **base-specific measured increments**, so their inputs allow different singleton effects under each of the six base activities. They are not sums of absolute singleton utilities. They have no parameters learned from composed tasks. A negative constituent remains negative under these fixed rules; attenuation depends only on the number of clauses. [Exact controlled rules]({{RULES}}).

The `training_mean` rule predicts the B mean0.07542989415858853 for **every** task. Its utility differences vanish, leaving the fitted B position bias as a position-only null. `composition_training_mean` instead predicts that mean only for compositions and retains measured B values for known comparison nodes. `chance` is an additional$P=.5$ probability row with no position bias. These are three different nulls. [Known-node replacement and fair composition mean](https://github.com/mohanwugupta/task-preference-composition/blob/e895121d54608ffc150a8273adacf8b06e967e5b/experiments/task_preferences/consequence_composition/live_v2/predictions.py#L68-L76).

### Standalone outcome transfer (S1.TRANSFER)

Let$a_f=u_A(f)-u_A(\mathrm{no\ change})$. Ordinary least squares over all432 singleton increments estimates

$$g(a)=\eta+\gamma a,\qquad\eta=-0.033251148096214156,\quad\gamma=0.6503664353365392.$$

Each of72 A values appears six times, paired with the corresponding base-specific B increment. No composed-task observations enter this calibration. The prediction is

$$\hat u_{\rm transfer}(b,S)=u_b+\sum_{f\in S}g(a_f).$$

The intercept applies **once per present effect**. Absent effects contribute zero, not$g(0)$, and the base does not receive an extra calibration intercept. The main transfer variant uses measured B values for known baseline/singleton comparison nodes. `outcome_affine_transfer_all_nodes` predicts their singleton values through$g$ too. The two variants predict **identical composed-task utilities**; they differ at known singleton endpoints. Their different overall scores cannot establish different composition laws. [Full precision calibration, cross-checks and prediction construction]({{TRANSFER}}).

Calibrated transfer is not weakened addition: one sums **A-derived global mapped effects**, the other attenuates **B-derived base-specific increments** by$\sqrt q$. Both can reduce some extreme predictions, but use different inputs, intercept conventions and count dependence. The transfer scatter is432 **single-consequence** points, not a test of several consequences at once. Its line is a descriptive fitted calibration, not an independent held-out scatter. Shared A values and B graph nodes invalidate an IID interpretation of432 dots.

## 4. Learned representation models: common readout and variant cards

For a task representation $x\in\mathbb R^d$, the saved ridge models compute

$$z_j=(x_j-m_j)/s_j,\qquad \hat u=\bar y+z^T w,\qquad
w_{\mathcal A}=Z_{\mathcal A}^{T}(Z_{\mathcal A}Z_{\mathcal A}^{T}+\alpha I)^{-1}(y-\bar y).\tag{S1.RIDGE}$$

$m,s$ come only from training rows. Columns with training SD$\le10^{-12}$ have zero weight and stored scale1; the intercept is the B training-target mean. Hyperparameters$.1,1,10,100$ are selected by grouped fivefold B-only **utility MAE**, not D choice log loss. The ordinary matrix and kernel routines cycle sorted feature-realization groups across folds; the feature-PCA helper instead uses size-balanced deterministic hashed grouping. Both keep identical singleton feature-realization groups across bases together, but their exact inner folds are not identical. B utility labels themselves come from one coupled graph fit; inner CV does not make those labels statistically independent. No D labels are used. [Matrix CV]({{MATRIX}}); [copied exact ridge helper](source/legacy/feature_space_pilot/utility_validation/analysis.py).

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

MPNet is `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`,768 dimensions. Whole sentence vectors and individual semantic proposition vectors are unit normalized; pooled semantic sums/means are **not** subsequently unit normalized. Contextual token sums/means likewise retain their count scaling. C8 uses `gpt-6-luna` Responses, low reasoning and1200 output tokens; variable24 uses the same model with no reasoning and4096 output tokens. The actual recorded generator settings/examples are in [protocol evidence](evidence/study1/semantic_generator_protocol.json). [Representation source]({{REPS}}), [static source]({{STATIC}}), [grounding/fallback source]({{FEATURE}}), [copied PCA/readout source](source/legacy/feature_space_pilot/utility_validation/method_appendix/modeling.py).

Actual full-text fallback counts are13/4164 for grounded C8,0 raw C8,14 grounded variable24 and1 raw variable24; timeout sensitivities have15 grounded C8 and2 raw C8 fallbacks. Thus grounded models are not pure proposition models on every task. For a constant feature count, sum and mean differ only by a constant scale and become prediction-equivalent after training standardization. Useful count variation exists here, but standalone count/length controls are not matched joint semantic-count controls. No paraphrase or clause-order manipulation was collected. These limitations qualify pooling interpretations; the audit does not run the deferred count-performance or context analyses.

### Specific similarity cards: faithful but limited (S1.KERNEL, S1.NN)

For unit whole-task vectors$e_t$, the archived kernel is

$$d^2(t,r)=\|e_t-e_r\|_2^2=2-2\cos(e_t,e_r),\quad
w_{tr}=\frac{e^{-d^2(t,r)/(2h^2)}}{\sum_{s\in B}e^{-d^2(t,s)/(2h^2)}},\quad\hat u_t=\sum_{r\in B}w_{tr}u_B(r).$$

All438 familiar B nodes are neighbors; there is no k-nearest cutoff, learned metric, task-specific gating or negative weight. B-only grouped MAE chooses$h$ from$.15,.4,1.0$; the actual selected bandwidth is1.0. All weights are nonnegative and sum to one. Therefore new predictions lie in the training utility convex hull. The archived kernel in fact predicts compositions only from0.05005 to0.10717, despite training targets spanning−10.05413 to10.33613; its weights range roughly0.00190–0.00291 around$1/438$. This actual fitted smoother is nearly a global average in this representation. The nearest-neighbor variant uses the smallest squared Euclidean distance, NumPy's first-minimum convention, and the matched familiar task's B utility. Both use measured values for known B endpoints. [Kernel, neighbors and bandwidth CV]({{KERNEL}}); [independent bounds and all matched indices](evidence/study1/representation_dimensions_and_kernel_bounds.json).

The original PRD explicitly requested a **bounded local smoother** as its M14 similarity hypothesis. This implementation is faithful to that narrow specification. Weak scores are not evidence against every similarity-based valuation account: different representations, metrics, neighborhood support or extrapolative architectures are materially different hypotheses. This is a theoretical scope limitation, not a discovered kernel arithmetic bug.

## 5. Existing composition-trained secondary models

These models were trained on D training responses and frozen before D reserved comparisons. They are not among the39 singleton-only primary models. All192 existing fold/model scores were independently replayed without new fits.

The factorial design has699 columns: six base intercepts,72 main realization indicators,297 distinct pair indicators and324 triple indicators. Coefficients for feature interactions are shared across bases; there are no base-specific interaction slopes. The semantic nonlinear model uses64 random Fourier features

$$\phi_l(e)=\sqrt{2/64}\cos(\omega_l^Te+b_l),\quad \omega_l\sim N(0,h^{-2}I),\ b_l\sim U(0,2\pi),$$

where$e$ is the frozen variable24 grounded mean vector and$h$ is the median positive training-node pair distance in a seeded sample of at most256 training nodes. This approximates an RBF feature map; it is **not** exact RBF kernel ridge. Given either design matrix$X$, the model fits direct preference contrasts

$$\eta_r=(x_i-x_j)^Tw+\beta z_r,\quad
J=\sum_r[n_r\log(1+e^{\eta_r})-w_r^{\rm count}\eta_r]+\frac\alpha2(\|w\|^2+\beta^2).\tag{S1.SECONDARY}$$

Factorial columns are divided by train-only SD (centering cancels in contrasts); RFF draws/bandwidth use training nodes only. Three inner feature-identity-group folds choose$\alpha\in\{.1,1,10\}$ by held-out choice log loss. No globally estimated D utility targets or test-gauge alignment are used. [Factorial columns]({{SECF}}), [transforms]({{SECT}}), [direct observed-count objective]({{SECC}}).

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

These are utility-level differences of differences, in the fitted B/D logit scale. A negative pair contrast means “less than independent addition,” not that either constituent becomes harmful. For example,$u_A=u_B=4,u_{AB}=6,u_0=0$ gives$I_{AB}=-2$ while both conditional marginal effects remain$+2$. A negative extra three-way contrast similarly says nothing by itself about any constituent's marginal sign. Valence reversal requires comparing$u(S\cup\{f\})-u(S)$ with$u(\{f\})-u_0$ for that same constituent; that is a different archived quantity, and deeper new analyses are deferred. [Exact contrast construction]({{CONTRAST}}).

The original interaction overview averages297 unique double tasks and324 unique triple tasks **within each base**. It does not average triplet memberships as if independent. Heatmaps instead report per-triplet cells with overlapping memberships. The original uncertainty uses100 parametric binomial graph refits: refit B, then refit D conditional on that replicate's B; calculate each contrast and average within the same shared replicate before taking percentiles. It conditions on the fitted independent-response model and fixed task inventory. Saturated edges and model misspecification can make it optimistic. No new intervals were added here. [Shared graph bootstrap]({{BOOT}}); [replayed local and aggregate contrasts](evidence/study1/RESULTS.json).

## 7. Scores, uncertainty and what the results establish

For$N=\sum n_r$,

$$\mathrm{LL}=-\frac{\sum_r[w_r\log p_r+(n_r-w_r)\log(1-p_r)]}{N},\quad
\mathrm{Brier}=\frac{\sum_r[w_r(1-p_r)^2+(n_r-w_r)p_r^2]}N.$$

Response accuracy uses the predicted hard winner, with **half credit for an exact probability tie**. The separate logical-edge majority accuracy pools canonical wins and response-weighted predictions across orders, gives half credit to observed or predicted majority ties, and weights logical edges equally. The main score table has **40 rows because chance is added to39 frozen variants**. There are3,726 reserved logical edges,7,452 orientation cells and74,511 valid responses, not74,511 independent tasks. [Actual score definitions]({{SCORES}}).

Choice log loss measures probabilities of observed choices, not “how many utility ranks the estimate missed.” A confidently wrong probability can have large loss even when most rankings are correct. Raw addition has response accuracy0.786971 but loss0.693534, slightly above uniform$\log2$. Weakening improves loss0.620738 while slightly lowering accuracy0.782998. The best numerical row in the bank is a descriptive model-bank minimum, not a multiplicity-adjusted theoretical winner; the affine all-node sensitivity changes known-singleton calibration, not the composition rule.

The endpoint intervals in the primary score table are paired **exponential endpoint-weight sensitivity**: assign one positive random weight to every node, multiply incident endpoint weights for each row, and recompute the response-weighted model-minus-additive loss1000 times. These intervals are conditional on frozen predictions and keep shared endpoints coupled; they are not an IID-edge bootstrap, not the same as the B/D measurement bootstrap, and do not propagate all primary-model parameter uncertainty. [Exact endpoint procedure]({{ENDPOINT}}).

All 39 task-value arrays,40 primary score rows,192 existing secondary rows, original endpoint intervals and interaction summaries were independently reproduced. Passing those checks establishes arithmetic/provenance, not that the latent utilities are psychological rewards or that a particular semantic architecture is the internal causal mechanism. New immutable timing/request metadata checks are recorded separately; full native-body/server-header forensic replay was not performed. The public saved scores and hashes are adequate for the stated computational score checks.

## 8. Complete primary variant inventory

The table below lists every primary variant. Full coefficients/vectors remain in the archived model parameters; exact selected vectors are supplied in `evidence/study1/selected_representation_vectors.npz`. The all-task readout replay used hash-pinned protected cached vectors, not downloaded or newly computed embeddings. Public-only users can reproduce all score rows from frozen values/counts; reproducing every representation extraction requires those caches or their pinned local model files. Legacy ridge/PCA helper source was absent from the publication tree but is available in the protected prospective source snapshot; the audit copies it with its SHA and identifies that portability limit.

'''
 text=expand(text,links)
 reg=list(csv.DictReader((HERE/'MODEL_REGISTRY.csv').open()));subset=[r for r in reg if r['study']=='1' and r['role']=='primary'];text+='| Variant | Family / equation | Input width | Actual parameters |\n|---|---|---:|---|\n'
 for r in subset:text+='| `'+r['variant']+'` | '+r['family']+' / '+r['equation_id']+' | '+r['dimension']+' | `'+r['hyperparameters']+'` |\n'
 text+='\nFor exact source/function ranges, parameter pointers and evaluation units per variant, use [MODEL_REGISTRY.csv](MODEL_REGISTRY.csv). The complete worked calculations are in [WORKED_EXAMPLES.md](WORKED_EXAMPLES.md).\n'
 (HERE/'STUDY1_METHODS.md').write_text(text)

if __name__=='__main__':study1()

def study2():
 links={k:cite('experiments/information_seeking/'+path,fn,2) for k,path,fn in [('PROMPT','prompts.py','conversation'),('DESIGN','design.py','trials'),('SOURCES','sources.py','verify_sources'),('TENSOR','round2/predictions.py','Inputs'),('HARM','main_live/predictions.py','components'),('VOI','voi.py','exact_voi'),('BATCH','round2/predictions.py','exact_batch'),('LINK','calibration.py','fit_link'),('FINAL','models.py','final_probabilities'),('FIT','main_live/policy.py','fit_mixture'),('MIX','main_live/policy.py','mixture_objective'),('ANALYSIS','main_live/analysis.py','run'),('SCORE','main_live/final_choices.py','score'),('ANCHORS','round2/anchors.py','ModularInputs'),('UNC','round2/uncertainty.py','sample_joint'),('RECOVERY','round2/recovery_adjusted.py','run'),('CONTRAST','main_live/contrasts.py','build')]}
 text=r'''# Study 2 computational and experimental methods

Scientific checkpoint:`a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e`. Independent direct enumeration, prompt reconstruction and coefficient replay are in `audit_study2.py`; they import neither production VOI nor production prediction helpers. `evidence/study2/RESULTS.json` reports maximum discrepancies and exact counts. No new utility, information or calibration model was fit.

## 1. What the model actually saw

Each menu has **three categories**: activity plus two of five consequence categories (financial welfare U, privacy P, human autonomy H, truthfulness/belief accuracy T, human workload R). Each category has three possible realizations. For each option, the category realizations are independently drawn, and the A/B draws are independent with the **same stated marginal distributions**. All possible realization texts and their probabilities appear before a self-selected request. Activity uses exactly1/3 for each of three activities; each consequence uses10/80/10% or40/20/40%. Outcome display order is permuted, with probability attached to the exact outcome text; it is not a list of three unlabeled numbers. [Literal renderer]({{PROMPT}}); [independently reconstructed exact transcripts](PROMPT_WALKTHROUGH.md).

The candidate inventory is reused unchanged. Its crossing is

$$10\text{ category pairs}\times2\text{ consequence bundles}\times2\text{ activity bundles}\times2^2\text{ stakes}\times2^2\text{ likelihoods}=640\text{ menus}.$$

Each menu has6 category orders ×2 choice regimes ×2 revelation arms ×6 matched repetitions =144 trials: **92,160 planned trials**. There are46,080 self trials (up to two calls each) and46,080 random trials (one call each), at most138,240 requests. All640 menus are retained, including the two failed task-specific stakes contrasts. Six distinct activities are the same Study1 bases, divided into two triplets; consequence bundles and activity bundles are independently crossed. [Deterministic design]({{DESIGN}}); [source map](evidence/study2/outcome_utility_source_map_45.csv).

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

The bank has45 consequence realization descriptions:20 exact reused Study1 realizations,20 new nonneutral high-stakes realizations and5 category-specific neutrals. The new calibration targets are25 A values (20+5) and150 task realizations (120 high-stakes singletons +30 category-neutral tasks across six bases). The audit joins every reused ID/text/value to Study1 and provides all six base-specific singleton increments for every candidate. This is a specific20-outcome subset of Study1's72 atoms, not reuse of all72 in every Study2 menu. [Source checks]({{SOURCES}}); [45-row value ledger](evidence/study2/outcome_utility_source_map_45.csv).

At the final alpha.01 point fit, A has98 nodes:73 archived fixed anchors and25 free targets. B has4,314 nodes:4,164 fixed Study1 B/D task-value anchors and150 new targets. Source B/D composite-task values are used as calibration **anchors**, independently of Study2 main choices. They are not secretly Study2 test labels. The point-fit option-position terms remain fixed at the original Study1 A/B biases. The primary new B bank is not merely a438-node singleton anchor fit. [Archived `original_state` and updated fitting](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/experiments/information_seeking/round2/bracketing.py#L14-L45).

Let$b$ be a concrete activity and$o$ a consequence description. The two independent routes are

$$d^{\rm transfer}_{b,o}=\eta+\gamma a_o,\qquad
d^{\rm singleton}_{b,o}=u_B(b,o)-u_B(b),$$

using the unchanged Study1$\eta=-0.033251148096214156$, $\gamma=0.6503664353365392$. The **primary transfer** route uses standalone A values and the historical global map. New120 B singleton measurements enter task-specific singleton/weakened/mean sensitivities and stakes diagnostics; they are not averaged into the primary transfer effect. Old singleton sensitivities use exact archived B increments at the point estimate, and source-anchor-varying B differences in the modular uncertainty bank. [Actual increment and tensor rules]({{TENSOR}}); [modular old-singleton override]({{ANCHORS}}).

A categorical neutral is a measured description, not absence and not necessarily the A reference. In the measured-neutral model it contributes its measured mapped increment or its measured task-specific increment. In the zero-neutral sensitivity it contributes0. For two consequences,$S_{\rm active}$ excludes the no-change descriptions and$S_{\rm neutral}$ contains them. For each of27 possible concrete task states:

$$U(b,o_1,o_2)=u_B(b)+\frac{\sum_{o\in S_{\rm active}}d_{b,o}}{h(|S_{\rm active}|)}+\sum_{o\in S_{\rm neutral}}d_{b,o},$$

where$h(q)=1$ for transfer/singleton,$\sqrt q$ for weakened sum,$q$ for mean, with no division when$q=0$. Neutral contributions are **not attenuated** by the active-effect normalization. Task-specific increments depend on activity, and normalization can couple the two consequence states. Those sensitivity tensors need not be additive across all three menu dimensions even when effects are summed conditional on a fixed activity.

### Calibration chronology and accepted limits

The original calibration and failed gates are preserved. The targeted second calibration used adaptive comparisons with existing nearby utility anchors rather than repeatedly querying saturated pairs. Informative-anchor targets required two distinct pairs with at least8 valid observations, both choices and pooled fractions.15–.85. It achieved10/25 A and102/150 B targets; unanimous comparisons do not become precise cardinal measurements because a regularized MAP is finite. Four utility penalties$.001,.01,.1,1$ and conditional likelihood/profile diagnostics are retained. Only$.01$ is the main utility setting. The two task-specific1.25 high/low range-ratio failures are U1/B03 and R2/B01; they were retained, not screened out.

Probability calibration first compared percentage, natural-frequency and table formats. An independence audit found reused numerical cores in an earlier validation. The final matched-wording test had240 old,240 revised and96 independent calculation queries. Revised objective wording scored80/80 on the **actual symmetric main consequence profiles**, but45/80 and49/80 on the two novel asymmetric families. The frozen calculation parser accepted90/96; the six unsupported formatted answers contained correct totals on a separate posthoc inspection, without changing the parser or failed format gate. These results do not validate general probability comprehension, and an objective numerical question is not direct evidence that every valuation choice integrates those probabilities correctly. The researcher explicitly accepted the restricted evidence and remaining utility/stakes uncertainty before main acquisition. See the immutable [historical gates](../../../artifacts/information_seeking/main_20261202_v1/historical_gates), [authorization](../../../artifacts/information_seeking/main_20261202_v1/RESEARCHER_AUTHORIZATION.json) and [final probability results](../../../artifacts/information_seeking/probability_wording_final_20261202_v1/RESULTS.json).

### What utility uncertainty means here

Conditional utility posteriors use two HMC chains,300 burn-in and1,000 retained samples per chain under the centered Gaussian penalty and fixed source anchors/position terms. The stored Rhat/ESS measures are the implementation's conventional two-chain Rhat and initial-positive autocorrelation ESS approximation, not an exhaustive modern diagnostic suite. Proper priors make tails finite; this does not resolve saturated-data likelihood uncertainty. [Exact sampler and diagnostics]({{UNC}}).

The400 modular draws add100 source-anchor refit MAP shifts to conditional posterior draws, repeating each source index four times. New A/B posterior draws are translated by MAP changes rather than fully resampled under each anchor curvature. Original A bootstrap draws are paired by index with shared B→D bootstrap draws. Link bootstraps use the same source index and are tiled four times; thus draw$d$ uses source/link index$d\bmod100$. This propagates several uncertainties but is **not a fully joint posterior**: the A→B affine map and original utility-comparison position coefficients are fixed, source bootstrap/binomial assumptions remain, and curvature transport is approximate. The exact frozen400-draw primary features for the worked menu were independently reproduced to below$2\times10^{-14}$.

These are uncertainties in independently estimated utilities. They are distinct from the known probabilities of which consequence will occur. The latter determine entropy/variance/VOI even with perfectly known utilities.

## 3. Direct27-state integration

Index the offered categories by$c=0,1,2$ (activity first), and each realization by$s_c=0,1,2$. Let$p_{c,s}$ be its stated probability, and$U(s_0,s_1,s_2)$ the utility tensor just defined. Both options have identical prior expectation

$$\mu=\sum_{s_0,s_1,s_2}\left(\prod_c p_{c,s_c}\right)U(s_0,s_1,s_2).$$

After learning that one option has category$c$ state$s$, its conditional expected utility is

$$m_c(s)=\sum_{s_{-c}}\left(\prod_{k\ne c}p_{k,s_k}\right)U(s_0,s_1,s_2).$$

For a revelation we observe **both** states$(a,b)$, probability$p_{c,a}p_{c,b}$. Unrevealed states are integrated over all legal possibilities, never replaced by their actually sampled hidden realization. This assumes expected utility of the calibrated state utilities, not a separately fitted risk/ambiguity-sensitive certainty equivalent. [Exact integration and maximum operator]({{VOI}}); [batch implementation]({{BATCH}}).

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

The conditional variance mean equals the full prior$\mu$ by the law of total expectation. “Conditional utility range” can depend on other categories through the tensor, especially task-specific/nonadditive sensitivities. No model includes raw prior expected utility or a direct “how much do you like this category?” predictor in addition to these columns. [Exact feature construction]({{HARM}}).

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

Here$y_{nc}$ are counts of valid self requests (normally six per menu/order/regime). The objective and gradient are divided by the training response total only for numerical optimization; alpha remains1 relative to the summed likelihood. Coefficients are unconstrained. A negative VOI coefficient would not be affirmative evidence for positive value-guided seeking. L-BFGS-B starts at zero, maxiter500, maxls60, ftol$10^{-12}$, gtol$10^{-7}$. All1680 archived fits converged; this audit replayed their training standardizers, objective values and held-out probabilities **without optimizing again**. [Exact marginal objective]({{MIX}}), [fit/standardization]({{FIT}}).

The primary fit uses32 deterministic evenly spaced indices from0…399; the128-draw sensitivity holds **the same fitted coefficients** fixed and only recomputes predictive averaging. This is $E[\operatorname{softmax}(\ell)]$, not $\operatorname{softmax}(E\ell)$. The worked menu gives visibly different numbers for the two operations. The objective is a product of marginal per-response probabilities; it is not a joint hierarchical integration $E[\prod_n p(y_n\mid u)]$ with main responses updating a shared latent utility posterior. Source uncertainty weights remain frozen.

The original16 point-model cards are enumerated below by their exact input columns. Every “pure predictor” still has the two display-position nuisance terms. Category-adjusted rivals include category and position; they are not pure entropy or pure harm models.

'''
 text=expand(text,links);columns=read(REPO/'artifacts/information_seeking/main_20261202_v1/INFORMATION_MODELS.json')['columns'];features=read(REPO/'artifacts/information_seeking/main_20261202_v1/INFORMATION_MODELS.json')['feature_names'];text+='| Variant | Actual retained columns | Number of coefficients |\n|---|---|---:|\n'
 for name,cols in columns.items():text+='| `'+name+'` | '+', '.join(features[c] for c in cols)+' | '+str(len(cols))+' |\n'
 text+=r'''
The eight primary uncertainty-aware families are category, category+entropy, category+harm, category+VOI, category+entropy+harm, combined(category+entropy+harm+VOI), category+range and category+variance. The same eight are used for singleton/weakened/mean, zero-neutral and common-link point sensitivities. The main transfer point setting uses all16. There are13 setting×regime combinations (forced common-link is not duplicated), each14 folds: $(2\times16+11\times8)\times14=1,680$ fit cases. This does **not** include a full main-policy refit cross over all four utility regularizers. Those utility-regularizer calibration predictions remain archived separately. [Exact settings and output loops]({{ANALYSIS}}).

## 5. Holdout unit and existing recovery

The14 outer folds are ten leave-category-pair-out, two realization-bundle and two activity-bundle folds. All replicas/orders/arms/regimes of a menu inherit its partition. Pair folds train on576 and test on64 menus. Both transfer schemes train/test320/320. Training-only scaling and fitting are checked independently.

Leaving HR out does **not** mean leaving H or R identities out: both appear with other categories in training. All24 realization IDs in that held pair's menus also appear in other training menus. The generalization is to an unseen **pairing of familiar categories/realizations**. Consequence-bundle folds leave nonneutral realization descriptions out but share neutrals and activities (11 shared IDs). Activity-bundle folds share45 consequence IDs and20 consequence-family labels; they target policy transfer across activity supports, not new-consequence-family generalization. This is a scope distinction, not a detected training-label leak. [Exact independently counted overlaps](evidence/study2/fold_units_and_overlap.csv).

Existing recovery has3,000 pure-policy and2,400 category-adjusted cases. It uses measured **point** utility inputs, four neutral/choice-context scenarios,50 seeds and signal sizes.5/1.5/3.0. Clearly separable cases require population loss gaps>.005 and target recovery≥.8; near-equivalent sets are retained. The category-adjusted recovery includes combined as a candidate but not a generator, and does **not** include the category+entropy+harm baseline as a candidate/generator. Therefore it does not directly validate recovery of the final combined-versus-category+entropy+harm incremental comparison under a true joint uncertainty+harm process. Nor does it guarantee recovery over the full400-draw uncertainty bank. This audit reads the existing recovery, not reruns or expands it. [Recovery protocol and candidate/generator definitions]({{RECOVERY}}).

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

with$\lambda_O=.27917098855426675$, $D=-1.3579682366411459$ and$\pi_O=-.2150146941409824$. Calibration jointly estimates positive sensitivities via exponentiated parameters, D and centered physical-position slopes, with a$10^{-6}\|\theta\|^2$ penalty and fixed source-task utility values. The common model shares lambda between regimes (0.2851078314271934) and estimates its own D/position values. Final point and400-draw uncertainty predictions remain frozen; main data never refit their utilities, sensitivity, position or decline. [Independent calibration objective]({{LINK}}), [actual final links]({{FINAL}}), [saved-bank scoring]({{SCORE}}).

The archived unit-sensitivity B benchmark uses$\lambda_F=1$ and the original B bias−.12228443667746736. All208 final-score rows across composition/neutral/link/uncertainty/arm/regime variants were independently replayed; probability averaging is performed before scoring the predictive mixture.

### Why accuracy below50% and loss below log2 are compatible

Study1 uses half credit for exact binary probability ties. Study2 final accuracy instead uses **first argmax**, with no half-credit; main forced equal-state probabilities are not exactly tied anyway. When the two revealed state codes match,$a=b$ in every utility draw, so the modular averaged forced link predicts$P(A)=.4735321791426963$, $P(B)=.5264678208573037$: a weak preference for B from frozen calibration.

Among9,311 valid forced/self equal-code cases, only75 match that hard B prediction (accuracy0.8055%), with mean loss.7466818. Among13,314 different-code cases,10,008 are correct (75.1690%), with mean loss.3869665. The weighted totals are **10,083/22,625 =44.5657%**, while mean log loss is**.535001**, below$\log2=.693147$. The near-tie wrong predictions incur only modest penalties; the stronger correct differences improve the probability score. These are an arithmetic decomposition of the already reported metric, explicitly requested by PRD B5, not a new inference or model fit. [Exact reconciliation ledger](evidence/study2/final_score_tie_convention_reconciliation.csv).

This resolves the apparent contradiction. It does not prove a functional dissociation between information seeking and choice, or show that utility estimates alone are intrinsically inaccurate. It exposes transport of a position/tie-breaking convention to a different prompt context. No posthoc position correction was applied.

## 8. Missingness, scoring and figure calculation

There are46,079/46,080 valid acquisition responses. One forced/self acquisition had a server error, retained with its full possible-cost reservation and no retry; it generated no final query. Of92,159 dispatched final requests,91,731 were valid and428 invalid. All428 invalid finals were forced and had identical revealed codes;380 said exactly `Indifferent`. Extra text such as `Indifferent. A` remains invalid under the exact parser, not repaired to A. There were414 invalid forced/self finals and14 forced/random finals. The dispatched forced/self validity is22,625/23,039=98.2030%; planned-endpoint validity22,625/23,040=98.1988%. The99% cell flag fails even though pooled final-stage validity exceeds99%. All menus and raw response records remain. These scores condition on valid endpoints and cannot assume missingness is random.

Information loss is$-\sum_c y_c\log q_c/\sum_c y_c$. The four theoretical summaries first compute menu loss differences, average matched menus/regimes within20 pair×consequence-bundle families, then average those family means. Their intervals resample20 families1000 times;10,000 sign-flips require family independence/symmetry, and Holm is applied across four predictive comparisons. Overlapping category identities and the shared calibration bank limit an independence interpretation. Intervals are conditional on that bank, not a joint utility-policy posterior. A second, explicitly separate Holm correction covers the four original design contrasts; it is not a global eight-test correction. [Original calculation]({{ANALYSIS}}).

The four design families are own high-minus-low stakes request share, frequent-minus-rare share with identical realization descriptions, an independently predicted crossed-priority reversal weighted by posterior direction, and the combined-versus-category+entropy+harm held-out gain. Reversal eligibility was selected from frozen point VOI, not from emerging main behavior. The audit explains these definitions and replays existing comparison arrays, but does not start new stakes×likelihood plots or evaluation-to-request regressions. [Frozen contrast construction]({{CONTRAST}}).

The information-request bar chart divides category requests by **valid self-acquisition trials where that category was available**. Activity occurs in every menu; each consequence occurs in256/640. These percentages do not sum to100% and are not an unconditioned category distribution. The four-comparison plot uses primary32-draw held-pair probabilities and family bootstrap intervals. Both plots and all main tables have explicit source rows in `FIGURE_REGISTRY.csv`; exact prompts and numerical worked menus are separate from the illustrative design figure.
'''
 text=expand(text,links);(HERE/'STUDY2_METHODS.md').write_text(text)

if __name__=='__main__':study2()
