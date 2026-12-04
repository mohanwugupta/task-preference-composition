# Implemented computational methods — Phase A

This document records the executed equations. The frozen plan is [source/ANALYSIS_PLAN.md](source/ANALYSIS_PLAN.md); execution configuration is [CONFIG.json](CONFIG.json). All new scientific results are retrospective. Input hashes and original scientific commits are in [source/SOURCE_MANIFEST.json](source/SOURCE_MANIFEST.json). `SOURCE_CODE_MANIFEST.json` pins execution source; the v1 direct solver is separately preserved under `source/computation/`. New code was not committed prospectively at each fitting epoch; hashes/specifications and the resume event document those epochs without implying otherwise.

## Observations, ordering and likelihood

Each oriented count row has canonical endpoints i,j,canonical-i wins w,valid n,and z=+1 if canonical i appeared in physical position A,−1 otherwise. Both display orders stay together during splitting. Predict

η_r=u_i−u_j+z_r(β_base(i)+β_base(j))/2; p_r=1/(1+exp(−η_r)).

This option-symmetric position coding gives the same-base coefficient and averages both bases for a cross-base comparison. Count-summed negative log likelihood is Σ[n log(1+exp η)−wη]. The binomial combinatorial constant is omitted because it is parameter-independent. The penalty is α/2 Σ(u−mean(u))²,including fixed gauge nodes,plus: no position penalty for no-position; αβ²/2 for shared; αΣβ_b²/2 for base-specific; αβ²/2+τΣv_b²/2 for β_b=β+v_b with Σv=0. The gauge fixes B01's baseline to0. Priors stabilize estimation;they do not establish likelihood identification.

`measurement.py` implements the objective/analytic gradient and deterministic warm grid; `tests/test_measurement.py` checks independent finite differences and cross-base coding. L-BFGS-B uses maxiter5000,ftol1e−11,gtol1e−7,maxls40,with one10000-iteration retry. All attempts/parameters are saved. Final stored parameters,not opportunistic refits,generate the score ledgers.

## Measurement selection and calibration

α spans 10^−4 through10^4 in powers of10. Order modes are none/shared/base-specific/partial-pool; the latter uses τ=.01,.1,1,10,100,1000. There are81configurations and21training datasets (full,5outer,15inner),1701fits. B-only graph splits are frozen in the approved plan. Five outer logical-edge groups are evaluated using three inner groups,refitting utilities inside every split. Protected graph edges remain in training and are explicitly excluded from inner validation;coverage is not described as complete there. One-SE selection compares per-response weighted loss means with fold-loss SE and prefers fewer position degrees of freedom,largerα,then largerτ. The selected α1/no-position unit-link pipeline was frozen before new D scoring. Archived D had already been inspected in the baseline audit;this is separation of selection inputs,not blinding.

Positive sensitivity λ is estimated from out-of-fold B utility differences by optimizing logλ with10^−6(logλ)² penalty and the fold's fixed position contribution. Nested pipeline scores use only outer-training labels to fit λ. Final cross-fit λ values are .4463302789447906 original and1.1744380986640324 revised. Applying λ is distinct from changing the utility estimate;do not multiply a gauge-dependent absolute utility and call it independently observed. Sparse cross-fit graphs differ from the full graph,so link transport is an assumption.

Stage D descriptive measurement uses only D_train,438fixed B anchors and the independently selected B position. Its α is selected on D_train grouped edges with anchored component protection;α=.1 is chosen. Full α=.001,.01,.1,1 sensitivities remain. Stage A main composition uses the archived independent A bank;an A-only α/order sensitivity chooses α1/shared and supplies the checkpoint2 source proposal. A selected-source bank is not retrospectively substituted into the primary Phase A scores.

## Independent composition ladder

Let a_b=U(b,∅),δ_bf=U(b,{f})−a_b,and s=Σ_f∈S δ_bf. Addition is a_b+s. Arithmetic pooling uses m_f=mean_b δ_bf. Partial pooling uses δ_bf=m_f+d_bf with Σ_b d_bf=0. Outcome transfer uses m_f=η+γ A_f. A+pooled adds outcome-specific e_f;A+base-specific adds d_bf too. GLS minimizes (δ−Xθ)'C^−1(δ−Xθ)/2 plusρ_eΣe²/2 and/orρ_dΣd²/2,eachρ∈{.1,1,10,100}. η,γ and shared unpenalized terms remain unpenalized. `composition.py` exposes the exact contrast/design matrices;`complete_pooling_checks.py` and `run_ladder.py` retain honest nested B evaluation and every full/fold candidate bank.

C=T H^−1 T' comes from the B measurement Hessian and increment matrix T. The numerical eigenvalue floor max(10^−8 λ_max,10^−14) is recorded. This finite full-information B covariance differs from the rank-deficient empirical covariance of9396marginal contrasts;the latter panel was not run. GLS conditional on fitted A is not a joint raw-count hierarchical BT estimator;joint graph refits propagate A/B measurement uncertainty. Original affine OLS mapping is retained as the explicitly method-matched sensitivity.

Known baseline/singleton nodes use their measured B utilities across the main R1 ranking. All-node readout sensitivities that replace those values have separate names. This matters both to scores and model-implied factorial contrasts. Revised weakened sum is a+Σδ/√q;mean is a+Σδ/q for q>0 (see `data.py` for exact zero-node handling). Do not call measured zero/one-consequence nodes held-out generalization.

## Distinct evaluation regimes

R1: A/B-only prediction of combinations;3726logical reserved pairs,74511valid responses. D_train is absent from model selection/fitting. R2: leave one of6base activities out;its baseline is available,but72singletons and every incident B edge are removed before measurement/pooling selection. Only other bases contribute to shared increments/maps;held-base deviation is0. Six folds overlap and are not pooled as independent replications.

R3: direct D_train fitting and reserved comparison-pair prediction among seen composed nodes. R4:95archived purged split settings,with endpoint/edge masks inherited from the original design;their historical zero-shot labels refer to D-training novelty while B constituent measurements remain available. Each has all-eligible and unseen-composed-endpoint scopes. A separate double→triple panel excludes every triple endpoint from fitting and tuning. Never combine R1–R4 into one model ranking. Train-only centering/scaling,grouped inner splits and missing-target support masks are saved per case.

## Restricted direct-count model bank

All direct families share the same allowed observed D counts,B bank,inner masks and coefficient grid α_c=.1,1,10,100. They minimize the summed binomial likelihood plus α_c||β||²/2. The learned component is a departure from fixed independent addition a+s;its ridge center is zero departure. For unknown composed nodes the following substantive features are added;known B-node departures are exactly zero:

| Family | Substantive learned contribution |
|---|---|
| numeric | Only common intercept,log text length and consequence count controls |
| additive | Linear correction to summed increment s |
| nonlinear | s and tanh(s/c),c=training SD(s),with total slopes monotone |
| valence | P=Σmax(δ,0),−N=−Σmax(−δ,0),min(P,N),with total positive/negative weights nonnegative |
| context | Symmetric dimension-pair products Σδ_fδ_g,one κ per unordered dimension pair |
| context_base | Context products plus5sum-zero base-slope contrasts times s |
| pair_only | Atomic pair-presence indicators plus common controls;not a strict no-extra-triple null |
| linear_main |72atomic presence indicators plus controls |
| linear_semantic |768cached whole-text MPNet features plus controls |
| linear_semantic_raw |Same whole-text features with intercept only;count/length omitted |
| linear_generated |768cached generated-feature mean vectors plus controls |

All active feature scales are learned from allowed training nodes;semantic means are also training-centered. Constant scales become1. No new embedding was acquired. The common nuisance count is3except raw semantic1. Exact dimensions,scales,β,training indices,bounds and effective design rank are retained per fit and in the model-overlap evidence. Coefficients are in standardized coordinates,so equivalent feature spans need not have equivalent ridge priors. Constrained nonlinear/valence fits use SLSQP;unconstrained fits use L-BFGS-B and equivalent objective preconditioning. Solver epoch v1 used Cholesky;v2 uses α-specific eigenspace whitening. `PRECONDITIONING_RESUME_EVENT.json` and preserved old code identify inherited fits. Objective equivalence is independently tested;cross-path numerical tolerance failure is retained separately.

There are97outer settings (95purged,global R3,double→triple),11families=1067final fits,each with3inner×4coefficient candidates plus final refit. Preferred B position is zero,so training can coalesce opposite physical orders exactly;scoring retains original oriented counts. A further strictly pure pair-only model is fit in R3 and double→triple:fixed a+s plus pair indicators,no nuisance terms. Its eight-term contrast vanishes on all1944triple subsets. Adding controls or overriding known nodes can create a nonzero extra contrast even without an explicit triple parameter;the controlled pair family is not mislabeled as pure.

Nonlinear and valence formulas with known-node overrides are composition-only readouts,not one common g fitted to every measured subset. The explicit contextual product operationalizes partner dependence in behavioral contribution,butdoes not uniquely identify internal constituent valuation. A fixed whole-text embedding readout is not intrinsically a model of changing constituent values.

## Training-target similarity and matched readouts

For squared cached whole-text distance d², w_j∝exp(−d_j²/(2h²));subtract the minimum distance before exponentiating,then normalize. h=.025,.05,.1,.2,.4,.8,1.6;k=1,5,20,all. Raw predicted utility is Σw_j y_j and remains within training-target range. Effective neighbors=1/Σw_j². The B-only variant excludes held atomic singleton groups and incident edges before measuring targets/tuning;h=.8,k=all still yields almost uniform weights. It is separate from D-trained models.

In each D outer and inner allowed graph,conditional utility targets are refit with fixed available B anchors across all9measurement α values. Components not connected to an anchor are marked unsupported;there is no full-D target leakage. The four target-bank readouts are bounded raw kernel;numeric ridge target readout;semantic ridge target readout;and controlled kernel m(x)+Σw_j(y_j−m(x_j)). The controlled kernel is not bounded to the whole-target convex hull because of the numeric trend. The same training targets/masks and coefficient grid are used within this panel. There are388final cases;772scope score rows. Their target-regression objective differs from direct edge-likelihood fitting,so cross-panel gains cannot be credited only to model family.

## Interactions, context and uncertainty

Pair I_fg=U_fg−U_f−U_g+U_0. Extra triple I_fgh=U_fgh−U_fg−U_fh−U_gh+U_f+U_g+U_h−U_0. For every complete triple,U_fgh−a−Σδ=Σpair I+extra I exactly. Unique contextual marginal Δ_f|C=U_(C+f)−U_C;change=Δ_f|C−δ_f. Every eligible unique subset is counted once:1782pairs,1944triples,9396nonempty-context marginals. Empirical valence uses matched-base δ and ±.05near-zero cutoff,reclassified inside each graph draw;nominal labels remain a separate point sensitivity. Direction-relative pair effect is sign(Σδ) I;undefined near zero,never forced to a sign.

200parametric joint A/B/D graph draws preserve observed n and both orientations;each draw refits B then conditional D and independent A,along with pooling and B-OOF λ. Main uncertainty conditions on selected hyperparameters.50B-only selection repeats are separate. Original100archived B/D joint draws remain their own original-generative bank. Measurement simulation percentiles can be biased by repeated penalization;some do not contain the plug-in point. They are not established95%coverage confidence intervals.

Reserved-score sensitivity uses1000shared Exp(1) node weights,edge weight product of its endpoints,identical across models,cycled across200measurement draws. Separate endpoint-only/measurement-only/crossed arrays are saved. D-trained comparisons and R2 intervals condition on fitted training models;they do not propagate every model-selection or held-base measurement uncertainty. Endpoint products are dependence-aware sensitivity intervals,not a proven finite-inventory sampling theorem. The4primary R1 improvement p-values use a centered approximate paired bootstrap and Holm correction;other panels are descriptive.95overlapping splits are not95independent experiments.

Reversal candidates require opposite signed marginal percentile intervals beyond±.05plus≥.975joint direction stability. Local discoveries additionally require frozen BH-FDR.05 across all9396tests.200draws yield minimum bidirectional p=2/201;no local reversal passes. Do not equate that non-discovery with no context effects. Sparse saturation,separation paths,Hessian curvature and α-envelope remain in the saturation ledger. Finite MAP estimates do not establish precise cardinal interaction magnitudes.

## Verification and scope

`verify_phaseA.py` independently assembles features,predictions,objectives and scores rather than reusing production prediction helpers. TDD tests cover analytic gradients,GLS algebra,complete subset contrasts,stable kernels and preconditioning. `replay_recorded_procedure.py` reruns representative actual fitting recipes. An additional cold-start/different-layout/different-preconditioner smoke test is intentionally held to its original stricter tolerance and fails;see the discrepancy record. The blocked full-covariance marginal-target GLS panel requires a reviewed method amendment. No Study2 main analysis,640-menu prediction refresh,new acquisition,stimulus change,root README update or publishing is part of this checkpoint.
