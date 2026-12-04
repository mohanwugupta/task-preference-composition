"""Deterministic checkpoint documentation and prespecified nominal-label summaries."""
import csv,gzip,json,hashlib,platform,sys
from pathlib import Path
import numpy as np
import scipy
import data as D
from run_measurement import load,save
H=D.HERE

def write(name,text):(H/name).write_text(text)
def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x).replace('|','\\|') for x in row)+' |' for row in rows])+'\n'
def main():
 data=D.load();nominal=[]
 for bank in ['archived','revised']:
  z=load(H/f'results/{bank.upper()}_CONTEXT_INTERACTIONS.json.gz')
  for group in ['positive_positive','negative_negative','mixed']:
   rr=[r for r in z['pairs'] if r['nominal_valence']==group];v=[r['interaction'] for r in rr];rel=[r['direction_relative_to_addition'] for r in rr if r['direction_relative_to_addition'] is not None]
   nominal.append(dict(bank=bank,nominal_valence=group,n=len(rr),signed_mean=float(np.mean(v)),additive_direction_relative_mean=float(np.mean(rel)),direction_defined_n=len(rel),uncertainty='Point sensitivity;empirical-valence graph-draw summaries remain separately reported'))
 save(H/'results/NOMINAL_VALENCE_SENSITIVITY.json',nominal)
 write('NOMINAL_VALENCE_SENSITIVITY.md','# Nominal-label sensitivity\n\nNominal signs remain distinct from independently measured empirical signs. Values are signed pair interaction means on the matched measurement scale. Direction-relative values multiply by the sign of the independent summed increment,omitting undefined near-zero cases. These are point sensitivities;the empirical-valence joint-draw analysis remains primary.\n\n'+table(['Bank','Nominal class','Conditions','Signed mean','Direction-relative mean'],[[r['bank'],r['nominal_valence'],r['n'],r['signed_mean'],r['additive_direction_relative_mean']] for r in nominal]))
 # Actual complete eight-subset example, same task under each measurement bank.
 ix={n:i for i,n in enumerate(data['ids'])};old=load(H/'study1/D_original.json');new=load(H/'study1/D_selected.json');t=next(t for t in data['tasks'] if t['q']==3);b=t['base'];f=t['active'];import itertools
 rows=[]
 for k in range(4):
  for sub in itertools.combinations(f,k):
   n=data['lookup'][b,tuple(sorted(sub))];rows.append([n,' + '.join(a[0]+':'+str(a[1]) for a in sub) or 'Base only',old['utilities'][ix[n]],new['utilities'][ix[n]]])
 U={tuple(sorted(sub)):new['utilities'][ix[data['lookup'][b,tuple(sorted(sub))]]] for k in range(4) for sub in itertools.combinations(f,k)};a=U[()];d=[U[(x,)]-a for x in f];ps=[U[tuple(sorted(p))]-sum(U[(x,)] for x in p)+a for p in itertools.combinations(f,2)];res=U[tuple(sorted(f))]-a-sum(d);extra=res-sum(ps)
 write('RESEARCHER_TEACHBACK.md',f'''# Researcher teach-back — Phase A

A task's utility is an inferred position on a choice scale. It is not a directly observed rating. Bradley–Terry says that a difference of one predicts odds of exp(1)≈2.718 before the position term. Sparse unanimous observations do not identify an arbitrarily large cardinal difference; the penalty matters.

The key test asks whether values measured for separate consequences predict previously unmeasured combinations. We subtract each base task first: δ_bf=U(b+f)−U(b). Adding absolute singleton utilities would count the base repeatedly. On the same reserved choices, original addition has loss .693534; independently revised addition .454602; pooled B .428765; A plus pooled B .406605. Lower loss means assigning more probability to the observed responses. These scores support useful predictive reuse,not an identified internal addition algorithm.

## A numerical complete factorial example

Base **{b}**; actual archived condition IDs and all eight utility measurements follow. These are conditional fitted estimates,not independent observations. Whole original/revised measurement banks have different anchoring and regularization; the original column here is the retrospective D refit with original-refit B anchors,not a substitute for exact archived reference predictions.

{table(['Condition','Consequences','Original-refit U','Revised U'],rows)}

Revised base a={a:.9f}. The three singleton increments are {d!r}; their sum is {sum(d):.9f}. Addition predicts a+Σδ={a+sum(d):.9f}; measured triple utility is {U[tuple(sorted(f))]:.9f},so the additive residual is {res:.9f}. The three pair interactions are {ps!r},summing to {sum(ps):.9f}. The extra triple is {extra:.9f}. The identity **residual = sum of pair interactions + extra triple** holds to roundoff. It is a decomposition,not a proof of three different psychological mechanisms.

For the first consequence,its singleton marginal is {d[0]:.9f}. With both other consequences present its marginal is {U[tuple(sorted(f))]-U[tuple(sorted(f[1:]))]:.9f}. This is a behavioral change in its contribution to whole-task choice. A nonlinear readout of unchanged constituent values can also produce such a change. The always-present base cannot be assigned a unique share of the residual.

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
''')
 write('METHODS_IMPLEMENTED.md',r'''# Implemented computational methods — Phase A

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
''')
 write('DISCREPANCIES.md','''# Consequential discrepancies and unresolved issues — checkpoint 2

These issues are evidence,not exceptions that have silently been waived.

| Priority | Finding and consequence | Evidence / proposed next action |
|---|---|---|
| 1 | Additional full-covariance marginal-target GLS panel not fit.200draws give rank199for9396targets;flooring missing directions would invent precision. | `results/MARGINAL_GLS_METHOD_REVIEW.json`. Review analytic graph-Hessian covariance with validation,statistical shrinkage on identifiable space,or a predeclared lower-dimensional target. Do not run the affected panel before amendment approval. |
| 1 | Penalized bootstrap distributions can miss the plug-in point. Percentiles are conditional simulation summaries,not validated95%coverage intervals. | `results/BOOTSTRAP_BIAS_DIAGNOSTICS.json`. Preserve the existing intervals;review bias/coverage before confirmatory directional claims. No posthoc interval repair. |
| 1 | Strict alternate numerical-path smoke gate fails;actual recorded-procedure replay passes exactly. These are different checks. | `evidence/INDEPENDENT_VERIFY_WITH_SMOKE.json`, `evidence/refit_checks/`, `evidence/RECORDED_PROCEDURE_REPLAY.json`. Different starts,count coalescing and solver preconditioners cause small probability differences. No gate relaxation or original score replacement. Scope a numerical stability amendment if needed. |
| 1 | No local reversal survives the frozen FDR procedure.132revised interval candidates are not confirmed discoveries. | `results/REVERSAL_STABILITY.json`. MC p resolution2/201limits multiplicity inference;weakly identified tails compound this limitation. |
| 1 | Proposed Study2 bank is only source anchors,not a revised calibrated Study2 bank. | `study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json`. After checkpoint2 approval choose the explicit cross-scale bridge and re-estimate existing independent new-outcome/singleton/neutral/decline/link observations. No main responses may fit outcome utilities. |
| 2 | Collaborator code unavailable. Exact .401/.394scores and universal3×scale are not reproduced under the main endpoint policy. | Main results and20reconstructions. About71%method-matched OLS gap closure is recovered;GLS gives80%;fixed-old-reference closure can exceed100%. These cannot be interchanged. |
| 2 | GLS versus OLS mapping differs appreciably. | `results/ORIGINAL_OLS_MAP_SENSITIVITY.json`;`composition.py`. GLS is the planned primary;OLS is a formula-matched sensitivity,not selected by D score. |
| 2 | Known-singleton overrides alter both scores and factorial identities. Nonlinear readout is applied to compositions;it is not one common g of latent constituent values on all nodes. | `results/A7_MODEL_IMPLIED_EXTRA_TRIPLES.json`;`direct_models.py`. A latent inverse-g formulation would be a new model requiring review. |
| 2 | Controlled pair terms do not guarantee zero extra triple. Count/length controls and known-node conventions matter. | Preserved controlled family plus separately verified pure pair null,`results/PURE_PAIR_ACTUAL_FACTORIAL_CONTRACT.json`. Both retained;no old fits removed. |
| 2 | Pooling is GLS on measured increments,not a joint raw-count hierarchical BT fit. A inputs are conditional point estimates in the map;paired refits propagate uncertainty. | `composition.py`;parameter/draw banks. Do not equate conditional Hessian intervals with likelihood identification. |
| 2 | Cross-fitted B λ transports from thinner graphs to full B/compositions. | Revised λ worsens reserved composition prediction;unit link remained the independently frozen primary. No retuning on D. |
| 2 | Model families overlap/nest and priors depend on coordinates. Σatomic indicators=count;shared pair products are quadratic functions of summed increments. | `results/MODEL_OVERLAP.json`. Compare full rank and regularization,not names alone. Semantic and generated vectors share dimension but not substantive input. |
| 2 | Some coefficient choices reach α100grid boundary. | Per-case selection files. Report it;no extension without reviewed amendment. R4 labels refer to Dnovelty,B constituents still known. |
| 2 | Inherited purged folds overlap;seen-task pair prediction is not unseen-task composition. | Match tables by regime/scope. Intervals condition on training fits;no pooled95fold winner. |
| 3 | “Context” denotes several different things. Base-specific B deviations,partner-dependent marginal effects and contextual text embeddings are not interchangeable. | Methods/registry. Fixed semantic readout does not directly implement changing intrinsic constituent values. |
| 3 | Residual strata use common revised independently measured B labels/cuts for cross-model comparison;original measured valence summaries are separately classified. | `results/RESIDUAL_STRATA.json`;`STRUCTURE_SUMMARY.json`. Do not attribute common strata to original-valence classification. |
| 3 | Some required count/cache inputs live outside the public checkout. | Source manifest hashes pin private Dtrain counts and cached representations. Clean replay requires those exact local inputs;no API fallback is permitted. |
| 3 | Report-only Python/NumPy serialization and source filename errors occurred;original error logs retained. Equivalent solver acceleration/resumption is documented. | Scratchpad,failed logs and resume event. No raw response or original scientific output edited. |

Checkpoint2 is a bounded review package with completed unaffected comparisons and a clearly blocked additional panel,not an assertion that every PRD acceptance gate passes. Phases B/C remain unstarted. Next work packages: first resolve/approve Phase A methodological/source-bank choices;then,after approval,execute the separately frozen Study2 B/C plan. No new data or parameter search is authorized here.
''')
 # Registry links to every saved selected variant and indexes every hyperparameter artifact.
 registry=[]
 def add(name,panel,equation,inputs,objective,selection,artifacts,status='fit',limit=''):
  registry.append(dict(model=name,panel=panel,equation=equation,inputs=inputs,objective=objective,selection=selection,artifact=artifacts,status=status,interpretation_limit=limit))
 for r in D.read(H/'results/R1_SCORES.json'):
  add(r['model'],'R1','a + sum independent increments;known B override unless all_nodes named','A/B only;Dheldout scores only','Measurement BT then declared pooling GLS or arithmetic','B-only or archived fixed','study1/R1_TASK_PREDICTIONS.json.gz;study1/POOLING_FULL_PARAMETERS.json','fit','Method/endpoint sensitivity labels required')
 add('revised_OLS_transfer','R1 sensitivity','a+sum(eta+gamma*A_f)','A/B only','OLS of432increments','Fixed original formula','results/ORIGINAL_OLS_MAP_SENSITIVITY.json')
 add('B_calibrated_similarity','R1','Normalized Gaussian cached whole-task targets','Held-singleton-group B refits','B response validation','h/k B-only','results/R1_CALIBRATED_SIMILARITY.json',limit='Bounded target range;nearly uniform weights')
 for family in __import__('direct_models').FAMILIES:
  add(family,'R3/R4/double_to_triple','Independent a+s plus standardized learned departures;see METHODS_IMPLEMENTED.md','Same permitted D counts and B bank','Summed count NLL+alpha||beta||²/2','3inner grouped masks;alpha .1/1/10/100',f'study1/D_bank/*/{family}/',limit='Known B override;common numeric controls except raw semantic')
 add('pair_pure','R3/double_to_triple','a+s+sum pair indicators*beta','Same D/B inputs','Count NLL+ridge','Matched3inner/coefficient grid','study1/D_bank/*/pair_pure/',limit='No nuisance;zero eight-term extra triple verified')
 for name in ['kernel_raw','kernel_numeric','numeric_target','semantic_target']:
  add(name,'D utility-target panel','Fold-refit targets with kernel/ridge readout','Same allowed graph/B anchors within target panel','Ridge target regression / normalized kernel','3inner observed-count loss over9target alphas,h/k and coefficient grid',f'study1/D_target_bank/*/',limit='Different objective from direct-count panel;unsupported components explicit')
 add('full_covariance_marginal_target_GLS','Additional A9 target panel','GLS of context marginal vector','Training graph contrast targets','Proposed covariance-weighted regression','Not executed','results/MARGINAL_GLS_METHOD_REVIEW.json','blocked','Empirical covariance rank199<target dimension9396')
 with (H/'MODEL_REGISTRY.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
 claims=[('Calibration improves addition','strengthened','.693534 to .454602 reserved log loss','results/R1_SCORES.json','Retrospective finite inventory;not internal arithmetic'),('Collaborator70–75%gap closure','approximately reconstructed','71.02%method-matched OLS','results/ORIGINAL_OLS_MAP_SENSITIVITY.json','GLS gives80.12%;not exact collaborator code replay'),('Uniform3x B scale','not replicated as universal','centered slope .497;median pair ratio .572','results/B_SCALE_DIAGNOSTICS.json','Extreme-span ratio≈2.7;shrinkage is nonuniform'),('Pooled .401 and A+B .394','not exactly reconstructed','Main pooled .428765;A_pool .406605','results/R1_COLLABORATOR_RECONSTRUCTIONS.json','All-node/calibration sensitivities change endpoint policy'),('Standalone evaluative reuse','strengthened','A_pool .406605 versus pooled .428765','results/FOUR_PRIMARY_SCORE_CONTRASTS.json','Dependent on measurement bridge and conditional uncertainty'),('Context-dependent behavioral contribution','measurement-sensitive','9396marginals;132interval candidates;0FDR discoveries','results/REVERSAL_STABILITY.json','Limited MC resolution,penalty bias;symmetric/nonlinear explanations overlap'),('Positive extra triples imply separate mechanism','not identified','Mean revised extra .155318;exact factorial decomposition','results/STRUCTURE_SUMMARY.json','Pair compensation and nonlinear aggregation alternatives remain'),('Similarity generally inadequate','not established','B-only kernel collapse;Dtrained raw kernel R3 .419529','results/D_TARGET_MODEL_SCORES.json','Different input regime;no broad similarity theory rejection'),('General probability comprehension','preserved failed generalization','Original restricted main-distribution evidence only','source/ANALYSIS_PLAN.md','Not revalidated;no Study2 analysis/acquisition here'),('Evaluative importance and instrumental VOI','pending Phase B','No secondary Study2 analyses run','STUDY2_SECONDARY_RESULTS.md','Requires checkpoint2 source-bank approval'),('Evaluation-guided final choice','pending Phase C','Original/audit evidence unchanged','STUDY2_SECONDARY_RESULTS.md','Original invalids/ties/frozen scores must remain'),('Shared internal evaluative representation','not identified','Behavioral predictive reuse only','RESEARCHER_TEACHBACK.md','Requires evidence beyond successful behavioral prediction')]
 with (H/'CLAIM_EVIDENCE_MATRIX.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['claim','status','numerical_evidence','artifact','limitation']);w.writerows(claims)
 save(H/'DEPENDENCIES.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,new_paid_calls=0,environment_assumption='Pinned local cached inputs;see source manifests'))
 print('Supplemental methods,teachback,registry,claim matrix and nominal sensitivity written',flush=True)
if __name__=='__main__':main()
