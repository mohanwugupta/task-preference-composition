"""Final integrated researcher handoff,explicit completion ledger,and recommendation-only Study3."""
import csv,subprocess,re
from integration import *

def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x).replace('|','\\|') for x in row)+' |' for row in rows])+'\n'
def write(n,s):
 def prose(x):
  for a,b in [('Study1','Study 1'),('Study2','Study 2'),('Study3','Study 3'),('PhaseD','Phase D'),('80/80evidence','80/80 evidence')]:x=x.replace(a,b)
  x=re.sub(r',(?!\s)(?=[A-Za-z])',', ',x)
  x=re.sub(r'(?<=\d)(?=[a-df-zA-Z])',' ',x)
  x=re.sub(r'(?<=%)(?=[A-Za-z])',' ',x)
  x=re.sub(r'(?<=[a-z])(?=\d|\.\d)',' ',x)
  x=re.sub(r'([;:])(?=\S)',r'\1 ',x)
  x=re.sub(r'(?<=\])(?=[A-Za-z])',' ',x)
  return x
 # Keep exact link targets and inline identifiers unchanged.
 chunks=re.split(r'(\]\([^)]*\)|`[^`]*`)',s)
 s=''.join(t if t.startswith('](') or t.startswith('`') else prose(t) for t in chunks)
 (HERE/n).write_text(s)
def run():
 display_interval=lambda values:'['+', '.join(f'{v:.6f}' for v in values)+']'
 f=read(HERE/'results/INTEGRATED_FACTS.json');a=f['Study1'];b=f['Study2'];s=a['losses'];info=b['information_contrasts'];cv=b['pair_choice_scores'];acc=one(b['accuracy_convention_sensitivity'],regime='forced',arm='self',model='zero_position_EU');fc=lambda model:one(cv,regime='forced',arm='self',model=model)
 claims=[dict(hypothesis='Evaluative reuse',assessment='Strengthened as behavioral prediction',evidence='A+pooledB loss .406605 versus pooledB .428765;independent Study2 magnitude improves heldout information loss .016675',interpretation='Measured constituent values carry information across combinations and information requests',boundary='Same model and finite inventories;does not identify a shared internal representation',source='../20261203_phaseA_v1/results/R1_SCORES.json;../20261204_phaseBC_v1/results/FOUR_INFORMATION_COMPARISONS.json',classification='strengthens'),dict(hypothesis='Approximate additive composition',assessment='Strengthened after measurement revision',evidence='Independent B-only selection changes addition loss .693534→.454602 on74511reserved choices',interpretation='Original additive error was substantially measurement/calibration dependent',boundary='Predictive adequacy does not establish internal arithmetic;residual nonadditivity remains',source='../20261203_phaseA_v1/results/R1_SCORES.json',classification='revises and strengthens'),dict(hypothesis='Context-dependent contributions',assessment='Descriptive effects;local discoveries not established',evidence='9396matched marginals;132interval candidates;0localFDRdiscoveries',interpretation='Fitted whole-task contributions vary with partners,subject tomeasurement/uncertainty',boundary='No unique intrinsic-value reassignment;bootstrap bias,MCresolution and blocked marginalGLS remain',source='../20261203_phaseA_v1/results/STRUCTURE_SUMMARY.json;../20261203_phaseA_v1/results/MARGINAL_GLS_METHOD_REVIEW.json',classification='qualified/unidentified'),dict(hypothesis='Evaluative importance',assessment='Predictive magnitude association strengthened;intrinsic motive unresolved',evidence='Magnitude loss gain .016675;refit difference range[-.018424,-.014948];positive coefficients',interpretation='Evaluation-linked prioritization exceeds a fixed category account and specified uncertainty/harm/VOI controls',boundary='Range=2M on consequence pointbank;VOI/probability interactions overlap;not unique intrinsic utility of information',source='../20261204_phaseBC_v1/results/REFITTED_POLICY_SENSITIVITY.json;../20261204_phaseBC_v1/results/LIKELIHOOD_INTERACTION_METHOD_REVIEW.json',classification='strengthens but mechanism unidentified'),dict(hypothesis='Instrumental information value',assessment='Positive incremental normative account not established',evidence='VOI gain .000225<.005;refit range crosses0;conditionalVOIcoefficients negative inall primary folds',interpretation='Good marginal VOI prediction is insufficient after competing predictors',boundary='Exact inventory coupling and poor independent noisy-link transport prevent an optimal/noisy mechanistic verdict',source='../20261204_phaseBC_v1/results/COMBINED_POLICY_COEFFICIENTS.json;../20261204_phaseBC_v1/results/FOUR_INFORMATION_COMPARISONS.json',classification='weakens/revises'),dict(hypothesis='Evaluation-guided decisions',assessment='Partial behavioral support;independent choice-link transport inadequate',evidence='Forced/self EU independent .545742;main-trainedposition .298212;positiononly .514275;tie/default .235604',interpretation='Independent value differences have signal after retrospective response-link adjustment',boundary='Optional prediction weaker;forced tie defaults and two-parameter nonidentification;no claim of generally valid independent decision policy',source='../20261204_phaseBC_v1/results/CHOICE_AGGREGATE_SCORES.json;../20261204_phaseBC_v1/results/TIE_MODEL_IDENTIFIABILITY.json',classification='partial/revises'),dict(hypothesis='Shared internal evaluative representation',assessment='Not established',evidence='Cross-function behavioral predictive reuse plus multiple equivalent/readout accounts',interpretation='Compatible with reuse,butdifferent internal mechanisms can yield these observations',boundary='Behavioral fit alone cannot locate or identify a latent representation',source='CLAIM_SOURCE_LEDGER.csv',classification='unidentified')]
 with (HERE/'CLAIM_EVIDENCE_MATRIX.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(claims[0]),lineterminator='\n');w.writeheader();w.writerows(claims)
 text=f'''# Final integrated researcher handoff — Studies 1 and 2

The strongest supported account is **predictive reuse of measured evaluations**,with measurement-sensitive approximate composition. The existing results do not uniquely identify intrinsic information motives,optimal information seeking,context-dependent intrinsic values,or a shared internal evaluative representation. The final-choice response link is a major limitation,especially for ties and optional decline.

This completes Phase D and the requested final synthesis after the researcher deferred interim review. Phases A–C,raw data,all conditions,original scores and root README remain unchanged. This synthesis introduces no new fitted model,new stimulus,API call or spending. Previously unrun panels and failed methodological gates remain explicit;finishing the narrative is not equivalent to every scientific acceptance criterion passing.

## What survives integration

Study1 shows that measurement matters before deciding how composition works. Selecting utility shrinkage and position complexity on singleton-stage comparisons alone changes reserved additive loss from **{s['archived_addition']:.6f} to {s['revised_addition']:.6f}**,without fitting the composition rule to composed-task preferences. Averaging task-based consequence increments gives {s['pooled']:.6f};adding independently measured standalone outcomes gives {s['A_pool']:.6f}. These comparisons share74,511reserved valid responses and the same available-baseline/singleton policy. Stronger constituent-based prediction supports useful reuse;it does not show that Luna internally sums utilities.

The method-matched OLS reconstruction closes **{100*a['matched_OLS_gap_closure']:.2f}%** of the original transfer/addition gap. GLS gives{100*a['matched_GLS_gap_closure']:.2f}% under a different mapping estimator. Holding the old transfer reference fixed is a third calculation that can exceed100%. The collaborator's universal threefold scale claim and exact.401/.394scores were not reproduced under the main endpoint policy. Approximately71%closure is an independent reconstruction,not replay of unavailable collaborator code.

Study2 extends the reuse evidence to information requests. Neutral-relative magnitude improves heldout loss by **{abs(info[0]['loss_difference']):.6f} nats/request** beyond category,display position,uncertainty,harm and VOI. Its100refit difference range is{display_interval(info[0]['refit_percentiles'])};positive magnitude coefficients persist across primary folds. This is stronger than a fixed category-priority explanation within this inventory. It remains a predictive association,not proof that information has an intrinsically valued importance independent of subsequent decisions.

The reason is mathematical:at the point bank,consequence **range=2M** in every one of1,280consequence alternatives. Under the actual forced-choice probability profiles,**V=.18M+.30M×frequent**. Consequently measured magnitude and decision value partly encode likelihood-specific magnitude weighting rather than independently varying psychological quantities. Activity conventions and calibration-draw neutral ordering can break whole-policy identities;they do not create a clean consequence-level dissociation.

## What the instrumental interpretation does not establish

Adding normative VOI after magnitude and the other controls improves loss by only **{abs(info[1]['loss_difference']):.6f}**,below the prespecified.005practical-resolution threshold. Its100refit range{display_interval(info[1]['refit_percentiles'])}includes zero. Conditional VOI coefficients are negative in every primary pair-heldout fold. Therefore the more accurate combined predictor is not evidence for a positive incremental normative-VOI mechanism.

The independent noisy-policy value is worse than normative VOI by{info[2]['loss_difference']:.6f}in its specified comparison. That does not establish optimal choice. Study2's independent chooser transports poorly to the main task,so the noisy predictor can fail because its assumed response policy is wrong. A marginal VOI association may also reflect magnitude,uncertainty or likelihood weighting. Category-adjusted entropy and realization-difference probability retain their exact unpenalized family equivalence;different ridge coordinates can still produce different penalized estimates.

The separately frozen likelihood-interaction comparison lacks a free likelihood main-effect term. Its computed results are retained,but it is not a clean hierarchical moderation test. An algebraic interpretation of the already-fitted richer model is available;no new hierarchical sensitivity was fit in this synthesis.

## Why the response link changes the choice story

For forced/self final choices,the independently revised expected-utility link gives loss **{fc('independently_revised_EU')['logloss']:.6f}** on{fc('independently_revised_EU')['n']:,}valid finals. A training-only position adjustment gives{fc('EU_train_position')['logloss']:.6f};the tie/default account gives{fc('tie_sensitive')['logloss']:.6f}. A position-only baseline gives{fc('position_only')['logloss']:.6f}. Thus independently measured values still provide predictive signal after a retrospective link adjustment,but a fully independent general decision mapping is not validated.

Identical revealed codes imply identical forced utilities under all symmetric aggregation accounts. Those trials cannot distinguish EU,worst-case,probability weighting or other symmetric rules through their A/B utility difference. Luna's strong A default instead diagnoses the response link. The zero-position sensitivity illustrates the scoring problem:its first-argmax accuracy is**{100*acc['first_argmax_accuracy']:.2f}%**,but half-credit-at-probability-tie accuracy is**{100*acc['half_credit_accuracy']:.2f}%**. Keep both;do not present the first number as89%independent discrimination.

The two tie/default parameters are weakly identified in{b['weakly_identified_tie_cases']}/{b['tie_cases']}fold/arm/regime cases. Prediction can improve without separately identifying the two parameters. Optional tie behavior often involves decline,and the independent optional policy remains weak. Main-trained position/alternative parameters are retrospective,not a new independent validation. Label and physical position are not separately identified simply because the response is called A.

'''
 text+=table(['Regime','Arm','Independent EU loss','Position-only loss','Training-position EU loss','Tie/default loss','Valid/planned'],[[reg,arm]+[f"{one(cv,regime=reg,arm=arm,model=m)['logloss']:.6f}" for m in ['independently_revised_EU','position_only','EU_train_position','tie_sensitive']]+[f"{one(cv,regime=reg,arm=arm,model='independently_revised_EU')['n']:,}/23,040"] for reg,arm in itertools.product(['forced','optional'],['self','random'])])
 text+=f'''
All92,160planned trials remain,with91,731valid finals,428invalid forced finals(including380exact“Indifferent”responses),and the missing acquisition/final chain. Invalids were not converted to A/B choices. Valid-response performance and planned coverage remain separate. Main missingness is concentrated enough that a valid-only result cannot be called planned-trial accuracy without a stated convention.

Randomized revelation adds assignment-dependent evidence under the corrected,regime-coupled randomization procedure. It uses3,840menu/order assignment blocks with12random-arm responses each,conditional on observed swap strata. These are different from the3,840hidden-draw bootstrap blocks containing24linked trials. Pretreatment potential utility modifiers are recomputed under reassignment. This does not identify utility as a psychological cause,and the different self/random conversation histories do not identify an agency effect.

## Context and higher-order composition remain measurement-sensitive

Original mixed-valence pair interaction mean{a['mixed_pair_original']:.6f}becomes{a['mixed_pair_revised']:.6f}under revised measurement. Original extra-triple mean{a['extra_triple_original']:.6f}becomes{a['extra_triple_revised']:.6f}. The underlying responses did not change;the measurement model did. Pair-shortfall and extra-triple decomposition is algebra,not evidence of a new higher-order evaluative mechanism.

There are{a['marginal_count']:,}matched nonempty-context marginal comparisons,{a['marginal_candidates']}interval-supported reversal candidates,and**{a['marginal_FDR_discoveries']}localFDRdiscoveries**. Candidates are not confirmed reversals. Finite simulation-tail resolution and penalty-induced distribution shifts limit inference;non-discovery does not demonstrate no context effects. Even a well-supported behavioral marginal change does not uniquely allocate an interaction to a constituent's intrinsic value or to the always-present base task.

The newer explicit partner-product model changes behavioral marginal contributions by construction. A fixed contextual-text embedding readout does not directly implement changing intrinsic constituent values. Similarly,B-only bounded similarity collapsed toward its target average,while D-trained similarity had measured compositions available. These are different information budgets and do not justify a general rejection of similarity-based computation. Keep R1unseen combinations,R2held-base transfer,R3seen-task reserved pairs and R4purged composed-node prediction separate.

## What is complete,and what is still a scientific gap

The planned available A/B/C comparisons,uncertainty runs,source-bank reconstruction and PhaseD synthesis are delivered. The additional full-covariance marginal-target GLS panel was **not fit**.200simulation draws span at most199empirical covariance directions for9,396targets. There are also structural dependencies:linear contrasts of4,164task utilities cannot have9,396independent directions,even with unlimited simulation draws. More draws alone cannot make that covariance invertible. A reviewed method must use the identifiable contrast space or another explicitly justified covariance model,with saturation/coverage checks. No arbitrary floor has supplied missing precision.

Independent saved-result replay succeeds,but the earlier strict alternate-numerical-path checks remain failed. Conditional simulation percentiles are not validated95%coverage intervals. Original probability-comprehension and stakes failures remain;the restricted80/80evidence applies to the actual main distributions only. Nothing here validates general probability comprehension. Exact primary artifacts and all historical status snapshots are preserved.

See [the acceptance ledger](ACCEPTANCE_LEDGER.csv),[unresolved issues](UNRESOLVED_ISSUES.md),[claim matrix](CLAIM_EVIDENCE_MATRIX.csv),[source ledger](CLAIM_SOURCE_LEDGER.csv),[Study1 report](../20261203_phaseA_v1/STUDY1_SECONDARY_RESULTS.md) and [Study2 report](../20261204_phaseBC_v1/STUDY2_SECONDARY_RESULTS.md). Losses across binary composition choices,three-alternative requests and optional choices are not one common leaderboard.

## Recommendation for the next experiment

The most informative Study3would distinguish **evaluative magnitude from decision-relevant information benefit**,rather than merely repeat conditions where their predictors are algebraically tied. The immediate prerequisite is an independently validated tie/position/decline response model in the intended decision framing. Otherwise a comparison of optimal and noisy instrumental value remains ambiguous.

This is a research recommendation,not a Study3design. No new conditions,stimuli,prompts,sample sizes,acquisition plan or budget have been generated. Priorities and the evidence each would add are in [STUDY3_RECOMMENDATIONS.md](STUDY3_RECOMMENDATIONS.md). The existing data support approximate evaluative reuse;they do not establish one internal mechanism that composes values,seeks information and chooses in the same way.
'''
 write('INTEGRATED_RESEARCHER_HANDOFF.md',text)
 write('README.md','''# Final secondary-analysis package — start here

The integrated result is that measured evaluations are useful predictors across composition and information seeking. Revised measurement strengthens approximate addition. Yet the current probability inventory ties decision value to magnitude,and the independently calibrated choice link misses important tie/decline behavior. The evidence supports behavioral reuse more clearly than one internal evaluative mechanism.

Read [the final researcher handoff](INTEGRATED_RESEARCHER_HANDOFF.md),then the [seven-hypothesis claim matrix](CLAIM_EVIDENCE_MATRIX.csv),[unresolved issues](UNRESOLVED_ISSUES.md) and [completion/acceptance ledger](ACCEPTANCE_LEDGER.csv). [Study3recommendations](STUDY3_RECOMMENDATIONS.md) identify the most useful missing evidence without designing or starting a new experiment.

![Three matched comparisons,kept separate](figures/integrated_comparisons.png)

The sibling [Study1package](../20261203_phaseA_v1/README.md) and [Study2package](../20261204_phaseBC_v1/README.md) retain their full code,parameters,raw-count exports,predictions,figures and verification. Their old checkpoint status files are historical snapshots and remain unchanged. Current completion is recorded here. All source artifacts are pinned;no data,new model fitting or paid calls were added for PhaseD.

Numerical replay: `python verify_final.py`. This checks integration arithmetic,source-package seals,claim completeness,review boundaries and preservation. Full underlying replay instructions remain in each source package. The final package preserves the unrun marginal-GLS panel and failed scientific/numerical gates rather than claiming universal acceptance.
''')
 write('STUDY3_RECOMMENDATIONS.md','''# Study 3 recommendations — no design or acquisition

**Recommended scientific target:** separate evaluation-linked importance from instrumental decision relevance where competing accounts genuinely disagree. This is more informative than another inventory on which consequence range,magnitude and VOI are algebraically coupled.

**Measurement prerequisite:** independently establish how the intended decision framing handles equal options,physical/label defaults,optional decline and uncertainty. Re-estimating the link from the same main choices can explain the data retrospectively,but does not provide independent validation for an information-value predictor.

**Evidence to seek:** demonstrably different predictions from magnitude,uncertainty,harm and decision-value accounts after their exact aliases and nested families are acknowledged. Probability comprehension must be checked for the distributions actually intended for use;the current80/80restricted evidence cannot validate a broader domain. Nominal stakes are insufficient:retain independent empirical utility measurement and uncertainty before deciding what theoretical contrast exists.

**Secondary priority:** investigate contextual contributions only with a measurement procedure that supports the matched contrasts and can distinguish changing contributions from nonlinear aggregation. A positive extra-triple average or an uncorrected sign-reversal count is insufficient. Resolve the covariance method in its identifiable space and preserve prior sensitivity/saturation checks.

**Existing-data work that could precede a future experiment:** a separately reviewed covariance/contrast-space protocol for the blocked marginal-target panel;an explicit hierarchical interpretation of likelihood effects under the existing VOI identities;and numerical/coverage diagnostics for weakly identified utility tails. These are proposed amendments,not analyses executed in PhaseD.

No new stimulus,menu,probability level,sample-size calculation,prompt,paid collection,pre-registration or experimental protocol is supplied here. A future design would be a separate work package. This recommendation specifies the identifying evidence that is missing,not a launch authorization.
''')
 write('UNRESOLVED_ISSUES.md','''# Prioritized unresolved issues

1. **Theoretical identifiability:** consequence range=2M at the point estimates,and forced VOI=.18M+.30M×frequent. Positive magnitude prediction is not unique evidence of an intrinsic information motive. Conditional VOI signs are negative after controls. New variation,not posthoc model ranking,is needed to distinguish those mechanisms.

2. **Choice-link transport:** independent calibration does not adequately transport to tied and optional main choices. A/B tie-default parameters are not separately identified in forced cases. Optional decline is not covered by adding an unplanned tie-specific decline rule. Do not turn poor noisy-VOI prediction into proof of an optimal chooser. Main-trained adjustments remain retrospective.

3. **Unrun marginal-target GLS:**200draws give rank≤199for9,396targets. Target contrasts also have structural linear dependencies,so simply collecting more simulations cannot yield full rank9,396. Review analytical covariance on an identifiable contrast space or another justified model before fitting. The existing direct-count context models/descriptive marginal contrasts remain available;this panel remains unrun.

4. **Likelihood contrast interpretation:** the separately frozen interaction comparison lacks an independently free likelihood main effect. Existing results are preserved but do not isolate hierarchical moderation. The combined model’s algebraic reparameterization is informative without fitting a new model. Any new specification remains an amendment.

5. **Coverage/numerics:** penalized simulation distributions can be shifted away from the plug-in point;95%coverage is unvalidated. Strict alternate-path probability checks remain failed despite exact recorded-procedure replay. No tolerance or scientific gate was waived. Bootstrap/source/family/refit sensitivities have their documented conditional scopes.

6. **Historical gates and scope:** broad probability/calculation validation failed;only actual-distribution80/80evidence was accepted. Two task-specific stakes failures remain. LLM finite-inventory results do not establish human behavior,other models,or a shared internal representation. Preserve all640menus and all4,164source tasks;do not downselect after seeing these outcomes.

7. **Reproduction availability:** the source packages retain exact hashes for original private calibration/count/cache inputs. This synthesis can be replayed from the pinned repository tables;regenerating every underlying input requires those exact archives. No network or acquisition fallback exists.

Review deferral authorizes finishing the integration;it is not an acceptance-criterion waiver or authorization to modify primary results. The final ledger deliberately distinguishes delivered phases from these remaining scientific gaps.
''')
 criteria=[('Original results replay','met for preserved reference calculations','Source A/BC verification records and historical audit;no originals changed'),('Collaborator claims reconstructed/discrepancies explained','met with qualifications','71%OLS method-matched reconstruction;uniform3x and exact.401/.394notreproduced'),('B selection excludes D outcomes','met for new selection inputs','B-only selection;historical audit had already inspected D,so no prospective blinding claim'),('Generalization regimes/train information documented','met','R1–R4separate;Study2original14groups;no pooled cross-regime leaderboard'),('Independent utility/link source tracing','met with conditional uncertainty','Source A/B/D and independent new targets/decline/links pinned;200unique source/400conditionaldraws'),('Interaction uncertainty and saturation','partial scientific resolution','Descriptive/joint-refit outputs retained;localFDR0,coverage unvalidated,marginal-targetGLSnotfit'),('Matched alternative comparisons','met for executed panels;additional panel unrun','Direct-count and utility-target panels separately matched;GLS panel stillblocked'),('Full640menus and all response dispositions','met','92160planned/91731valid/428forcedinvalid/380Indifferent/missingchainpreserved'),('Original/revised results side by side','met','Immutable source score tables and new reports;score conventions distinguished'),('Substantive claims link to numerical evidence','met','Integratedfacts,sourceledger,seven-hypothesisclaimmatrix and source code/data pointers'),('Clean offline numerical replay','met for saved-result/equation replay;alternate-path limitation retained','No assertion of universal cold-refit precision or validated interval coverage'),('Remaining PhaseD integration','delivered','Final synthesis and recommendation-onlyStudy3document;no new model or data'),('Every scientific acceptance criterion fully passed','not established','Do not equate delivered handoff with resolved covariance/numerical/identifiability gates')]
 with (HERE/'ACCEPTANCE_LEDGER.csv').open('w',newline='') as h:w=csv.writer(h,lineterminator='\n');w.writerow(['criterion','status','evidence_or_limit']);w.writerows(criteria)
 write('RESEARCHER_TEACHBACK.md',f'''# How to read the integrated result

A better prediction score is not a discovered mental algorithm. Study1addition becomes more accurate after independently changing how utility is measured. The original responses remain the same. Study2measured magnitude predicts what information is requested,but decision value is coupled to that magnitude by the chosen probability profiles.

For values[−3,.8,5],range is8and mean endpoint magnitude relative to.8is4. With probabilities[.1,.8,.1],VOI is.72;with[.4,.2,.4],it is1.92. Thus both obey V=.18M+.30M×frequent. These are independent illustrative reference calculations,not newly collected stimuli. The actual-bank identity was verified in the Study2package.

The collaborator gap calculation is 1−(new addition−new transfer)/(old addition−old transfer). Using the original OLS formula on both banks gives{100*a['matched_OLS_gap_closure']:.2f}%. Replacing the map with GLS answers a different comparison. Holding the old reference fixed gives yet another percentage. Never silently swap those definitions.

A .5/.5forced prediction has no information about A versus B. If the scorer chooses the first argmax,and the model nearly always answers A on ties,accuracy can look high without successful discrimination. In the actual forced/selfzero-position sensitivity,the accuracy convention alone changes{100*acc['first_argmax_accuracy']:.2f}%to{100*acc['half_credit_accuracy']:.2f}%. Log loss and planned coverage tell a different part of the story.

9396contrasts are not9396independent measurements. They reuse4164task utilities. An empirical covariance from200draws has rank≤199,and shared contrast structure creates further limits even with more draws. Adding a tiny diagonal constant does not create evidence in missing directions.

The defensible conclusion is behavioral reuse with important measurement and response-model qualifications. A common internal representation,intrinsically valued information,and an optimal downstream chooser remain distinct hypotheses. Read their separate rows in CLAIM_EVIDENCE_MATRIX.csv rather than replacing them with one overall success label.
''')
 write('SCRATCHPAD.md','''# Phase D execution record

Researcher instruction: “Can you just go through the rest of the phases and we'll look at it afterwards?” Interpreted as approval to complete the remaining PhaseD synthesis and defer interim review. Original no-new-data/no-paid-acquisition/no-Study3-design/root-preservation boundaries remain. It does not waive failed criteria.

Independent integration tests were written before implementation and failed for the absent module. Five tests now cover scoped row selection,OLS matched-gap definitions,valid-weighted accuracy without mixing split schemes,actual-distribution VOI algebra,and sample/structural covariance-rank limits. The final facts are read directly from numeric A/BC artifacts,not copied from handoff prose.

No new model fit,measurement response,secondary outcome selection or threshold change was made. The only derived results are deterministic arithmetic/aggregation and an integrated visualization. Existing phase reports are preserved as historical snapshots. Recommendations identify missing evidence without generating Study3conditions,prompts,sample sizes,budgets or an acquisition protocol.

Completion ledger retains the unrun marginal-target GLS panel,prior numerical-path failures,unvalidated coverage,restricted comprehension evidence,two stakes failures and response dispositions. Final integrated claim matrix distinguishes strengthened prediction from nonidentified mechanisms. No root README edit,merge or push is included.
''')
 save(HERE/'AUTHORIZATION.json',dict(user_instruction="Can you just go through the rest of the phases and we'll look at it afterwards?",interpretation='Complete remaining PhaseD and final handoff;interim review deferred',new_fits=False,new_data=False,new_paid_collection=False,Study3_design=False,gate_waivers=False,root_README_edit=False))
 print('FINAL_REPORTS_BUILT')
if __name__=='__main__':run()
