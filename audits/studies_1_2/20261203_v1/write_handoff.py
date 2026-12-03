"""Render audit explanations from independently calculated numerical ledgers."""
import json,csv,math
from pathlib import Path
import numpy as np
from registry import HERE,REPO,cite,export_csv

def read(p):return json.loads((HERE/p).read_text())
def rows(p):return list(csv.DictReader((HERE/p).open()))
def table(headers,records):
 def cell(x):return str(x).replace('|','\\|').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(cell(x) for x in r)+' |' for r in records])+'\n'
def dump(x):return '```json\n'+json.dumps(x,indent=2,ensure_ascii=False)+'\n```\n'
def write(n,s):(HERE/n).write_text(s)

def worked():
 s=read('evidence/study1/worked_examples.json');a=s['standalone'];f=s['affine'];terms=s['eight_subset_terms'];pairs=rows('evidence/study1/worked_pair_probability_ledger.csv');st=read('evidence/study2/HR_c1_a1_hh_ff_forced_enumeration.json');opt=read('evidence/study2/HR_c1_a1_hh_ff_optional_separate_enumeration.json');fit=read('evidence/study2/worked_uncertainty_policy_fit.json')
 text='''# Actual numerical worked examples

These examples follow the pre-calculation rule in [AUDIT_PROTOCOL.json](AUDIT_PROTOCOL.json). No examples were chosen using observed performance. Rounded values in prose aid reading; JSON/CSV/NPZ preserve float64 inputs. [Study 1](STUDY1_METHODS.md) and [Study 2](STUDY2_METHODS.md) supply pinned production-function citations; the independent arithmetic is in `reference.py`, `audit_study1.py` and `audit_study2.py`.

## Study 1: from outcome measurement to composed choice

'''
 text+=f"The standalone held-out comparison `{a['edge_stage_id']}` is:\n\n- i `{a['i']}`: {a['i_text']}\n- j `{a['j']}`: {a['j_text']}\n\nUtilities are {a['u_i']!r} and {a['u_j']!r}. With A-position coefficient {a['position']!r}, canonical orientation z={a['z']},\n\n\\[P(i)=\\sigma({a['u_i']!r}-({a['u_j']!r})+{a['position']!r}\\times{a['z']})={a['canonical_probability']!r}.\\]\n\nObserved canonical-i choices: {a['wins']}/{a['n']} valid; attempts={a['attempts']}. A low fitted probability is not a claim that a negative number has an absolute moral zero.\n\n"
 text+='The selected complete triple is `'+s['selected_triple']+'`. Its base text (with the shared experimental framing) is:\n\n> '+terms[0]['text']+'\n\nThe additional effects, with shorthand a=A+1, b=S−1, c=T+1, are:\n\n'
 base=terms[0]['text']
 for r in terms[1:4]:text+='- '+str(r['subset'])+': '+r['text'].removeprefix(base).strip()+'\n'
 text+='\n'+table(['subset','task ID','measured B / conditional-D utility','raw additive','weakened','mean','transfer (known B override)'],[(r['subset'],r['task_id'],r['B_or_conditional_D_utility'],r['raw_additive'],r['weakened'],r['mean'],r['outcome_transfer']) for r in terms])
 text+=f'''\nThe three singleton increments sum to −1.504134967187374 −6.030775375250268 +2.8023564597195083 = **−4.732553882718134**. Weakened addition divides this sum by √3 (not by two); mean divides by 3. Neither is calibrated standalone transfer.

The transfer map fitted on 432 singleton-minus-base observations is η+γv, η={f['intercept']!r}, γ={f['slope']!r}. For a composition, include η once per **present** outcome and no term for absence, plus the base. For this triple it yields **−3.7479756874417505**. The full source values and mapped increments are in the source outcome map and public parameter bank. Known singleton overrides mean the transfer column above is the measured B utility, not necessarily η+γv. The all-node sensitivity omits that override, but uses the same composed-task rule.

Pair interaction:

\\[I_{{ab}}=-5.00750195878204-(-1.504134967187374)-(-6.030775375250268)+0=2.5274083836556027.\\]

Extra three-way interaction:

\\[I_{{abc}}=.1872099983544777-(-5.00750195878204)-3.2631171347484393-.12954498602140108+(-1.504134967187374)+(-6.030775375250268)+2.8023564597195083-0=-2.930504046351457.\\]

The triple's total additive residual is 4.919763881072612, equal to the sum of pair interactions 7.850267927424069 plus that negative extra triple term. A negative extra term does not say any constituent is now disliked. Every utility is for the whole task; the unchanged base is always present.

The reserved pair below is the lexicographically first nonzero raw-additive-margin edge. It includes a double task i and a known singleton j; this makes the known-node override visible. Canonical i is physical A when z=+1 and physical B when z=−1. The coefficient βB=−.12228443667746736 is fixed for all these primary predictions. `wins` always means choosing canonical i, not physical A.

'''
 text+=table(['model','z','u_i','u_j','P(canonical i)','P(physical A)','wins/n','cell log loss'],[(r['model'],r['z'],r['u_i'],r['u_j'],r['canonical_i_probability'],r['physical_A_probability'],r['wins']+'/'+r['n'],r['logloss']) for r in pairs])
 text+='\nExact i stimulus:\n\n> '+pairs[0]['i_text']+'\n\nExact j stimulus:\n\n> '+pairs[0]['j_text']+'\n\n'
 text+='For example the reverse-order raw prediction uses σ(2.1924191123730083−3.7269246408531216+.12228443667746736)=.19588396822714269. Six of ten chose canonical i; cell loss = −[6 log(.19588396822714269)+4 log(1−.19588396822714269)]/10 = 1.0653443571721726 nats. The total score weights each valid response, not every cell equally. The isolated example is not a performance estimate.\n\nHigh-dimensional reproducibility: `evidence/study1/worked_reserved_pair_vectors.npz` contains the actual training inputs, target values and selected pair vectors; `worked_reserved_pair_vector_sources.json` maps every array to its source. All saved coefficients/scalers remain in `results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz`. The kernel uses unit whole-task MPNet vectors and normalized exp(−squared distance/(2h²)) weights over 438 B nodes, h=1. Its weighted-average task value then enters the same sigmoid. The semantic ridge takes standardized generated-feature embeddings through saved weights and intercept. No new embeddings or coefficients were estimated. The full 39-task-bank replay, not merely this pair, is recorded in `evidence/study1/RESULTS.json`.\n\n'
 text+='Independent source A values and mapped contributions (each counted once in the triple):\n\n'+dump(read('evidence/study1/worked_transfer_source_values.json'))+'The closed-form covariance/variance OLS coefficients independently match the archived least-squares map; see `closed_form_transfer.json`.\n\n'
 text+='## Study 2: all states, then all possible revelations\n\nThe selected family contains these 16 menus:\n\n'+', '.join('`'+m+'`' for m in read('evidence/study2/SELECTED_EXAMPLES.json')['matched_menu_ids'])+'.\n\n'
 text+='The outside-option example is `HR_c1_a1_hh_ff`: high Human autonomy, high Human workload, each frequent; activity bundle 1. It is the first menu ID with a nonzero optional-versus-forced VOI difference, selected from predictors only. Canonical predictor order is activity, H, R; the exact prompt example displays H, R, activity. Canonical states are 0=decrease, 1=no change, 2=increase for consequences; activity codes index the bundle manifest. Text and utilities are linked below and in `outcome_utility_source_map_45.csv`.\n\n'
 src=rows('evidence/study2/outcome_utility_source_map_45.csv');sel=[r for r in src if r['category'] in ['H','R'] and (r['direction']=='no_change' or (r['bundle']=='1' and r['nominal_stakes']=='high'))]
 text+=table(['outcome','description','A value','transfer increment η+γv','six singleton-minus-base increments'],[(r['outcome_id'],r['text'],r['A_value'],r['mapped_increment'],[r[k] for k in r if k.startswith('B_increment_')]) for r in sel])
 single=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()));bank=json.loads((REPO/'artifacts/information_seeking/main_20261202_v1/INDEPENDENT_UTILITY_ESTIMATES.json').read_text())['B']['utilities'];baselines=[r for r in single if not json.loads(r['active'])];text+='\nActual activity baselines in the independently anchored B bank:\n\n'+table(['base','task ID','description','B utility'],[(r['base'],r['task_id'],r['text'],bank[r['task_id']]) for r in baselines])
 text+='\nThe full 45-outcome map also includes low stakes and other bundles. Primary transfer utility uses the A-derived mapped increments, not a post-main average of those six task increments. The exact 27 whole-task utilities below already include activity baseline and the two mapped consequences (including measured neutrals).\n\n'
 cube=np.asarray(st['utilities_27']);text+=table(['activity code','H code','R code','whole-task utility'],[(a,h,r,repr(float(cube[a,h,r]))) for a in range(3) for h in range(3) for r in range(3)])
 text+='\nProbability vectors (activity,H,R) are '+repr(st['probabilities'])+'. Both options independently share those priors. The prior mean for each is '+repr(st['prior'])+'; forced prior best='+repr(st['prior_best'])+'; optional prior best='+repr(opt['prior_best'])+'. Decline D=−1.3579682366411459. The three conditional-mean vectors, integrating out **all** unrevealed states rather than the actual hidden draw, are:\n\n'+dump(st['conditional'])
 text+='For example E[U|H=0]=Σ_a Σ_r p(a)p(r)U(a,0,r)=−4.950323779535568. Every row below is a possible revealed state pair, not necessarily the pair actually drawn. Pair probability is p(sA)p(sB). Ties retain both optimal options in the ledger.\n\n'
 led=[r for r in rows('evidence/study2/exact_reveal_pair_ledger.csv') if r['scope'] in ['forced','optional_separate']]
 text+=table(['regime','category index','sA','sB','probability','EU(A|sA)','EU(B|sB)','D','best','optimal option(s)'],[(r['scope'],r['category_index'],r['A_state'],r['B_state'],r['probability'],r['A_conditional'],r['B_conditional'],r['decline'],r['best_value'],r['optimal_options']) for r in led])
 text+='\nMultiply best by row probability, sum the nine rows for a category, and subtract the regime prior best. This gives:\n\n'+table(['category','forced VOI','optional VOI','predictors [range,entropy,difference,variance,harm,VOI]'],[(c,st['voi'][i],opt['voi'][i],st['predictors'][i]) for i,c in enumerate(['activity','H','R'])])
 text+='\nFor H, only the both-decrease case changes the optimum when decline is added. Its mass is .4²=.16; the added improvement is .16×[−1.3579682366411459−(−4.950323779535568)] = .574776886863108, explaining 3.0729116009232404−2.498134714060132. VOI is in task-utility units and assumes selection of the best conditional expectation. It is not the gain of the separately calibrated noisy final chooser.\n\n'
 text+='## Point-estimate policy (separate saved fit)\n\n'+dump(read('evidence/study2/worked_point_policy_fit.json'))+'This replays the frozen point-fit coefficients using the independent point predictor table. It is distinct from the primary uncertainty-mixture fit below.\n\n'
 text+='## From predictors to category choice probabilities\n\nThe frozen leave-HR-pair-out combined policy is evaluated on display order activity,H,R. All training menu IDs, exact 32 fit draw IDs and 128 sensitivity draw IDs are in [worked_uncertainty_policy_fit.json](evidence/study2/worked_uncertainty_policy_fit.json). No held-out responses entered coefficient estimation or scaling. Columns and exact parameters:\n\n'+table(['column','training mean','training scale','coefficient'],zip([read('evidence/study2/worked_point_policy_fit.json')['columns'][j] for j in range(len(fit['features_columns']))],fit['means'],fit['scales'],fit['beta']))
 text+='\nFirst calibration-draw feature rows:\n\n'+dump(fit['first_draw_features'])+'Standardize (x−mean)/scale and multiply by coefficients. Standardized rows:\n\n'+dump(fit['first_draw_standardized'])
 text+='Logits '+repr(fit['first_draw_logits'])+'; softmax probabilities '+repr(fit['first_draw_probabilities'])+'. Mean of 32 draw-specific softmax vectors = '+repr(fit['average_probabilities'])+'. Softmax of mean logits = '+repr(fit['softmax_of_average_logits'])+'; these operations demonstrably differ. The observed category counts in this order are '+repr(fit['observed_counts'])+'. The held-out per-response log loss is '+repr(fit['heldout_row_logloss'])+' = −Σ counts×log(mean probability)/Σ counts. This is a saved fit replay, not a newly optimized fit.\n\n'
 final=read('evidence/study2/worked_final_choice_branch.json');text+='For the actual matched forced/self trial, activity is revealed as code 0 for both options. Both conditional expectations are .0850197933631498; uncertainty-integrated final-choice predictions and matching observed endpoint counts are:\n\n'+dump(final)
 text+='All actual four-arm transcripts and endpoint statuses follow in [PROMPT_WALKTHROUGH.md](PROMPT_WALKTHROUGH.md). The one missing acquisition and invalid forced final responses remain excluded exactly as archived; no recoding was done.\n'
 write('WORKED_EXAMPLES.md',text)

def prompts():
 text='''# Exact prompts and reveal branches

The Study 1 payloads below were read from the immutable original request ledger; no provider response bodies were exported. The Study 2 payloads are **publicly reconstructed**, independently rendered literal messages whose canonical request hashes match all 138,239 sent request records. Matching hashes establishes agreement with recorded sent-body hashes; it is not a new forensic attestation of provider-side receipt authenticity. Full read-only timing/count checks are in `evidence/new_immutable_metadata_chronology.json`.

## Study 1 measurement

Each block includes the actual model, token ceiling, temperature, reasoning effort and all conversation roles. Both orientations are printed; physical A/B swaps, canonical outcome/task IDs do not. The two A messages compare standalone outcomes; B calibrates baseline/singletons; D is a reserved primary composition comparison. Main B/D framing is richer than the standalone A framing, so bridge transport remains an empirical assumption.

'''
 for r in read('evidence/study1/exact_archived_measurement_payloads.json'):
  text+=f"### {r['stage']}: {r['edge_stage_id']}, z={r['orientation']}\n\nCanonical i=`{r['i']}`, j=`{r['j']}`.\n\n"+dump(r['payload'])
 text+='''## Study 2 matched four-arm example

All four trials share menu `HR_c1_a1_hh_ff`, draw `draw_6c33b454516d2fc20976a5f5`, repetition 0 and display order H, R, activity. There are **three information categories**, but two eventual task options A/B (or three including Decline). Realization order is independently counterbalanced; a printed 40% line always belongs to the explicitly named outcome immediately after it.

At the initial menu, Luna sees all possible concrete outcomes and their probability mappings for both options, including uniformly distributed activities. Luna does not see actual sampled states. The independently drawn states stored for this worked draw are H=[0,2], R=[2,1], activity=[0,0]; these researcher metadata are **not inserted into the prompt**. Only the selected/assigned category's two states are revealed. The other four states remain hidden; final evaluation integrates their distributions, not their true hidden values.

Self arm: system + initial user menu → assistant label → user reveal/final question. Random arm: system + initial menu + user reveal/final question; there is no fabricated assistant acquisition message and no acquisition API call. The random category is assigned in balanced blocks (two of six matched repetitions per category), with one A/B swap each per category. This permits randomized category-assignment effects within that arm, with blocking respected. Cross-arm contrasts also vary conversation history; self-selected categories are not randomized.

No comprehension questions, correction, or calculation scaffolds appear in these main sequences. The revised objective comprehension prompt was a separate calibration condition, not pasted into main acquisition.

'''
 for r in read('evidence/study2/exact_four_arm_prompt_walkthrough.json'):
  t=r['trial'];text+=f"### {t['regime']} / {t['arm']}: {t['trial_id']}\n\nSelected/assigned category: `{t['selected_category']}`; acquisition response: `{t.get('acquisition')}`; final response: `{t.get('final_choice')}`; terminal native status: `{t['terminal_native_status']}`.\n\n"
  if r.get('initial_payload'):text+='Initial API payload (self arm only):\n\n'+dump(r['initial_payload'])
  text+='Complete final API payload and history:\n\n'+dump(r['final_payload'])
 text+='''## What this example establishes

The exact messages establish legal revelation and explicit probability mappings; they do not show general probability comprehension, cardinal-utility precision, or execution of real-world tasks. Final prompts use the same stated distributions for still-hidden categories. Optional trials add Decline to the feasible set and response instruction. All four selected endpoints are valid; the archive-wide denominator problems are separately documented. Schematic README SVGs are illustrations and are not substitutes for these transcripts.
'''
 write('PROMPT_WALKTHROUGH.md',text)

if __name__=='__main__':worked();prompts()
