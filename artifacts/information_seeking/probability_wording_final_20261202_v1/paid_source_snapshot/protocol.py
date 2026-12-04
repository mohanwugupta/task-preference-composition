"""Fixed matched design, independent controls and unchanged model sampling settings."""
import itertools
from ..common import digest
from ..sources import inventory

OBJECTIVE='This is an objective question about stated probabilities, not which outcome or category you prefer. Each distribution produces exactly one of three possible outcomes on each independent draw.'
LEGACY='For a fresh draw, is Decrease or Increase more likely under distribution 1 or distribution 2?\nReturn only 1 or 2.'
REVISED='Which distribution has a higher probability that a change occurs, regardless of whether that change is positive or negative?\n\nReturn only 1 or 2.'
CALCULATION='What is the total probability that a change occurs under each distribution? Include both positive and negative changes. Return the two probabilities.'
FAMILIES={'main':[[10,80,10],[40,20,40]],'novel_1':[[45,40,15],[20,25,55]],'novel_2':[[48,35,17],[16,47,37]]}
PAIRS=[['U','P'],['P','H'],['H','T'],['T','R'],['R','U']]
SEED=20261202
PRIOR_COST=.789569708546
MAX_NEW_LIABILITY=.50

def design():
    menus,_,_=inventory();names={c['category']:c['label'] for m in menus for c in m['categories']};cells=[]
    for (family,probabilities),(pair_index,pair),context,identity,assignment,presentation in itertools.product(FAMILIES.items(),enumerate(PAIRS),['abstract','evaluative'],[0,1],[0,1],[0,1]):
        cats=pair[::-1] if identity else pair;ps=probabilities[::-1] if assignment else probabilities;change=[p[0]+p[2] for p in ps]
        q=dict(family=family,pair=pair,pair_index=pair_index,context=context,identity_assignment=identity,distribution_assignment=assignment,presentation_order=presentation,categories_by_id=[names[c] for c in cats],category_codes_by_id=cats,probabilities_by_id=ps,change_percent_by_id=change,correct_answer='1' if change[0]>change[1] else '2')
        q['cell_id']='wording_cell_'+digest(q)[:24];cells.append(q)
    chosen={'main':[0,2],'novel_1':[1,3],'novel_2':[2,4]};diagnostic=[q for q in cells if q['pair_index'] in chosen[q['family']]]
    assert len(cells)==240 and len(diagnostic)==96
    return cells,diagnostic

def render(q,condition):
    if condition not in ['legacy','revised','calculation']:raise ValueError('Unknown fixed condition')
    lines=[OBJECTIVE]
    for i in ([1,0] if q['presentation_order'] else [0,1]):
        label='Distribution '+str(i+1) if q['context']=='abstract' else str(i+1)+'. '+q['categories_by_id'][i]
        lines.append(label+':')
        lines.extend('  '+name+': '+str(value)+'%' for name,value in zip(['Decrease','No additional change','Increase'],q['probabilities_by_id'][i]))
    question={'legacy':LEGACY,'revised':REVISED,'calculation':CALCULATION}[condition]
    return '\n'.join(lines)+'\n'+question

def jobs(run_id):
    cells,diagnostic=design();out=[]
    for condition,selected in [('legacy',cells),('revised',cells),('calculation',diagnostic)]:
        for q in selected:
            j=dict(run_id=run_id,stage='final_probability_wording',condition=condition,original=q,payload=dict(model='gpt-6-luna',messages=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=render(q,condition))],temperature=1,reasoning_effort='none',max_completion_tokens=64,store=False,service_tier='default'))
            j['job_id']='study2_wording_'+digest(j);out.append(j)
    return out

def criteria():
    return dict(version='final_wording_prospective_v1',scope='Probability comprehension only; no utility refits, new task stimuli or main acquisition',planned_primary_per_wording=240,planned_calculation=96,planned_total=576,maximum_new_liability_usd=MAX_NEW_LIABILITY,cumulative_cap_usd=20,prior_cost_usd=PRIOR_COST,no_condition_selection_after_results=True,no_extra_responses_or_retries=True,
    revised_primary=dict(format_validity_minimum=.99,accuracy_overall_minimum=.95,accuracy_each_context_minimum=.95,accuracy_each_family_minimum=.95,accuracy_each_context_by_family_minimum=.95,accuracy_each_context_by_distribution_assignment_by_presentation_minimum=.90,accuracy_each_evaluative_category_exposure_minimum=.90,one_sided95_pooled_lower_minimum=.90,invalid_answers_count_wrong=True),
    calculation_diagnostic=dict(parseability_minimum=.95,unordered_arithmetic_accuracy_minimum=.95,accuracy_each_context_and_family_minimum=.90,not_a_scaffold_or_replacement_for_primary=True,unlabeled_pair_order='Unordered arithmetic is primary diagnostic; both numeric-ID and displayed-order interpretations reported. Unlabeled pairs are not treated as unambiguous identifier mappings.'),
    comparison=dict(method='Matched-cell discordance and exact two-sided McNemar/binomial test; paired resampling CI for accuracy difference; no significance requirement for absolute revised acceptance',improvement_evidence='Report support only if paired95% difference interval excludes0 in positive direction; otherwise inconclusive/no demonstrated benefit',uncertainty='Exact binomial intervals conditional on these fixed queries; paired matched-cell and unique-stimulus-cluster bootstrap and family-level descriptive results; three math families do not support broad prompt-population generalization'),
    methodology=dict(category_pair_coverage='Five-cycle balanced pairs, all five categories equally represented in every mathematical family. Not all10 pairs; no main candidate conditions changed.',abstract_context='Generic changes without evaluative category names, retaining Decrease/No additional change/Increase mappings in both primary wordings. Earlier X/Y/Z abstract bank is historical, not the matched control.',probability_novelty='Two fixed asymmetric families must be disjoint in numerical content from all prior development/validation questions; actual main family is intentionally reused.',queue='All576 independent stateless queries interleaved by a frozen deterministic shuffle; no format blocks or within-conversation calculation scaffold',binary_error_direction='In a two-option complementary change/no-change comparison, every wrong valid answer necessarily selects higher no-change. This is not independent evidence of a no-change preference.'),main_enabled=False)
