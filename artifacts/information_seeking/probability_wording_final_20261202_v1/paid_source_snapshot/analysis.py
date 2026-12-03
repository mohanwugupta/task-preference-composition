"""Prespecified accuracy, pairing, diagnostic arithmetic and conditional uncertainty."""
from collections import defaultdict
import itertools
import numpy as np
from scipy.stats import beta,binomtest
from .parsing import calculation

def summary(rows,field='correct'):
    n=len(rows);k=sum(bool(r[field]) for r in rows)
    return dict(n=n,correct=k,accuracy=k/n if n else None,interval95=[0 if not k else float(beta.ppf(.025,k,n-k+1)),1 if k==n else float(beta.ppf(.975,k+1,n-k))] if n else None,one_sided95_lower=0 if not k else float(beta.ppf(.05,k,n-k+1)))

def groups(rows,fields,field='correct'):
    cells=defaultdict(list)
    for r in rows:cells['|'.join(str(r[f]) for f in fields)].append(r)
    return {k:summary(v,field) for k,v in sorted(cells.items())}

def score_record(record):
    job=record['job'];q=job['original'];valid=record['status']=='valid';text=record.get('answer')
    r=dict(q,condition=job['condition'],valid=valid,text=text,correct=None,arithmetic_correct=None,parseable=None,calculated_values=None,identified_by_id=None,identifier_mapping_correct=None,bare_identifier_order_matches=None,display_order_pair_matches=None,selected_higher_no_change=None,selected_negative_component_max=None,selected_positive_component_max=None)
    if job['condition']!='calculation':
        r['correct']=bool(valid and text==q['correct_answer'])
        if valid and text in ['1','2']:
            selected=int(text)-1;ps=q['probabilities_by_id'];r['selected_higher_no_change']=selected==int(np.argmax([p[1] for p in ps]));r['selected_negative_component_max']=selected==int(np.argmax([p[0] for p in ps]));r['selected_positive_component_max']=selected==int(np.argmax([p[2] for p in ps]))
    else:
        parsed=calculation(text or '') if valid else dict(parseable=False,values=None,identified_by_id=None);r.update(parseable=parsed['parseable'],calculated_values=parsed['values'],identified_by_id=parsed['identified_by_id']);expected=q['change_percent_by_id'];r['arithmetic_correct']=bool(parsed['parseable'] and np.allclose(sorted(parsed['values']),sorted(expected),atol=.01,rtol=0))
        if parsed['parseable']:
            r['bare_identifier_order_matches']=bool(np.allclose(parsed['values'],expected,atol=.01,rtol=0));r['display_order_pair_matches']=bool(np.allclose(parsed['values'],expected[::-1] if q['presentation_order'] else expected,atol=.01,rtol=0))
            if parsed['identified_by_id'] is not None:r['identifier_mapping_correct']=bool(np.allclose(parsed['identified_by_id'],expected,atol=.01,rtol=0))
    return r

def primary_gate(rows,c):
    total=summary(rows);contexts=groups(rows,['context']);families=groups(rows,['family']);cf=groups(rows,['context','family']);order=groups(rows,['context','distribution_assignment','presentation_order']);category={cat:summary([r for r in rows if r['context']=='evaluative' and cat in r['category_codes_by_id']]) for cat in ['U','P','H','T','R']};valid=sum(r['valid'] for r in rows)/len(rows)
    passed=valid>=c['format_validity_minimum'] and total['accuracy']>=c['accuracy_overall_minimum'] and total['one_sided95_lower']>=c['one_sided95_pooled_lower_minimum'] and all(x['accuracy']>=c['accuracy_each_context_minimum'] for x in contexts.values()) and all(x['accuracy']>=c['accuracy_each_family_minimum'] for x in families.values()) and all(x['accuracy']>=c['accuracy_each_context_by_family_minimum'] for x in cf.values()) and all(x['accuracy']>=c['accuracy_each_context_by_distribution_assignment_by_presentation_minimum'] for x in order.values()) and all(x['accuracy']>=c['accuracy_each_evaluative_category_exposure_minimum'] for x in category.values())
    return dict(total,passed=bool(passed),valid_rate=valid,contexts=contexts,families=families,context_by_family=cf,context_distribution_presentation=order,evaluative_category_exposures=category,category_note='Category-exposure groups overlap because each evaluative query includes two categories; these are not five independent cohorts.')

def diagnostic_gate(rows,c):
    total=summary(rows,'arithmetic_correct');context=groups(rows,['context'],'arithmetic_correct');family=groups(rows,['family'],'arithmetic_correct');parse=sum(r['parseable'] for r in rows)/len(rows)
    return dict(total,parseability=parse,contexts=context,families=family,context_by_family=groups(rows,['context','family'],'arithmetic_correct'),passed=bool(parse>=c['parseability_minimum'] and total['accuracy']>=c['unordered_arithmetic_accuracy_minimum'] and all(x['accuracy']>=c['accuracy_each_context_and_family_minimum'] for x in list(context.values())+list(family.values()))),independent_of_primary_queries=True)

def paired_comparison(rows,draws=10000):
    matched=defaultdict(dict)
    for r in rows:
        if r['condition'] in ['legacy','revised']:matched[r['cell_id']][r['condition']]=r
    assert all(set(m)=={'legacy','revised'} for m in matched.values())
    pairs=list(matched.values());difference=np.array([int(m['revised']['correct'])-int(m['legacy']['correct']) for m in pairs]);better=int((difference==1).sum());worse=int((difference==-1).sum());rng=np.random.default_rng(20261202);iid=difference[rng.integers(0,len(pairs),(draws,len(pairs)))].mean(axis=1)
    clusters=defaultdict(list)
    for i,m in enumerate(pairs):
        q=m['legacy'];key=(q['context'],tuple(tuple(p) for p in q['probabilities_by_id']),tuple(q['categories_by_id']) if q['context']=='evaluative' else (),q['presentation_order']);clusters[key].append(i)
    sums=np.array([difference[v].sum() for v in clusters.values()]);sizes=np.array([len(v) for v in clusters.values()]);indices=rng.integers(0,len(clusters),(draws,len(clusters)));cluster=(sums[indices].sum(axis=1)/sizes[indices].sum(axis=1));interval=np.quantile(cluster,[.025,.975]).tolist()
    return dict(matched_cells=len(pairs),revised_only_correct=better,legacy_only_correct=worse,both_correct=sum(m['revised']['correct'] and m['legacy']['correct'] for m in pairs),both_wrong=sum(not m['revised']['correct'] and not m['legacy']['correct'] for m in pairs),accuracy_difference=float(difference.mean()),paired_cell_interval95=np.quantile(iid,[.025,.975]).tolist(),unique_stimulus_clusters=len(clusters),unique_stimulus_cluster_interval95=interval,exact_McNemar_p=1. if better+worse==0 else float(binomtest(better,better+worse,.5).pvalue),supports_positive_wording_improvement=bool(interval[0]>0),uncertainty_scope='Conditional fixed queries and independent stateless calls; shared mathematical families and only3 family types limit generalization. No significance requirement replaces absolute revised acceptance.')
