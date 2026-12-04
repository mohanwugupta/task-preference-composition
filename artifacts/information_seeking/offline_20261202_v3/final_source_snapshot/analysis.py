"""Group-safe analysis primitives and prospective finite-inventory contrasts."""
import numpy as np

def assert_disjoint_groups(training,testing,scheme='family'):
    a={r[scheme] for r in training};b={r[scheme] for r in testing}
    if a&b:raise ValueError('Matched menu family leaks across split')
    return True

def clustered_interval(values,groups,seed=42,draws=1000):
    v=np.asarray(values,float);g=np.asarray(groups)
    if len(v)!=len(g) or not np.isfinite(v).all():raise ValueError('Aligned finite differences required')
    unique=np.unique(g);rng=np.random.default_rng(seed);means=np.array([v[g==x].mean() for x in unique])
    sampled=rng.integers(0,len(means),size=(draws,len(means)))
    return dict(mean_menu_weighted=float(means.mean()),interval=np.quantile(means[sampled].mean(axis=1),[.025,.975]).tolist(),groups=len(unique),unit='menu family; matched trials stay together')

def holm(pvalues):
    p=np.asarray(pvalues,float)
    if (p<0).any() or (p>1).any() or not np.isfinite(p).all():raise ValueError('Invalid p values')
    order=np.argsort(p);adjusted=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]);out=np.empty(len(p));out[order]=np.minimum(adjusted,1)
    return out.tolist()

PROTOCOL=dict(primary_endpoint='Self-selected category',multiplicity='Holm across four predeclared main contrast families; per-category results exploratory',contrasts=['Own stakes effect within category and fixed rivals','Own rare/frequent effect with same realizations','Own-versus-rival priority reversal interactions','Grouped held-out VOI improvement over category/position and uncertainty/harm baselines'],outer_schemes=['leave_category_pair_out','leave_realization_bundle_out','leave_activity_bundle_out'],dependence='Keep all matched arms, regimes, display orders and repetitions in menu family; activity-bundle transfer overlap explicitly reported',final_choice='Score random and self arms separately; random assignment supports intention-to-treat comparisons; do not interpret conditioning on self-selected category causally',baseline='Archived unit-sensitivity B link mandatory; optional primary predictions unavailable before independent decline/link calibration')
