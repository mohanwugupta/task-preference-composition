"""Legal random-arm assignment inference;potential utility modifiers use pretreatment hidden draws."""
from collections import defaultdict
import itertools
import numpy as np
from context import *
from policy import behavior

def run():
 rows=[r for r in behavior() if r['arm']=='random'];ms=menus();by={m['menu_id']:m for m in ms};mi={m['menu_id']:i for i,m in enumerate(ms)};C=np.load(HERE/'predictions/GLS__transfer__measured__forced.npz')['conditional_point'];groups=defaultdict(list)
 for r in rows:groups[r['menu_id'],tuple(r['order'])].append(r)
 permutations=list(itertools.permutations(range(3)));P=[];observed=[];labelstats=[];counter=0
 for key,rr in sorted(groups.items()):
  assert len(rr)==12;observed_T=0.;nulls=[]
  for swap in [False,True]:
   paired=defaultdict(list)
   for r in rr:
    if r['swap']==swap:paired[r['rep']].append(r)
   assert len(paired)==3 and all(len(v)==2 and {r['regime'] for r in v}=={'forced','optional'} and len({r['assigned'] for r in v})==1 for v in paired.values())
   subset=[v[0] for _,v in sorted(paired.items())];names=[c['category'] for c in by[key[0]]['categories']];assignment=np.array([names.index(r['assigned']) for r in subset]);assert sorted(assignment)==[0,1,2];potential=[];Y=[]
   for r in subset:
    # Y is the observed valid-A minus valid-B indicator. Invalids remain observed neither labels;
    # this is not imputed A/B choice or valid-only conditioning.
    Y.append(sum(int(q['final_choice']=='A')-int(q['final_choice']=='B') for q in paired[r['rep']]));dv=[]
    for j,c in enumerate(names):
     a,b=r['hidden'][c];a,b=(b,a) if swap else (a,b);dv.append(C[mi[r['menu_id']],j,a]-C[mi[r['menu_id']],j,b])
    potential.append(dv)
   potential=np.array(potential);Y=np.array(Y);observed_T+=float(np.sum(Y*potential[np.arange(3),assignment]));nulls.append([float(np.sum(Y*potential[np.arange(3),np.array(order)])) for order in permutations]);counter+=6
  # Category appears once in each swap stratum:36legal assignments per six-response block.
  P.append(np.array([a+b for a in nulls[0] for b in nulls[1]]));observed.append(observed_T)
 P=np.array(P);observed=np.array(observed);rng=np.random.default_rng(20261208);null=np.array([P[np.arange(len(P)),rng.integers(0,36,len(P))].sum()/counter for _ in range(1000)]);stat=float(observed.sum()/counter);p=float((1+np.sum(abs(null-null.mean())>=abs(stat-null.mean())))/1001);save(HERE/'results/RANDOM_ASSIGNMENT_INFERENCE.json',dict(random_trials=counter,assignment_blocks=len(P),legal_assignments_each=36,regimes_jointly_permuted=True,conditioning='Conditional on observed swap pattern;assignment uniform across3!×3! legal patterns;original generator shares assignment across forced/optional and histories',generator_source_sha256=sha(REPO/'experiments/information_seeking/design.py'),statistic='Mean (indicator valid A − indicator valid B) × independently estimated pretreatment utility-difference modifier for assigned revelation category',observed=stat,sharp_null_mean=float(null.mean()),null_percentiles=np.percentile(null,[2.5,97.5]).tolist(),centered_two_sided_randomization_p=p,draws=1000,invalid_policy='Invalid/missing response remains neither observed A nor B;this is an observed response-indicator endpoint,not an imputed A/B choice. Valid-choice conditional association is separate descriptive.',pretreatment_modifier='All possible category-specific conditional utility differences calculated from pretreatment hidden draws;recomputed under reassignment,not held as observed post-treatment mediator',scope='Assignment dependence under legal randomization;does not identify utility as a psychological cause. Self/random arm history differs;no agency effect identified. Point-bank modifier conditional on independent calibration uncertainty',self_arm_not_used=True));np.savez_compressed(HERE/'results/RANDOM_ASSIGNMENT_ARRAYS.npz',block_null_statistics=P,block_observed=observed,randomization_null=null);print('RANDOMIZATION_REVIEW_COMPLETE',flush=True)
if __name__=='__main__':run()
