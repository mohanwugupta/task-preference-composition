"""Additional deterministic summaries;no new fitting or hypothesis selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,itertools,shutil,gzip
import numpy as np
from scipy.special import expit
import data as D
from run_measurement import save,load
HERE=D.HERE

def main():
 data=D.load();summary=D.read(HERE/'results/STRUCTURE_SUMMARY.json');bias=[]
 for bank in ['archived','revised']:
  for r in summary[bank+'_pairs']:
   if r['mean'] is not None and r['interval'] is not None:bias.append(dict(bank=bank,valence=r['valence'],actual_point=r['mean'],parametric_percentiles=r['interval'],point_outside_percentile_range=not r['interval'][0]<=r['mean']<=r['interval'][1],qualification='Repeated penalized refitting and reclassification can shift the draw distribution. These are conditional simulation percentiles,not validated95%coverage confidence intervals. No posthoc interval replacement.'))
 save(HERE/'results/BOOTSTRAP_BIAS_DIAGNOSTICS.json',bias)
 p=HERE/'results/INTERACTION_REGULARIZATION_SENSITIVITY.json';old=HERE/'evidence/REGULARIZER_POINT_INTERVALS_BEFORE_CLARIFICATION.json'
 if not old.exists():shutil.copy2(p,old)
 x=D.read(p)
 for row in x:
  for r in row['pair_means']:r['interval']=None;r['uncertainty_available']=False
 save(p,x)
 # Reversal agreement under original/revised intervals and prior-direction sensitivities.
 new=load(HERE/'results/REVISED_CONTEXT_INTERACTIONS.json.gz');oldctx=load(HERE/'results/ARCHIVED_CONTEXT_INTERACTIONS.json.gz');key=lambda r:(r['task_id'],tuple(r['atom']));oldmap={key(r):r for r in oldctx['marginals']};Dpoint=load(HERE/'study1/D_selected.json');U=np.array(Dpoint['utilities']);ids=data['ids'];ix={n:k for k,n in enumerate(ids)};prior={a:np.array(load(HERE/f'study1/D_measurement/selected/full_alpha{a}.json.gz')['utilities']) for a in [.001,.01,.1,1]};interval_both=0;stable=0;groups={};draws=np.load(HERE/'study1/CONTRAST_DRAW_MATRICES.npz');Mdraw=draws['marginal'];Bdraw=draws['singleton'];changes=Mdraw-Bdraw;reversal=[]
 for k,r in enumerate(new['marginals']):
  b=r['base'];f=tuple(r['atom']);context=tuple(map(tuple,r['context']));j=ix[r['task_id']];sub=ix[data['lookup'][b,context]];single=ix[data['single'][b,f]];base=ix[data['baseline'][b]];ds=[U[ix[data['single'][b,g]]]-U[base] for g in context];cp=int(sum(v>.05 for v in ds));cn=int(sum(v<-.05 for v in ds));same=bool(r['singleton_marginal']*r['contextual_marginal']>0);relative=None if abs(r['singleton_marginal'])<=.05 else r['change']/abs(r['singleton_marginal']);nominal='positive' if '+' in f[0] else 'negative';regagree=all((u[single]-u[base])*(u[j]-u[sub])<0 and abs(u[j]-u[sub])>.05 for u in prior.values());o=oldmap[key(r)];both=bool(r['interval_supported_candidate'] and o['interval_supported_candidate']);interval_both+=both;stable+=bool(r['interval_supported_candidate'] and regagree);reversal.append(dict(**r,companion_positive=cp,companion_negative=cn,companion_categories=sorted(g[0][0] for g in context),nominal_atom_valence=nominal,relative_change=relative,same_empirical_direction=same,point_reversal_all_four_D_priors=regagree,interval_candidate_in_both_measurements=both))
  for kind,label in [('context_count',str(r['context_count'])),('base',b),('atom_category',f[0][0]),('companion_valence_counts',str((cp,cn))),('focal_and_companion_valence',str(('positive' if r['singleton_marginal']>.05 else 'negative' if r['singleton_marginal']<-.05 else 'near_zero',cp,cn))),('category_pairing',str((f[0][0],sorted(g[0][0] for g in context))))]:groups.setdefault((kind,label),[]).append(k)
 grouped=[]
 for (kind,label),kk in groups.items():
  val=np.array([new['marginals'][k]['change'] for k in kk]);grouped.append(dict(group=kind,key=label,n=len(kk),mean_contextual_change=float(val.mean()),mean_absolute_change_descriptive=float(abs(val).mean()),draw_percentiles=np.percentile(changes[:,kk].mean(1),[2.5,97.5]).tolist(),grouping='Conditional on independent point-B valence labels;pair-valence summary separately reclassifies within draws',scope='Mean absolute change is noise-sensitive descriptive,not a test against zero'))
 save(HERE/'results/CONTEXT_GROUP_SUMMARIES.json',grouped);save(HERE/'results/REVERSAL_STABILITY.json',dict(interval_candidate_original_and_revised=interval_both,revised_interval_candidates_point_reversal_all_D_priors=stable,total_revised_interval_candidates=sum(r['interval_supported_candidate'] for r in reversal),FDR_supported=sum(r['FDR_supported_reversal'] for r in reversal),marginals=reversal,interpretation='Candidates are not multiplicity-confirmed reversals;finite bootstrap resolution and penalization bias limit inference'))
 # Pure-pair extra-triple contract checked on actual complete subsets,not just toy data.
 contract=[]
 for fold in ['global_reserved_pair_benchmark','double_to_triple']:
  p=HERE/'study1/D_bank'/fold/'pair_pure/PREDICTIONS.npz'
  if not p.exists():continue
  u=np.load(p)['task_utilities'];extra=[]
  for t in data['tasks']:
   if t['q']!=3:continue
   b=t['base'];S=t['active'];v=u[ix[t['id']]]-sum(u[ix[data['lookup'][b,tuple(sorted(pair))]]] for pair in itertools.combinations(S,2))+sum(u[ix[data['single'][b,f]]] for f in S)-u[ix[data['baseline'][b]]];extra.append(float(v))
  contract.append(dict(fold=fold,triple_conditions=len(extra),maximum_absolute_extra_triple=float(max(abs(np.array(extra)))),zero_contract_pass=bool(max(abs(np.array(extra)))<1e-9)))
 save(HERE/'results/PURE_PAIR_ACTUAL_FACTORIAL_CONTRACT.json',contract)
 # Different definitions of closing a transfer/addition gap are not interchangeable.
 scores=D.read(HERE/'results/R1_SCORES.json');ss={r['model']:r['logloss'] for r in scores};G=ss['archived_addition']-ss['archived_transfer'];arrays=np.load(HERE/'study1/R1_UNCERTAINTY_ARRAYS.npz');names=arrays['names'].tolist();cross=arrays['crossed'];ratio=1-(cross[:,names.index('revised_addition')]-cross[:,names.index('transfer')])/(cross[:,names.index('archived_addition')]-cross[:,names.index('archived_transfer')]);save(HERE/'results/MATCHED_TRANSFER_GAP_DECOMPOSITION.json',dict(original_gap=G,revised_addition_minus_revised_GLS_transfer=ss['revised_addition']-ss['transfer'],matched_gap_fraction_closed=1-(ss['revised_addition']-ss['transfer'])/G,draw_percentiles=np.percentile(ratio,[2.5,97.5]).tolist(),important_difference='Revised transfer uses training-covariance GLS whereas archived transfer used OLS. See OLS sensitivity;this ratio does not isolate regularization uniquely.',fixed_transfer_reference_definition='Separately reported GAP_CLOSURE_INTERVALS holds archived transfer fixed and may exceed100%;do not conflate.'))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
