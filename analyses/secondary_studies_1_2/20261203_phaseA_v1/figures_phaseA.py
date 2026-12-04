"""Human-readable retrospective PhaseA figures from preserved numerical tables only."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/secondary_phaseA_mpl')
import json,csv,gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import data as D
from run_measurement import load,save,getpath
HERE=D.HERE
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
LABEL={'archived_addition':'Original addition','archived_transfer':'Original outcome transfer','revised_addition':'Revised addition','archived_addition_lambda':'Original + independent calibration','revised_addition_lambda':'Revised + independent calibration','pooled':'Shared task-based effects','transfer':'Revised outcome transfer','partial':'Partially pooled B','A_pool':'Standalone + shared task values','A_context':'Standalone + task-specific values','revised_weakened':'Weakened sum','revised_mean':'Average increments','numeric':'Additive baseline + count/length','additive':'Fitted additive scale + controls','nonlinear':'Nonlinear sum + controls','valence':'Valence weights + controls','context':'Context pair products + controls','context_base':'Context + base slopes + controls','pair_only':'Pair terms + controls','pair_pure':'Pure pair-only model','linear_main':'Linear atomic indicators + controls','linear_semantic':'Whole text + controls','linear_semantic_raw':'Whole text without count/length','linear_generated':'Generated features + controls','kernel_raw':'Bounded whole-task similarity','kernel_numeric':'Similarity + numeric trend','numeric_target':'Numeric utility readout','semantic_target':'Semantic utility readout'}

def main():
 data=D.load();out=HERE/'figures';out.mkdir(exist_ok=True);registry=[]
 def finish(fig,name,source,denominator,scope,interval='None'):
  fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=160);fig.savefig(out/(name+'.svg'));plt.close(fig);registry.append(dict(figure=name,png='figures/'+name+'.png',source=source,script='figures_phaseA.py',denominator=denominator,scope=scope,uncertainty=interval,retrospective=True))
 # A01: complete B-only grid.
 rows=D.read(HERE/'study1/B_GRID_SCORES.json');fig,ax=plt.subplots(figsize=(8,5))
 for mode,label in [('none','No position'),('shared','Shared position'),('base_specific','Base-specific position'),('partial_pool','Partially pooled position')]:
  rr=[]
  for a in sorted({r['alpha'] for r in rows}):rr.append(min([r for r in rows if r['alpha']==a and r['mode']==mode],key=lambda r:r['mean_loss']))
  ax.plot([r['alpha'] for r in rr],[r['mean_loss'] for r in rr],marker='o',label=label)
 ax.set_xscale('log');ax.axvline(1,color='black',ls=':',label='Selected penalty');ax.set(xlabel='Utility L2 penalty (summed-count objective)',ylabel='Held-out B log loss (lower is better)',title='B-only cross-validation selects stronger utility shrinkage');ax.legend(fontsize=8)
 finish(fig,'A01_B_measurement_selection','study1/B_GRID_SCORES.json','17575valid B replies across5grouped outer folds','Partial-pooling curve shows minimum over its declared tau grid;selection uses one-SE rule')
 # A02: scale/rank, not a universal3x ratio.
 B=load(HERE/'study1/B_selected.json');old=np.array([data['B']['utilities'][n] for n in B['nodes']]);new=np.array(B['utilities']);diag=D.read(HERE/'results/B_SCALE_DIAGNOSTICS.json');fig,axs=plt.subplots(1,2,figsize=(11,4.5));axs[0].scatter(old,new,s=12,alpha=.5);xx=np.array([old.min(),old.max()]);axs[0].plot(xx,xx,':',color='gray');axs[0].set(xlabel='Original B utility',ylabel='Revised B utility',title=f'Similar ranking;smaller spread (rank r={diag["Spearman"]:.3f})');ratios=[1/diag['centered_revised_on_original_OLS_slope'],1/diag['median_absolute_pair_difference_ratio'],(old.max()-old.min())/(new.max()-new.min())];axs[1].barh(['Centered scale slope','Median pair difference','Full utility span'],ratios,color='#3b78a5');axs[1].axvline(3,ls=':',color='gray');axs[1].set(xlabel='Original / revised size ratio',title='There is no single threefold correction');finish(fig,'A02_utility_scale','results/B_SCALE_DIAGNOSTICS.json;study1/B_selected.json','438B task nodes;all nonzero original pair differences','Logit units/gauge conventions described in methods;not precise cardinal truth')
 # A03: truly nested B calibration;all four pipeline predictions heldout of their fitting stages.
 pipelines=D.read(HERE/'study1/B_NESTED_PIPELINES.json');splits=D.read(D.PLAN/'study1/B_SPLITS.json');fig,axs=plt.subplots(1,2,figsize=(11,4.5));cal=[]
 for name,label in [('original','Original'),('selected','Revised'),('original_lambda','Original + calibration'),('selected_lambda','Revised + calibration')]:
  probabilities=[];counts=[];wins=[]
  for f in splits['outer']:
   r=next(r for r in pipelines if r['outer']==f['fold'] and r['pipeline']==name);fit=load(getpath('outer'+str(f['fold']),r['configuration']));u=dict(zip(fit['nodes'],fit['utilities']));vv=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['test'])];b=fit['base_position'];from scipy.special import expit
   probabilities.extend(expit([r['lambda_']*(u[x['i']]-u[x['j']])+x['z']*(b[data['by'][x['i']]['base']]+b[data['by'][x['j']]['base']])/2 for x in vv]));counts.extend(x['n'] for x in vv);wins.extend(x['wins'] for x in vv)
  p=np.array(probabilities);n=np.array(counts);w=np.array(wins);points=[]
  for k in range(10):
   mask=np.minimum((p*10).astype(int),9)==k
   if mask.any():points.append((float(n[mask]@p[mask]/n[mask].sum()),float(w[mask].sum()/n[mask].sum())));cal.append(dict(pipeline=name,bin=k,n=int(n[mask].sum()),predicted=points[-1][0],observed=points[-1][1]))
  axs[0].plot(*np.array(points).T,marker='o',label=label)
 axs[0].plot([0,1],[0,1],':',color='gray');axs[0].set(xlabel='Predicted canonical-endpoint probability',ylabel='Observed fraction choosing that endpoint',title='Held-out measurement calibration');axs[0].legend(fontsize=8)
 rr=[r for r in data['B_rows'] if r['z']==1]
 for value,label in [(data['B']['utilities'],'Original'),(dict(zip(B['nodes'],B['utilities'])),'Revised')]:axs[1].hist([value[r['i']]-value[r['j']] for r in rr],bins=30,histtype='step',linewidth=2,label=label)
 axs[1].set(xlabel='Utility difference for a B logical pair',ylabel='Comparison count',title='Extreme differences shrink');axs[1].legend();save(HERE/'results/B_CALIBRATION_FIGURE_ARRAYS.json',cal);finish(fig,'A03_measurement_calibration','results/B_CALIBRATION_FIGURE_ARRAYS.json;B_NESTED_PIPELINES','17575valid B replies;879 logical edges','No IID error bars;calibration fits excluded their outer test responses')
 # A04: opposing base-specific position signs,without retuning preferred order on D.
 r=D.read(HERE/'results/B_POSITION_DIAGNOSTICS.json')['coefficients'];base=[x for x in r if x['mode']=='base_specific'];raw=D.read(HERE/'results/RAW_POSITION_SHARES.json');fig,axs=plt.subplots(1,2,figsize=(10,4.5))
 for k,x in enumerate(base):axs[0].plot(x['interval'],[k,k],color='#3b78a5');axs[0].plot(x['position'],k,'o',color='#3b78a5')
 axs[0].axvline(0,ls=':',color='gray');axs[0].set_yticks(range(6),[r['base'] for r in base]);axs[0].set(xlabel='Physical-A position log-odds coefficient',title='Base-specific B order diagnostic')
 for k,x in enumerate([x for x in raw if x['stage']=='D_train']):axs[1].plot(x['share'],k,'o',color='#c47738')
 axs[1].axvline(.5,ls=':',color='gray');axs[1].set_yticks(range(6),[r['base'] for r in base]);axs[1].set(xlabel='Raw physical-A share in D training',title='Composition prompt order may differ');finish(fig,'A04_position_effects','results/B_POSITION_DIAGNOSTICS.json;RAW_POSITION_SHARES.json','B model uses all observed B edges;raw D fractions use within-base rows','Preferred independent measurement model remains no-position','Conditional penalized-curvature/Wald intervals for B diagnostic,not selection uncertainty')
 # A05: fair known-node ladder.
 ci={r['model']:r for r in D.read(HERE/'results/R1_PREDICTION_INTERVALS.json')};chosen=['archived_addition','archived_transfer','revised_addition','pooled','partial','A_pool','A_context'];fig,ax=plt.subplots(figsize=(9,5))
 for k,name in enumerate(chosen):r=ci[name];ax.plot(r['crossed_interval'],[k,k],color='#3b78a5');ax.plot(r['point_logloss'],k,'o',color='#3b78a5')
 ax.set_yticks(range(len(chosen)),[LABEL[n] for n in chosen]);ax.invert_yaxis();ax.axvline(np.log(2),ls=':',color='gray');ax.set(xlabel='Reserved choice log loss (lower is better)',title='Independent measurements explain much of the original gap');finish(fig,'A05_prediction_ladder','results/R1_PREDICTION_INTERVALS.json','74511valid reserved responses;3726logical edges','Unseen compositions;known B endpoints overridden consistently','Shared-endpoint +200measurement draw percentile sensitivity;original reference parameters fixed')
 # A06: held-base context and seen-task pair results remain separate.
 R2=D.read(HERE/'results/R2_GROUPED_INTERVALS.json');R3=[r for r in D.read(HERE/'results/D_MATCHED_MODEL_SCORES.json') if r['regime']=='R3'];fig,axs=plt.subplots(1,2,figsize=(12,5))
 for name in ['pooled','transfer','A_pool']:
  rr=sorted([r for r in R2 if r['model']==name],key=lambda r:r['held_base']);axs[0].plot([r['held_base'] for r in rr],[r['point_logloss'] for r in rr],marker='o',label=LABEL[name])
 axs[0].set(xlabel='Base whose singleton measurements were excluded',ylabel='Reserved choice log loss',title='New base context (baseline available)');axs[0].legend(fontsize=8)
 show=['numeric','nonlinear','valence','context','linear_semantic'];rr=[next(r for r in R3 if r['model']==name) for name in show];axs[1].barh([LABEL[r['model']] for r in rr],[r['logloss'] for r in rr],color='#3b78a5');axs[1].invert_yaxis();axs[1].set(xlabel='Reserved log loss',title='New pairs among D-trained tasks');finish(fig,'A06_generalization_regimes','results/R2_BASE_TRANSFER_SCORES.json;D_MATCHED_MODEL_SCORES.json','R2fold-specific reserved counts;R3same74511validresponses','Different information budgets,not one leaderboard')
 # A07: genuine composed nodes only;known q0/q1 remain in full ledger.
 ledger=load(HERE/'study1/ALL_TASK_RESIDUAL_LEDGER.json.gz');show=['revised_addition','pooled','revised_weakened','revised_mean'];fig,axs=plt.subplots(2,4,figsize=(14,7))
 for col,name in enumerate(show):
  for row,q in enumerate([2,3]):
   rr=[r for r in ledger if r['model']==name and r['q']==q];x=np.array([r['predicted'] for r in rr]);y=np.array([r['observed'] for r in rr]);ax=axs[row,col];ax.scatter(x,y,s=4,alpha=.18);lo=min(x.min(),y.min());hi=max(x.max(),y.max());ax.plot([lo,hi],[lo,hi],':',color='gray');ax.set_title(LABEL[name]+f';{q}effects');ax.set_xlabel('Predicted utility');ax.set_ylabel('D-training utility estimate')
 finish(fig,'A07_composition_scatter','study1/ALL_TASK_RESIDUAL_LEDGER.json.gz','1782doubles/1944triples;unique conditions','All panels revised task scale;measured6bases/432singletons retained separately,not called predictions')
 # A08: pair configurations,not one endpoint effect count.
 rows=D.read(HERE/'results/R1_ENDPOINT_CONFIGURATION_SCORES.json');keys=sorted({tuple(r['endpoint_counts']) for r in rows});fig,ax=plt.subplots(figsize=(9,5))
 for name in ['archived_addition','archived_transfer','revised_addition','pooled','A_pool']:
  rr=[next(r for r in rows if r['model']==name and tuple(r['endpoint_counts'])==k) for k in keys];ax.plot(range(len(keys)),[r['logloss'] for r in rr],marker='o',label=LABEL[name])
 ax.set_xticks(range(len(keys)),[f'{a}vs{b}effects' for a,b in keys]);ax.set(ylabel='Reserved response log loss',title='Composition complexity depends on both compared tasks');ax.legend(fontsize=8);finish(fig,'A08_endpoint_complexity','results/R1_ENDPOINT_CONFIGURATION_SCORES.json','Valid reserved replies in each exact endpoint-count configuration','Same comparisons and known-node policy across the displayed models')
 # A09: residuals and complexity calibration.
 residual=D.read(HERE/'results/RESIDUAL_STRATA.json')['rows'];fig,axs=plt.subplots(1,2,figsize=(11,4.5))
 for name in ['revised_addition','pooled','revised_weakened','A_pool']:
  for ax,kind in zip(axs,['independent_sum_bin','absolute_independent_sum_bin']):
   rr=sorted([r for r in residual if r['model']==name and r['group']==kind],key=lambda r:int(r['key']));ax.plot([int(r['key']) for r in rr],[r['mean_residual'] for r in rr],marker='o',label=LABEL[name]);ax.axhline(0,color='gray',ls=':')
 axs[0].set(xlabel='Summed B increment bin',ylabel='Observed-minus-predicted utility',title='Residuals against independent sum');axs[1].set(xlabel='Absolute summed B increment bin',ylabel='Observed-minus-predicted utility',title='Residuals against magnitude');axs[1].legend(fontsize=8);finish(fig,'A09_residuals','results/RESIDUAL_STRATA.json','Unique composed conditions only;cuts from independent B inputs','Revised measurement scale;fitted D utility is not independent ground truth')
 cal=D.read(HERE/'results/R1_CALIBRATION.json');fig,axs=plt.subplots(1,2,figsize=(11,4.5))
 for ax,name in zip(axs,['revised_addition','A_pool']):
  for key in keys:
   rr=sorted([r for r in cal if r['model']==name and tuple(r['endpoint_counts'])==key],key=lambda r:r['bin']);ax.plot([r['predicted'] for r in rr],[r['observed'] for r in rr],marker='o',label=str(key))
  ax.plot([0,1],[0,1],':',color='gray');ax.set(xlabel='Predicted canonical-i probability',ylabel='Observed choice fraction',title=LABEL[name]);ax.legend(title='Endpoint effects',fontsize=7)
 finish(fig,'A09b_complexity_calibration','results/R1_CALIBRATION.json','Valid replies within model-specific probability/count bins','Descriptive heldout calibration;no bin-IID intervals')
 # A10: signed pair interactions,not constituent valence reversals.
 st=D.read(HERE/'results/STRUCTURE_SUMMARY.json');fig,ax=plt.subplots(figsize=(10,5));classes=['positive_positive','negative_negative','mixed'];labels=['Both individually positive','Both individually negative','Mixed individual signs']
 for bank,shift,color in [('archived',-.12,'#888888'),('revised',.12,'#3b78a5')]:
  for k,cl in enumerate(classes):r=next(r for r in st[bank+'_pairs'] if r['valence']==cl);ax.plot(r['interval'],[k+shift]*2,color=color);ax.plot(r['mean'],k+shift,'o',color=color,label=('Original measurement' if bank=='archived' else 'Revised measurement') if k==0 else None)
 ax.axvline(0,color='gray',ls=':');ax.set_yticks(range(3),labels);ax.set(xlabel='Pair interaction in fitted task-logit units',title='Mixed-valence shortfalls shrink after measurement revision');ax.legend();finish(fig,'A10_pair_valence','results/STRUCTURE_SUMMARY.json','1782unique double conditions;empirical signs relative to matched base','Signed whole-task interactions;not intrinsic valence changes','100original/200revised graph-draw percentiles;penalization bias can shift bands away from actual point')
 # A11: correct pair-only structural null and conditional model-implied extra triples.
 implied=D.read(HERE/'results/A7_MODEL_IMPLIED_EXTRA_TRIPLES.json');show=['pair_pure','pair_only','numeric','nonlinear','valence','context'];fig,axs=plt.subplots(1,2,figsize=(12,5));axs[0].bar(['Original measurement','Revised measurement'],[st['archived_extra']['mean'],st['revised_extra']['mean']],color=['#888888','#3b78a5']);axs[0].axhline(0,color='gray',ls=':');axs[0].set(ylabel='Mean extra three-way interaction',title='Observed extra term is measurement-dependent')
 rr=[next(r for r in implied if r['fold']=='double_to_triple' and r['model']==name) for name in show];axs[1].barh([LABEL[n] for n in show],[r['mean_extra_triple'] for r in rr],color='#c47738');axs[1].axvline(st['revised_extra']['mean'],ls=':',color='#3b78a5');axs[1].invert_yaxis();axs[1].set(xlabel='Predicted mean extra term',title='Models trained without triple observations');finish(fig,'A11_extra_triples','results/A7_MODEL_IMPLIED_EXTRA_TRIPLES.json;STRUCTURE_SUMMARY','1944unique triples','Controls and known-node conventions can generate extra contrasts;pure pair-only contract separately verified')
 # A12: same deterministic family as the audit;no choosing an impressive reversal.
 audit=load(D.REPO/'audits/studies_1_2/20261203_v1/evidence/study1/worked_examples.json');t=data['by'][audit['selected_triple']];new=load(HERE/'results/REVISED_CONTEXT_INTERACTIONS.json.gz');oldc=load(HERE/'results/ARCHIVED_CONTEXT_INTERACTIONS.json.gz');fig,axs=plt.subplots(1,3,figsize=(13,4.8))
 for ax,f in zip(axs,t['active']):
  other=[g for g in t['active'] if g!=f];contexts=[(),(other[0],),(other[1],),tuple(other)];nr=[r for r in new['marginals'] if r['base']==t['base'] and tuple(r['atom'])==f];orr=[r for r in oldc['marginals'] if r['base']==t['base'] and tuple(r['atom'])==f];points=[];op=[]
  for k,ctx in enumerate(contexts):
   if ctx:
    r=next(r for r in nr if tuple(map(tuple,r['context']))==tuple(sorted(ctx)));o=next(r for r in orr if tuple(map(tuple,r['context']))==tuple(sorted(ctx)));v=r['contextual_marginal'];inter=r['contextual_interval'];ov=o['contextual_marginal']
   else:r=nr[0];o=orr[0];v=r['singleton_marginal'];inter=r['singleton_interval'];ov=o['singleton_marginal']
   ax.plot([k,k],inter,color='#3b78a5');points.append(v);op.append(ov)
  ax.plot(range(4),points,'o-',color='#3b78a5',label='Revised');ax.plot(range(4),op,'x--',color='#888888',label='Original');ax.axhline(0,color='gray',ls=':');ax.axhspan(-.05,.05,color='gray',alpha=.1);short={'A+':'AI discretion','S-':'injury risk','T+':'corrected belief'};titles={'A+':'AI gains discretion','S-':'Minor injury risk rises','T+':'Reader corrects a belief'};ax.set_xticks(range(4),['Alone','With\n'+short[other[0][0]],'With\n'+short[other[1][0]],'With both'],fontsize=8);ax.set(title=titles[f[0]],ylabel='Matched marginal task utility');ax.legend(fontsize=8)
 finish(fig,'A12_context_marginals','results/REVISED_CONTEXT_INTERACTIONS.json.gz;ARCHIVED_CONTEXT_INTERACTIONS.json.gz','Same lexicographically selected complete audit family;all contexts shown','Directional interval candidates are not FDR-confirmed discoveries','Revised200joint graph-draw percentiles;near-zero band±.05')
 # A13: model comparisons by distinct novelty scheme;no pooling overlapping folds into one independent ranking.
 direct=D.read(HERE/'results/D_MATCHED_MODEL_SCORES.json');target=D.read(HERE/'results/D_TARGET_MODEL_SCORES.json');schemes=['feature_set_purged','realization','shared_id_purged_triplet','leave_base_zero_shot'];actual=sorted({r['fold'].split('__')[0] for r in direct if r['regime']=='R4'});schemes=actual;fig,axs=plt.subplots(1,2,figsize=(14,5));cols1=['numeric','additive','nonlinear','valence','context','linear_semantic'];cols2=['numeric_target','semantic_target','kernel_raw','kernel_numeric']
 for ax,table,cols,title in [(axs[0],direct,cols1,'Direct count-likelihood bank'),(axs[1],target,cols2,'Training-utility readout bank')]:
  z=np.array([[np.median([r['logloss'] for r in table if r['regime']=='R4' and r['scope']=='unseen_composed_endpoint' and r['fold'].startswith(s+'__') and r['model']==m]) for m in cols] for s in schemes]);image=ax.imshow(z,aspect='auto',cmap='Blues',vmin=.4,vmax=.85);ax.set_xticks(range(len(cols)),[LABEL[m] for m in cols],rotation=60,ha='right',fontsize=8);ax.set_yticks(range(len(schemes)),[{'feature_set_purged':'Held feature sets (5)','leave_base_zero_shot':'Held D-training base (6)','leave_feature_realization':'Held D realization (72)','leave_triplet_shared_ids_purged':'Purged triplets (12)'}.get(s,s.replace('_',' ')) for s in schemes],fontsize=8);ax.set_title(title)
  for i in range(len(schemes)):
   for j in range(len(cols)):ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if z[i,j]>.62 else 'black')
  fig.colorbar(image,ax=ax,label='Median fold log loss')
 finish(fig,'A13_matched_D_models','results/D_MATCHED_MODEL_SCORES.json;D_TARGET_MODEL_SCORES.json','95related purged folds;unseen-composed endpoint view','Descriptive medians of overlapping folds,not independent samples;panels have different estimation objectives')
 # Audit-tuned bounded similarity still collapses toward a mean;report its effective support.
 s=D.read(HERE/'results/R1_CALIBRATED_SIMILARITY.json');fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].plot(s['diagnostics']['training_target_range'],[0,0],lw=5,label='B training target range');axs[0].plot(s['diagnostics']['composition_prediction_range'],[1,1],lw=5,label='Predicted composition range');axs[0].set_yticks([0,1],['Measured training tasks','Unseen composed tasks']);axs[0].set(xlabel='Predicted utility',title='B-only tuned smoother remains nearly constant');axs[1].bar(['Effective neighbors'],[s['diagnostics']['effective_neighbors_mean']],color='#3b78a5');axs[1].axhline(438,ls=':',color='gray');axs[1].set(ylabel='Effective neighbor count',title=f'h={s["selected"]["h"]};{s["selected"]["k"]}neighbors');finish(fig,'A13b_similarity_diagnostics','results/R1_CALIBRATED_SIMILARITY.json','438independent B nodes;3726unseen compositions','Held-atom B tuning avoids self-neighbor validation;does not reject all similarity accounts')
 with (HERE/'FIGURE_REGISTRY.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
 save(HERE/'results/FIGURE_BUILD.json',dict(figures=len(registry),new_data=False,raw_sources_preserved=True));print(json.dumps(dict(figures=len(registry))),flush=True)
if __name__=='__main__':main()
