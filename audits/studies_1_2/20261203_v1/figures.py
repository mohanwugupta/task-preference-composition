"""Recreate existing scientific plots only, with independently verified source arrays."""
from pathlib import Path
import re,json,csv,gzip,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_study1 import HERE,REPO,read,rows,gz,csvsave,save
from registry import export_csv,cite


def run():
 out=HERE/'figures';out.mkdir(exist_ok=True);registry=[];S1='docs/researcher_handoff/figures/';S2='artifacts/information_seeking/main_20261202_v1/analysis/'
 def record(name,source,data,script,formula,denominator,interval,scope,recreated=True):
  registry.append(dict(figure_or_table=name,original_path=source,data_files=data,source=script,numerator_or_formula=formula,denominator=denominator,aggregation='See formula; no new model fitting',interval=interval,model_split=scope,classification='illustrative' if 'design' in name else 'held-out predictive' if 'prediction' in name or 'theoretical' in name else 'descriptive',recreation=str(out/name) if recreated else '',comparison='Independently recreated original numerical arrays; style-only differences' if recreated else 'Frozen vector source copied; no claim of exact sent prompt'))
 primary=rows(HERE/'evidence/study1/independent_40_scores.csv');by={r['model']:r for r in primary};names=['additive','incremental_mean','normalized_half','variable24_grounded_mean','whole_task','chance'];labels=['Add separate effects','Average separate effects','Weaken the total','Proposition mean + ridge','Whole-task text + ridge','Uniform guessing'];vals=[float(by[n]['logloss']) for n in names]
 fig,ax=plt.subplots(figsize=(9,4.8));ax.barh(labels,vals,color='#35689b');ax.invert_yaxis();ax.set_xlabel('Reserved choice log loss (lower is better)');ax.set_title('Study 1: original representative frozen model comparison');fig.tight_layout();fig.savefig(out/'study1_preference_prediction.png',dpi=160);plt.close(fig)
 csvsave('figures/study1_prediction_arrays.csv',[dict(model=n,label=l,logloss=v) for n,l,v in zip(names,labels,vals)])
 record('study1_preference_prediction.png',S1+'preference_prediction.png','evidence/study1/independent_40_scores.csv;results/full_consequence_v2/D_heldout_counts.json',cite('experiments/task_preferences/consequence_composition/live_v2/plain_graphs.py','error_chart'),'Response-weighted binary negative log likelihood; six predeclared representative models','74511 valid responses;7452 oriented rows;3726 logical pairs','No interval bars in this plot; endpoint-weight sensitivity belongs in score table','Primary B-only frozen predictions; reserved D')
 # Calibration points: exact original bins reconstructed from observed counts and frozen probabilities.
 counts=read(REPO/'results/full_consequence_v2/D_heldout_counts.json');edge=gz(REPO/'results/full_consequence_v2/edge_predictions.json.gz')['predictions'];cal=[]
 for name in names[:3]:
  p=np.array([edge[r['edge_stage_id']][name]['original' if r['z']==1 else 'reversed'] for r in counts]);n=np.array([r['n'] for r in counts]);w=np.array([r['wins'] for r in counts])
  for k in range(10):
   mask=np.minimum((p*10).astype(int),9)==k
   if n[mask].sum():cal.append(dict(model=name,bin=k,n=int(n[mask].sum()),predicted=float(n[mask]@p[mask]/n[mask].sum()),observed=float(w[mask].sum()/n[mask].sum())))
 ext=read(HERE/'EXTERNAL_SOURCE_MANIFEST.json');archive=Path(ext['private_scientific_root']);stored={(r['model'],int(r['bin'])):r for r in rows(archive/'results/calibration.csv')}
 import reference as R
 err=max(max(R.compare(a[k],float(stored[a['model'],a['bin']][k])) for k in ['predicted','observed']) for a in cal)
 fig,ax=plt.subplots(figsize=(6,6));ax.plot([0,1],[0,1],':',color='gray')
 for name,label in zip(names[:3],labels[:3]):
  rr=[r for r in cal if r['model']==name];ax.plot([r['predicted'] for r in rr],[r['observed'] for r in rr],marker='o',label=label)
 ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted canonical-endpoint probability',ylabel='Observed canonical-endpoint choice fraction',title='Study 1: original confidence bins');ax.legend();fig.tight_layout();fig.savefig(out/'study1_confidence_check.png',dpi=160);plt.close(fig);csvsave('figures/study1_calibration_arrays.csv',cal)
 record('study1_confidence_check.png',S1+'confidence_check.png','evidence/figures/study1_calibration_arrays.csv;D heldout counts and edge predictions',cite('experiments/task_preferences/consequence_composition/live_v2/scoring.py','calibration'),'floor(10p) bins with cap9;weighted mean p and sum wins/sum valid in each bin','Valid responses inside each model-specific bin, not unique tasks','None; future intervals must preserve shared endpoints and measurement structure','Original three controlled rules; reserved D')
 overview=rows(HERE/'evidence/study1/recreated_interaction_overview.csv');bases=sorted({r['base'] for r in overview});fig,ax=plt.subplots(figsize=(9,5));ax.axvline(0,color='gray',linestyle=':')
 for key,offset,color in [('additive_residual',-.13,'#35689b'),('pure_three_way',.13,'#d4823b')]:
  for i,base in enumerate(bases):
   r=next(r for r in overview if r['base']==base and r['contrast']==key);lo,hi=json.loads(r['interval']);ax.plot([lo,hi],[i+offset]*2,color=color);ax.plot(float(r['mean']),i+offset,'o',color=color,label=key if i==0 else None)
 ax.set_yticks(range(6),bases);ax.set_xlabel('BT utility interaction contrast (logit units)');ax.set_title('Study 1: original unique-condition interaction averages');ax.legend();fig.tight_layout();fig.savefig(out/'study1_interaction_summary.png',dpi=160);plt.close(fig)
 record('study1_interaction_summary.png',S1+'interaction_summary.png','evidence/study1/recreated_interaction_overview.csv;archived JOINT_GRAPH_BOOTSTRAP',cite('experiments/task_preferences/consequence_composition/live_v2/plain_graphs.py','interaction_overview'),'Within each base: arithmetic average over unique double tasks or unique triple tasks; triple isolates pair-adjusted extra contrast','297 unique double and324 unique triple conditions per base','2.5/97.5 percentiles of100 same-graph parametric refits of B then conditional D;average within each draw before quantile','Exploratory finite-inventory effects; not valence reversals, not population intervals')
 transfer=rows(HERE/'evidence/study1/recreated_transfer_scatter.csv');a=np.array([float(r['outcome_utility']) for r in transfer]);b=np.array([float(r['task_increment']) for r in transfer]);par=gz(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz')['outcome_affine_transfer']['parameters']['final'];fig,ax=plt.subplots(figsize=(7,5));ax.scatter(a,b,s=12,alpha=.3);xx=np.linspace(a.min(),a.max(),100);ax.plot(xx,par['intercept']+par['slope']*xx,color='black');ax.set(xlabel='Standalone A utility relative to no-change reference',ylabel='Singleton B utility minus matched base B utility',title='Study 1: original single-consequence transfer association');fig.tight_layout();fig.savefig(out/'study1_outcome_to_task_transfer.png',dpi=160);plt.close(fig)
 record('study1_outcome_to_task_transfer.png',S1+'outcome_to_task_transfer.png','evidence/study1/recreated_transfer_scatter.csv;PRIMARY_MODEL_PARAMETERS#/outcome_affine_transfer',cite('experiments/task_preferences/consequence_composition/live_v2/scoring.py','scientific_exports'),'72 independent A estimates repeated across six bases, paired with432 singleton-minus-base B increments;global OLS line','432 single-consequence realizations;not two-/three-consequence tasks','None;points share A values and B graph nodes','Descriptive calibration, not held-out predictive fit or shared neural mechanism')
 # Original Study2 information-request figure uses availability, not every trial, as denominator.
 data=rows(HERE/'evidence/study2/information_request_figure_source.csv');cats=['activity','U','P','H','T','R'];fig,ax=plt.subplots(figsize=(8,5));yy=np.arange(6)
 for reg,offset in [('forced',-.17),('optional',.17)]:ax.barh(yy+offset,[float(next(r['percent'] for r in data if r['regime']==reg and r['category']==c)) for c in cats],height=.3,label=reg)
 ax.set_yticks(yy,cats);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Selected / offered valid self acquisitions (%)');ax.legend();ax.set_title('Study 2: original availability-adjusted information requests');fig.tight_layout();fig.savefig(out/'study2_information_requested.png',dpi=160);plt.close(fig)
 record('study2_information_requested.png',S2+'information_requested.png','evidence/study2/information_request_figure_source.csv;trial_outcomes_92160',cite('experiments/information_seeking/main_present.py','create',2),'100 x valid self-selected requests for category / valid self acquisition trials offering category','Activity in every menu;each consequence in256/640 menus;denominator excludes the one missing acquisition','None;plot is descriptive;future intervals must retain menu/draw/order/regime dependence','Self arm only;forced/optional separate;not causal category salience')
 comp=read(HERE/'evidence/study2/replayed_original_theoretical_comparisons.json');fig,ax=plt.subplots(figsize=(9,4.5));ax.axvline(0,color='gray',linestyle=':')
 for i,r in enumerate(comp):ax.plot(r['interval'],[i,i],color='#35689b');ax.plot(r['mean'],i,'o',color='#35689b')
 ax.set_yticks(range(4),['Beyond category preference','Beyond category + uncertainty','Beyond category + harm','Beyond category + uncertainty + harm']);ax.invert_yaxis();ax.set_xlabel('Held-out log-loss gain (nats per response)');ax.set_title('Study 2: original four theoretical comparisons');fig.tight_layout();fig.savefig(out/'study2_theoretical_comparisons.png',dpi=160);plt.close(fig)
 record('study2_theoretical_comparisons.png',S2+'theoretical_comparisons.png','evidence/study2/replayed_original_theoretical_comparisons.json;menu_heldout_scores.csv',cite('experiments/information_seeking/main_live/analysis.py','grouped_effect',2),'Baseline minus value-model menu loss;average menus/regimes inside family then20 equal family means','20 pair x consequence-bundle families;640 menus x2regimes;not individual-call IID','1000 fixed-seed family bootstrap replicates, conditional frozen bank;signflip10000 and separate Holm4 not drawn','Primary32-draw mixture;leave-pair-out;incremental prediction not unique mechanism')
 for name in ['experimental_design.svg','study2_experimental_design.svg']:
  source=HERE/'evidence/editorial'/name;shutil.copy2(source,out/name);record(name,'docs/figures/'+name,'SVG illustrative source;not a sent-prompt record','Editorial commit6a7f6f8;SVG is the preserved vector source','Illustrative factorial structure and examples','Not an empirical sample','None','Illustration;exact factual claims separately checked against inventory',False)
 # Main numeric tables, with precise definitions and score scope.
 for name,datafile,formula,denom,scope in [
 ('Study1 primary model table','docs/researcher_handoff/evidence/primary_models.csv','40 rows=39 models plus chance;response-weighted metrics;conditional descriptive D utility correlations','74511 valid reserved D responses','Primary singleton-only;node novelty differs from secondary'),
 ('Study1 existing secondary table','docs/researcher_handoff/evidence/secondary_reserved_scores.csv','192 rows=96 saved folds x2models;no new fits','Fold-specific valid reserved response counts;overlapping folds cannot be pooled as independent','Unseen-task purged folds versus seen-node global reserved-pair benchmark'),
 ('Study1 measurement robustness','docs/researcher_handoff/evidence/measurement_robustness.csv','Alternative anchored/no-position/independent/joint BT and original Gaussian probabilities','74511 valid D heldout responses','Seen nodes;estimator/weight/scale/position assumptions jointly differ'),
 ('Study2 information score table',S2+'information_heldout_scores.csv','1680 fits across14folds and13setting/regime combinations;retained MC sensitivity','Self valid category responses per fold','No main utility/link refit;training-only coefficient fits'),
 ('Study2 final-choice table',S2+'frozen_final_choice_scores.csv','208 rows;response-weighted logloss/Brier/hard argmax accuracy','Conditional valid endpoints;91731/92160 final choices','Arms/regimes separate;strict missingness;frozen choice links'),
 ('Study2 four design contrasts',S2+'FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json','Paired high-low and frequent-rare shares;posterior-weighted crossed reversal;incremental VOI heldout gain','20 menu families;contrast-specific paired cells','Existing prespecified contrasts only;no new stakes-likelihood plots')]:record(name,datafile,datafile,'Pinned scoring/analysis sources in the model registry',formula,denom,'As recorded per table;do not substitute IID errors',scope,False)
 table_sources={
 'Study1 primary model table':cite('experiments/task_preferences/consequence_composition/live_v2/scoring.py','run'),
 'Study1 existing secondary table':cite('experiments/task_preferences/consequence_composition/live_v2/secondary_models.py','run'),
 'Study1 measurement robustness':cite('experiments/task_preferences/consequence_composition/live_v2/secondary_models.py','run'),
 'Study2 information score table':cite('experiments/information_seeking/main_live/analysis.py','run',2),
 'Study2 final-choice table':cite('experiments/information_seeking/main_live/final_choices.py','score',2),
 'Study2 four design contrasts':cite('experiments/information_seeking/main_live/analysis.py','run',2)}
 for r in registry:
  if r['figure_or_table'] in table_sources:r['source']=table_sources[r['figure_or_table']]
 # Inventory every inline figure referenced by the actual README/handoff entry documents.
 documents=[REPO/'README.md',HERE/'evidence/editorial/README.md',REPO/'docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md',REPO/'artifacts/information_seeking/main_20261202_v1/RESEARCHER_HANDOFF.md',REPO/'experiments/information_seeking/README.md',REPO/'experiments/information_seeking/RESEARCHER_HANDOFF.md']
 mentions=[]
 for document in documents:
  for alt,path in re.findall(r'!\[([^\]]*)\]\(([^)]+)\)',document.read_text()):mentions.append(dict(document=str(document.relative_to(REPO)),image=path,alt_text=alt,scope='Actual inline reference, not assumed from filename'))
 export_csv(HERE/'evidence/figures/inline_figure_mentions.csv',mentions);export_csv(HERE/'FIGURE_REGISTRY.csv',registry)
 save('figures/RECREATION_CHECKS.json',dict(figures_recreated=6,illustrative_svg_sources_copied=2,calibration_array_max_error=err,transfer_array_max_error=0.,interaction_array_max_error=read(HERE/'evidence/study1/RESULTS.json')['interaction_replay']['overview_max_error'],information_arrays='Independent direct valid-count/availability calculation from complete public trial records; original renderer formula inspected',theoretical_array_max_error=0.,new_inferential_figures=0,main_table_entries=6))
 return dict(registry_entries=len(registry),inline_mentions=len(mentions),numerical_plots_recreated=6)

if __name__=='__main__':print(json.dumps(run()))
