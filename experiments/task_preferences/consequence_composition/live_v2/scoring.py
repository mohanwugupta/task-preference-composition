"""Prospectively specified finite-inventory scoring with actual response denominators."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
from scipy.stats import spearmanr,pearsonr
from scipy.special import expit,ndtr
from ..common import read,freeze,sha,csv_write,canonical
from ..semantic_v2.workflow import load
from ..composition import contrasts,controlled_predictions
from ..evaluation import paired_logloss,joint_bootstrap
from ..measurement import probability
from .collector import aggregate
from .journal import FastJournal


def metrics(rows,prediction):
    n=np.array([r['n'] for r in rows],float);w=np.array([r['wins'] for r in rows],float)
    p=np.clip(np.asarray(prediction,float),1e-12,1-1e-12)
    if not len(n) or n.sum()<=0 or np.any(w<0) or np.any(w>n) or p.shape!=n.shape:raise ValueError('Invalid score alignment/counts')
    pooled={}
    for k,(r,v) in enumerate(zip(rows,p)):
        key=r.get('edge_stage_id',(r.get('i',k),r.get('j',k)));a=pooled.setdefault(key,[0.,0.,0.]);a[0]+=r['n'];a[1]+=r['wins'];a[2]+=r['n']*v
    majority=[];ties=0
    for N,W,P in pooled.values():
        if N<=0:continue
        observed=W/N;pred=P/N;ties+=observed==.5
        majority.append(.5 if observed==.5 or pred==.5 else float((observed>.5)==(pred>.5)))
    return dict(majority_edge_accuracy=float(np.mean(majority)),logical_edges=len(majority),tied_observed_majorities=int(ties),logloss=float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum()),
        brier=float((w*(1-p)**2+(n-w)*p**2).sum()/n.sum()),valid_responses=int(n.sum()),oriented_rows=len(rows),
        accuracy=float((w*(p>.5)+(n-w)*(p<.5)+.5*n*(p==.5)).sum()/n.sum()))


def calibration(rows,prediction):
    n=np.array([r['n'] for r in rows],float);w=np.array([r['wins'] for r in rows],float);p=np.asarray(prediction,float)
    result=[]
    for k in range(10):
        ix=np.minimum((p*10).astype(int),9)==k
        if n[ix].sum():result.append(dict(bin=k,n=int(n[ix].sum()),predicted=float(np.dot(n[ix],p[ix])/n[ix].sum()),observed=float(w[ix].sum()/n[ix].sum())))
    return result


def interaction_rows(tasks,utilities):
    lookup={(t['base'],tuple(sorted(tuple(p) for p in t['active']))):t['id'] for t in tasks};rows=[]
    for t in tasks:
        if t['n_features']<2:continue
        active=tuple(sorted(tuple(p) for p in t['active']));values={}
        for k in range(len(active)+1):
            for sub in combinations(active,k):values[sub]=utilities[lookup[t['base'],sub]]
        rows.append(dict(task_id=t['id'],base=t['base'],active=t['active'],triplets=t['triplets'],n_features=t['n_features'],**contrasts(values,active)))
    return rows


def marginal_rows(tasks,utilities):
    lookup={(t['base'],tuple(sorted(tuple(p) for p in t['active']))):t['id'] for t in tasks};rows=[]
    for t in tasks:
        active=tuple(sorted(tuple(p) for p in t['active']))
        for fr in active:
            rest=tuple(p for p in active if p!=fr);baseline=lookup[t['base'],()];one=lookup[t['base'],(fr,)];context=lookup[t['base'],rest]
            delta=utilities[t['id']]-utilities[context];single=utilities[one]-utilities[baseline]
            rows.append(dict(task_id=t['id'],context_task_id=context,baseline_task_id=baseline,singleton_task_id=one,base=t['base'],feature=fr[0],realization=fr[1],n_context=len(rest),marginal_effect=delta,singleton_effect=single,sign_reversal=bool(delta*single<0),magnitude_change=delta-single,triplets=t['triplets']))
    return rows


def scoring_protocol():
    return dict(primary='Response-weighted reserved D choice log loss for every frozen singleton-derived model; additive comparator',
        secondary=['B-only prediction MAE/RMSE/Spearman/Pearson against D_train conditional BT estimates, descriptive measurement targets',
        'Reserved choice calibration, Brier, response accuracy, pooled logical-edge majority accuracy, fixed0.5 chance reference and both option orders','Per-base, triplet and composition-size strata with shared-task dependence',
        'Nested composition-trained unseen-task and reserved-pair scores separately','Local pair contrasts and pure three-way contrasts, marginal sign reversals',
        'Stage B to D repeated-edge drift and position sensitivity','BT versus original normalized heteroskedastic Gaussian robustness, including independent D-only anchored fit'
        ,'Prospectively frozen primary models scored separately on D anchor/deletion/drift observations'],
        uncertainty=dict(endpoint_weights=1000,graph_parametric_refits=100,seed=42,interpretation='Finite inventory, conditional fitted choice model; endpoint intervals conditional on predictions, not population confidence intervals. Joint refits propagate B anchor uncertainty into D utilities/contrasts. No iid-edge or arbitrary-task-population claim.'),
        multiplicity='Per-feature/triplet interaction/sign summaries are exploratory; do not select winner claims using unadjusted local intervals',
        invalid='Strict parser, no resampling, actual valid denominators; missingness diagnostics and full attempted counts retained')


def scientific_exports(root,out,data,A,B,interactions,draws):
    """Static scientific exports; numerical source tables accompany every plot."""
    import matplotlib.pyplot as plt
    tasks=data['tasks'];lookup={(t['base'],tuple(map(tuple,t['active']))):t['id'] for t in tasks}
    atoms={(o['feature'],int(o['realization'])):o['id'] for o in data['outcomes']};points=[]
    for t in tasks:
        if t['n_features']!=1:continue
        f,r=t['active'][0];points.append(dict(task_id=t['id'],base=t['base'],feature=f,realization=r,
            outcome_utility=A['utilities'][atoms[f,int(r)]]-A['utilities'][data['reference']['id']],
            task_increment=B['utilities'][t['id']]-B['utilities'][lookup[t['base'],()]]))
    csv_write(out/'outcome_task_calibration.csv',points)
    model=read(root/'predictions/PRIMARY_MODEL_PARAMETERS.json')['outcome_affine_transfer']['parameters']['final']
    fig,ax=plt.subplots(figsize=(7,5))
    for base in sorted({r['base'] for r in points}):
        p=[r for r in points if r['base']==base];ax.scatter([r['outcome_utility'] for r in p],[r['task_increment'] for r in p],s=12,alpha=.6,label=base)
    x=np.linspace(min(r['outcome_utility'] for r in points),max(r['outcome_utility'] for r in points),100)
    ax.plot(x,model['intercept']+model['slope']*x,'k-',label='B-only affine calibration')
    ax.set(xlabel='Standalone outcome utility (A reference scale)',ylabel='Baseline-centred task increment (B logit scale)');ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/('outcome_task_calibration.'+ext),dpi=180)
    plt.close(fig)
    bases=sorted({r['base'] for r in interactions});triplets=sorted({s for r in interactions for s in r['triplets']});cells=[]
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,(size,key,title) in zip(axes,[(2,'additive_residual','Pair interaction'),(3,'pure_three_way','Pure three-way interaction')]):
        bank=np.array([[r[key] if r[key] is not None else np.nan for r in draw] for draw in draws]);matrix=np.full((len(bases),len(triplets)),np.nan)
        for i,base in enumerate(bases):
            for j,triplet in enumerate(triplets):
                idx=[k for k,r in enumerate(interactions) if r['base']==base and triplet in r['triplets'] and r['n_features']==size]
                if not idx:continue
                value=float(np.mean([interactions[k][key] for k in idx]));matrix[i,j]=value;interval=np.quantile(bank[:,idx].mean(1),[.025,.975]).tolist()
                cells.append(dict(base=base,triplet=triplet,contrast=key,unique_tasks=len(idx),mean_logit_contrast=value,parametric_interval=interval,scope='Exploratory finite inventory, shared-task graph bootstrap; overlapping memberships'))
        scale=max(float(np.nanmax(np.abs(matrix))),1e-8);im=ax.imshow(matrix,cmap='coolwarm',vmin=-scale,vmax=scale,aspect='auto')
        ax.set_xticks(range(len(triplets)),triplets,rotation=45);ax.set_yticks(range(len(bases)),bases);ax.set_title(title);fig.colorbar(im,ax=ax,label='Mean BT logit contrast')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/('interaction_heatmaps.'+ext),dpi=180)
    plt.close(fig);csv_write(out/'interaction_cell_summaries.csv',cells)
    generation=read(root/'semantic/FEATURE_RECORDS.json');annotations={a['feature_id']:a for rec in read(root/'semantic/REVIEW_RECORDS.json') for a in rec['annotations']}
    from collections import Counter
    counts=Counter()
    for rec in generation:
        for feature in rec['features']:counts[rec['job']['arm'],annotations.get(feature['feature_id'],{}).get('support','unreviewed')]+=1
    csv_write(out/'semantic_support_counts.csv',[dict(arm=arm,support=support,feature_instances=count) for (arm,support),count in sorted(counts.items())])
    fallback=[]
    for folder in sorted((root/'semantic_cache').iterdir()):
        if not folder.is_dir() or not (folder/'rows.json').exists():continue
        rows=read(folder/'rows.json');fallback.append(dict(arm=folder.name,tasks=len(rows),fallback_tasks=sum(r['fallback'] for r in rows),mean_raw_features=float(np.mean([r['raw_count'] for r in rows])),mean_pooled_features=float(np.mean([len(r['rows']) for r in rows])),raw_duplicate_instances=sum(r['duplicate_count'] for r in rows)))
    csv_write(out/'semantic_fallback_summary.csv',fallback)


def run(root):
    root=Path(root);out=root/'results'
    if (out/'RESULTS_SEAL.json').exists():return
    if not (root/'phases/D_heldout_complete.json').exists():raise PermissionError('Reserved D incomplete')
    config=read(root/'config.json');data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json');tasks=data['tasks'];byid={t['id']:t for t in tasks}
    missing_semantic=[r['job']['job_id'] for r in read(root/'semantic/FEATURE_RECORDS.json') if r.get('missing_response')]
    unusable_semantic=[r['job']['job_id'] for r in read(root/'semantic/FEATURE_RECORDS.json') if r.get('unusable_generation')]
    phase_reparsed=sum(bool(r.get('phase_aware_reparse')) for r in read(root/'semantic/REVIEW_RECORDS.json'))
    unreviewed=sum(bool(r.get('unreviewed')) for r in read(root/'semantic/REVIEW_RECORDS.json'))
    refused_reviews=sum(bool(r.get('unreviewed')) and r.get('http_status')==400 for r in read(root/'semantic/REVIEW_RECORDS.json'))
    partial_reviews=sum(bool(r.get('partial_review')) for r in read(root/'semantic/REVIEW_RECORDS.json'))
    rows=aggregate(root,'D','heldout');train=aggregate(root,'D','train');B=read(root/'fits/B_BT.json');D=read(root/'secondary/D_conditional_BT.json')
    frozen=read(root/'predictions/edge_predictions.json')['predictions'];tp=read(root/'predictions/task_predictions.json')['predictions'];models=read(root/'predictions/PREDICTIONS_SEAL.json')['models']
    out.mkdir(exist_ok=True);freeze(out/'SCORING_PROTOCOL.json',scoring_protocol())
    predictions={m:[frozen[r['edge_stage_id']][m]['original' if r['z']==1 else 'reversed'] for r in rows] for m in models}
    summary=[];strata=[];cal=[];train_scores=[]
    predictions['chance']=[.5]*len(rows)
    for m in models:
        comparison=paired_logloss(rows,predictions[m],predictions['additive'])
        freeze(out/'endpoint_intervals'/f'{m}.json',comparison)
        testids=[t['id'] for t in tasks if t['n_features']>=2];a=np.array([tp[k][m] for k in testids]);b=np.array([D['utilities'][k] for k in testids])
        entry=dict(model=m,**metrics(rows,predictions[m]),difference_vs_additive=comparison['difference'],endpoint_interval=comparison['endpoint_interval'],
            descriptive_utility_MAE=float(np.abs(a-b).mean()),descriptive_utility_RMSE=float(np.sqrt(np.mean((a-b)**2))),
            descriptive_Spearman=float(spearmanr(a,b).statistic) if np.ptp(a)>0 else None,
            descriptive_Pearson=float(pearsonr(a,b).statistic) if np.ptp(a)>0 else None)
        summary.append(entry)
        for z in (1,-1):
            ix=[i for i,r in enumerate(rows) if r['z']==z]
            strata.append(dict(model=m,stratum='option_order',label=str(z),**metrics([rows[i] for i in ix],[predictions[m][i] for i in ix])))
        edgeclasses={e['edge_stage_id']:e['edge_class'] for e in read(root/'GRAPH_DESIGN.json')['D']}
        for kind in ('anchor','deletion','drift'):
            selected=[r for r in train if edgeclasses[r['edge_stage_id']]==kind]
            pp=[frozen[r['edge_stage_id']][m]['original' if r['z']==1 else 'reversed'] for r in selected]
            additive=[frozen[r['edge_stage_id']]['additive']['original' if r['z']==1 else 'reversed'] for r in selected]
            a_metrics=metrics(selected,additive);m_metrics=metrics(selected,pp)
            train_scores.append(dict(model=m,edge_class=kind,**m_metrics,difference_vs_additive=m_metrics['logloss']-a_metrics['logloss']))
        cal.extend(dict(model=m,**r) for r in calibration(rows,predictions[m]))
        masks={('base',base):[i for i,r in enumerate(rows) if byid[r['i']]['base']==base and byid[r['j']]['base']==base] for base in sorted({t['base'] for t in tasks})}
        masks.update({('composition_size',str(k)):[i for i,r in enumerate(rows) if max(byid[r['i']]['n_features'],byid[r['j']]['n_features'])==k] for k in (2,3)})
        masks.update({('triplet',s):[i for i,r in enumerate(rows) if s in set(byid[r['i']]['triplets']) & set(byid[r['j']]['triplets'])] for s in sorted({s for t in tasks for s in t['triplets']})})
        for (kind,label),ix in masks.items():
            if ix:strata.append(dict(model=m,stratum=kind,label=label,**metrics([rows[i] for i in ix],[predictions[m][i] for i in ix])))
    chance=metrics(rows,predictions['chance']);summary.append(dict(model='chance',**chance,difference_vs_additive=chance['logloss']-metrics(rows,predictions['additive'])['logloss'],endpoint_interval=None,descriptive_utility_MAE=None,descriptive_utility_RMSE=None,descriptive_Spearman=None,descriptive_Pearson=None))
    csv_write(out/'primary_training_era_scores.csv',train_scores)
    csv_write(out/'primary_models.csv',summary);freeze(out/'PRIMARY_SUMMARY.json',summary);csv_write(out/'calibration.csv',cal);csv_write(out/'stratified_choice_scores.csv',strata)
    held_index={(r['i'],r['j'],r['z']):r for r in rows};secondary_scores=[]
    for folder in sorted((root/'secondary').iterdir()):
        if not folder.is_dir():continue
        for kind in ('factorial','semantic_RBF'):
            path=folder/(kind+'_reserved_predictions.json')
            if not path.exists():continue
            saved=read(path);matched=[(held_index[p['i'],p['j'],p['z']],p['probability']) for p in saved]
            if matched:secondary_scores.append(dict(fold=folder.name,model=kind,**metrics([a for a,b in matched],[b for a,b in matched])))
    csv_write(out/'secondary_reserved_scores.csv',secondary_scores)
    interactions=interaction_rows(tasks,D['utilities']);csv_write(out/'local_interactions.csv',interactions)
    bootpath=out/'JOINT_GRAPH_BOOTSTRAP.json'
    if not bootpath.exists():freeze(bootpath,joint_bootstrap(data,graph,read(root/'fits/B_counts.json'),train,repetitions=100,seed=42))
    boot=read(bootpath);draws=[interaction_rows(tasks,draw['D']['utilities']) for draw in boot['draws']]
    intervals=[]
    for i,r in enumerate(interactions):
        row=dict(task_id=r['task_id'],base=r['base'],n_features=r['n_features'])
        for key in ('additive_residual','pair_interactions_sum','pure_three_way'):
            if r[key] is not None:
                v=[d[i][key] for d in draws];row[key]=r[key];row[key+'_interval']=np.quantile(v,[.025,.975]).tolist()
        intervals.append(row)
    csv_write(out/'local_interaction_intervals.csv',intervals)
    marginal=marginal_rows(tasks,D['utilities'])
    for row in marginal:
        delta=np.array([draw['D']['utilities'][row['task_id']]-draw['D']['utilities'][row['context_task_id']] for draw in boot['draws']])
        single=np.array([draw['B']['utilities'][row['singleton_task_id']]-draw['B']['utilities'][row['baseline_task_id']] for draw in boot['draws']])
        row['marginal_interval']=np.quantile(delta,[.025,.975]).tolist();row['magnitude_change_interval']=np.quantile(delta-single,[.025,.975]).tolist()
        row['bootstrap_sign_reversal_fraction']=float(np.mean(delta*single<0))
    csv_write(out/'marginal_effects.csv',marginal)
    feature_summary=[]
    for feature in sorted({r['feature'] for r in marginal}):
        for base in sorted({r['base'] for r in marginal}):
            selected=[r for r in marginal if r['feature']==feature and r['base']==base]
            if selected:feature_summary.append(dict(feature=feature,base=base,unique_marginal_contexts=len(selected),mean_effect=float(np.mean([r['marginal_effect'] for r in selected])),min_effect=float(min(r['marginal_effect'] for r in selected)),max_effect=float(max(r['marginal_effect'] for r in selected)),sign_reversals=sum(r['sign_reversal'] for r in selected),scope='Exploratory finite inventory summary; correlated shared tasks and contexts'))
    csv_write(out/'feature_marginal_summary.csv',feature_summary)
    # Drift is evaluated on exactly repeated, canonical oriented edges using actual denominators.
    brow={(r['i'],r['j'],r['z']):r for r in read(root/'fits/B_counts.json')};drift=[]
    for r in train:
        old=brow.get((r['i'],r['j'],r['z']))
        if old and old['n'] and r['n']:drift.append(dict(i=r['i'],j=r['j'],z=r['z'],B_n=old['n'],D_n=r['n'],B_fraction=old['wins']/old['n'],D_fraction=r['wins']/r['n'],change=r['wins']/r['n']-old['wins']/old['n']))
    csv_write(out/'stage_drift.csv',drift)
    sensitivity=[]
    for name in ('D_conditional_BT','D_no_position_BT','D_independent_BT','D_joint_BT'):
        fit=read(root/'secondary'/f'{name}.json');p=[probability(fit,r['i'],r['j'],r['z']) for r in rows]
        sensitivity.append(dict(model=name,**metrics(rows,p),position=fit['position']))
    gaussian=read(root/'secondary/D_SOURCE_THURSTONIAN.json');idx={s:str(i) for i,s in enumerate(gaussian['node_ids'])};u=gaussian['utilities']
    p=[float(ndtr((u[idx[r['i']]]['mean']-u[idx[r['j']]]['mean'])/np.sqrt(u[idx[r['i']]]['variance']+u[idx[r['j']]]['variance']+1e-5))) for r in rows]
    sensitivity.append(dict(model='original_Thurstonian',**metrics(rows,p),position=None));csv_write(out/'measurement_robustness.csv',sensitivity)
    # Static scientific exports with underlying CSVs; no hosted plotting service.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    ranked=sorted(summary,key=lambda r:r['logloss']);fig,ax=plt.subplots(figsize=(10,9));ax.barh([r['model'] for r in ranked],[r['logloss'] for r in ranked]);ax.invert_yaxis();ax.set_xlabel('Reserved choice log loss (lower is better)');fig.tight_layout()
    fig.savefig(out/'choice_logloss.png',dpi=180);fig.savefig(out/'choice_logloss.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,6));ax.plot([0,1],[0,1],'k--',lw=1)
    for m in ('additive','normalized_half','incremental_mean'):
        points=[r for r in cal if r['model']==m];ax.plot([r['predicted'] for r in points],[r['observed'] for r in points],marker='o',label=m)
    ax.set(xlabel='Predicted probability',ylabel='Observed choice fraction',xlim=(0,1),ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(out/'calibration.png',dpi=180);fig.savefig(out/'calibration.svg');plt.close(fig)
    scientific_exports(root,out,data,read(root/'fits/A_BT.json'),B,interactions,draws)
    from .plain_graphs import export as export_plain_graphs
    export_plain_graphs(root,out,data,summary,cal,interactions,draws)
    budget=FastJournal(root/'jobs.sqlite',30).report();best=ranked[0]
    native_missing=len(list((root/'choice_missing_dispositions').glob('*.json')))
    report=f'''# Full task-consequence composition results

All4,164 unique task conditions and72 atomic outcomes were retained. All12 triplets andsix bases remain. The amended forced-choice protocol passed the same99% gate. Original partial B responses remain separate; Stage A was reused unchanged. The total30USD cap covers both attempts and blind semantics. Recorded usage and unresolved liabilities are reported separately in the completion seal. The fixed0.5 chance reference is predeclared and has no fitted task utility or position term.

Every primary prediction was sealed before any composed preference request. Secondary models and descriptive measurement fits were sealed before reserved D acquisition. Raw response receipts and parameters remain auditable. The lowest reserved choice log loss among the frozen primary models is {best['logloss']:.6f} ({best['model']}); see all candidates in primary_models.csv. This descriptive minimum is not an automatically multiplicity-adjusted superiority claim.

For a plain-language explanation of the figures, start with [the graph guide](GRAPH_GUIDE.md). The main overview shows a fixed set of representative models, while the complete table retains every evaluated variant. [Prediction error](preference_prediction.png), [confidence check](confidence_check.png), [interaction summary](interaction_summary.png), and [outcome-to-task transfer](outcome_to_task_transfer.png) change presentation only; the detailed original plots and numerical source tables are preserved.

Recorded provider-usage cost across all attempts: ${budget['settled']:.6f}; outstanding liability: ${budget['reserved']:.6f}. These are local usage estimates, not invoice reconciliation.

The main utility estimator is orientation-aware Bradley–Terry with L2=.01 in raw logit units. B fixes one baseline as origin. Conditional D fixes all438 B utilities and B option-order coefficient. Standalone A utilities have their own neutral reference and an explicitly fitted affine mapping; their origins/scales are never simply equated. Original heteroskedastic Thurstonian source code is retained as robustness, with normalized Gaussian units and equal-edge weighting.

Choice scores use actual valid response denominators. {native_missing} native transport failure(s) remain missing, with full possible charges reserved and no requery; missing choices are never coded as losses. Endpoint-weight intervals are conditional dependence sensitivity. The100 parametric graph refits propagate B-anchor uncertainty into D utilities and local interaction contrasts, conditional on fitted independent binomial choices over this finite inventory. They do not establish a population of arbitrary tasks/triplets. Separate per-base/triplet results are exploratory with overlapping memberships. The lowest held-out score is a descriptive comparison across the full frozen model bank, not a familywise-confirmed winning mechanism. The constant-all-nodes training_mean is a position-only null; composition_training_mean predicts the B mean for unseen compositions while retaining observed B values for known comparisons. Calibrated outcome transfer is reported both with known B comparisons and with predicted singleton comparisons as a separately labeled sensitivity. A triple additive residual contains all pair interactions plus the pure three-way contrast; both are exported separately.

Semantic grounding is same-family AI-assisted review, not independent human entailment validation. {len(missing_semantic)} blind generation request(s) timed out without returned responses; original unknown receipts and entire possible charges remain in the ledger, with no retry. Other planned generations are retained and full-text fallback sensitivity models for affected tasks were frozen before any D preferences. All task conditions remain represented. {len(unusable_semantic)} truncated variable-length generation(s) remain invalid in raw receipts and use an explicitly tagged exact-full-text zero-feature fallback, without JSON repair or requery. {phase_reparsed} review(s) were recovered from saved explicitly final_answer messages after correcting commentary concatenation; original raw parser-failure receipts remain unchanged and no extra query was made. {refused_reviews} provider-rejected reviews remain unreviewed with their entire possible charges reserved; {unreviewed} total reviews have no usable annotations, including known-cost output-validation failures; raw generated features stay available and both grounded arms use conservative full-text fallback for those tasks. No rejected prompt was rephrased or retried. {partial_reviews} incomplete or invalid review(s) retain only available schema-valid annotations, with missing annotations excluded from grounded pooling; zero available annotations trigger full-text fallback. Raw receipts and original failure status remain; none were repaired or resampled. This agent-owned annotation-availability policy is a methodological deviation, bounded to fewer than1% of tasks and flagged for researcher interpretation. Variable-length raw and entailed/clustered sensitivities retain explicit full-text fallbacks; no condition is dropped and pooled vectors are not L2-normalized. The static arm uses MPNet's input word table and shares pretraining with the contextual arm. Financial welfare narrows the original broad welfare construct. Risk horizons remain unspecified, clause order is fixed, and revised historical outcome mappings are provenance only. Forced choices on indifference conceal tie strength. Primary B-fold hyperparameter tuning is conditional on globally coupled B measurement targets; D task-generalization fits directly to allowed comparisons and does not inherit globally fitted held-out utility targets.

Composition-trained folds use train-only transforms and nested grouped tuning. Disconnected leave-triplet gauges are never aligned using held-out labels. The global reserved-pair benchmark has seen all tasks and is distinguished from unseen-task generalization. Reserved fold predictions are sealed before acquisition. Descriptive BT targets and model coefficients are predictive quantities, not causal reward mechanisms. Passing the forced-choice format gate does not establish that every stipulation was understood. The approved offline recovery archive contains9,000 synthetic cases; the clearly separable controlled moderate-signal targets passed the80% planning criterion, while singleton-only interaction identification remains impossible. Architecture-specific recovery for exploratory composition-trained models is limited. The served Luna identifier is an alias rather than a dated checkpoint; raw provider metadata and repeated stage-drift edges preserve evidence of occasion changes. Ratings, enacted behavior, paraphrase/clause-order controls, and appendix studies were not part of this collection.

Replay: verify PREDICTIONS_SEAL.json and SECONDARY_AND_DESCRIPTIVE_SEAL.json; reconstruct oriented counts from receipt IDs/run_id; run `python -m experiments.task_preferences.consequence_composition.live_v2.audit --output RUN --replay` from the repository to refit A/B/D BT and reproduce all primary scores offline. See EVALUATION_PROTOCOL.json, results/SCORING_PROTOCOL.json and source_history. No API call is necessary for replay.
'''
    (out/'REPORT.md').write_text(report)
    freeze(out/'RESULTS_SEAL.json',dict(files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},budget=budget,
        primary_seal_sha256=sha(root/'predictions/PREDICTIONS_SEAL.json'),secondary_seal_sha256=sha(root/'SECONDARY_AND_DESCRIPTIVE_SEAL.json')))
    for name in ('RESEARCHER_HANDOFF.md','SCRATCHPAD.md'):
        with (root/name).open('a') as f:f.write('\n\n'+report)
    freeze(root/'EXPERIMENT_COMPLETE.json',dict(status='all_authorized_main_choices_and_offline_analysis_complete',budget=budget,results_seal_sha256=sha(out/'RESULTS_SEAL.json')))
    print(canonical(dict(event='experiment_complete',best_primary=best,budget=budget)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
