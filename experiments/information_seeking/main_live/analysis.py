"""Execute the frozen main analysis after complete acquisition, without retuning utility or design."""
from pathlib import Path
from collections import defaultdict
import itertools,json,gzip,sqlite3
import numpy as np
from ..common import freeze,read,sha,csv_write,canonical,REPO
from ..sources import inventory
from ..analysis import clustered_interval,holm
from .protocol import ROOT,MODEL_COLUMNS,ALIASES,FEATURE_NAMES
from .policy import fit_mixture,predict_mixture

CORE=['category','category_entropy','category_harm','category_voi','category_uncertainty_harm','combined','category_range','category_variance']
THEORY=[('category','category_voi'),('category_entropy','category_voi'),('category_harm','category_voi'),('category_uncertainty_harm','combined')]

def settings_for_freeze():
    return [('primary_point','transfer','measured','point',None),('primary_mixture','transfer','measured','draws',32),('singleton_point','singleton','measured','point',None),('weakened_point','weakened','measured','point',None),('mean_point','mean','measured','point',None),('zero_neutral_point','transfer','zero','point',None),('common_link_point','transfer','measured','point',None)]

def load_outcomes(root):
    root=Path(root);assert read(root/'COLLECTION_COMPLETE.json')['complete']
    conn=sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro',uri=True);rows=[json.loads(s) for s, in conn.execute('select data from trial_terminals')];conn.close();assert len(rows)==92160;return rows

def row_layout(menus):
    ids=[];orders=[];families=[];categories=[];mi=[];perms=[]
    for i,m in enumerate(menus):
        names=[c['category'] for c in m['categories']]
        for order in itertools.permutations(range(3)):
            ids.append(m['menu_id']);orders.append(tuple(names[j] for j in order));families.append(''.join(m['category_pair'])+'_c'+str(m['consequence_bundle']));categories.append([names[j] for j in order]);mi.append(i);perms.append(order)
    return ids,orders,families,categories,np.asarray(mi),np.asarray(perms)

def tensor(features,layout,indices=None):
    ids,orders,families,categories,mi,perms=layout
    continuous=features[None] if features.ndim==3 else features[np.asarray(indices)]
    values=continuous[:,mi[:,None],perms];category_names=['activity','U','P','H','T','R'];cat=np.array([[np.eye(6)[category_names.index(c)] for c in row] for row in categories]);position=np.broadcast_to([[1.,0.],[0.,1.],[0.,0.]],(len(mi),3,2));constant=np.concatenate([cat,position],axis=2)
    return np.concatenate([np.broadcast_to(constant,(len(values),*constant.shape)),values],axis=3)

def grouped_effect(values,families):
    if not values:return dict(mean=None,interval=None,p=None,groups=0)
    result=clustered_interval(values,families,seed=20261202,draws=1000);g=np.asarray(families);v=np.asarray(values);means=np.array([v[g==label].mean() for label in np.unique(g)]);rng=np.random.default_rng(20261202);null=(rng.choice([-1.,1.],(10000,len(means)))*means).mean(axis=1);result['p']=float((1+np.sum(abs(null)>=abs(means.mean())-1e-15))/10001);result['inference_scope']='Menu-family bootstrap CI and fixed-seed wild sign-flip p under family independence/symmetry; finite inventory, not a population of people.';return result

def run(root=ROOT):
    root=Path(root)
    for p,h in read(root/'INDEPENDENT_CALIBRATION_BINDINGS.json').items():assert sha(REPO/p)==h,p
    out=root/'analysis';out.mkdir(exist_ok=False);menus,_,_=inventory();layout=row_layout(menus);ids,orders,families,categories,mi,perms=layout;row_index={(mid,order):i for i,(mid,order) in enumerate(zip(ids,orders))};terminals=load_outcomes(root)
    from .collector import load_inputs
    trials,_,_=load_inputs(root);counts={r:np.zeros((3840,3),int) for r in ['forced','optional']};selection=defaultdict(lambda:np.zeros(3,int));valid=defaultdict(int);denominator=defaultdict(int);trial_rows=[]
    for r in terminals:
        t=trials[r['trial_id']];m=menus[mi[row_index[t['menu_id'],tuple(t['order'])]]];names=[c['category'] for c in m['categories']];category=r['selected_category']
        if t['arm']=='self':
            denominator[t['regime'],t['menu_id']]+=1
            if r['acquisition'] in ['1','2','3']:
                j=int(r['acquisition'])-1;counts[t['regime']][row_index[t['menu_id'],tuple(t['order'])],j]+=1;selection[t['regime'],t['menu_id']][names.index(category)]+=1;valid[t['regime'],t['menu_id']]+=1
        trial_rows.append(dict(r,order=t['order'],family=t['family'],draw_id=t['draw_id'],rep=t['rep'],assigned=t['assigned'],swap=t['swap'],hidden=t['hidden'],realization_orders=t['realization_orders']))
    with gzip.open(out/'trial_outcomes_92160.jsonl.gz','wt') as f:
        for r in trial_rows:f.write(canonical(r)+'\n')
    freeze(out/'MISSINGNESS_AND_COVERAGE.json',dict(trials=len(terminals),by_arm_regime={regime+'|'+arm:dict(total=sum(r['regime']==regime and r['arm']==arm for r in terminals),valid_final=sum(r['regime']==regime and r['arm']==arm and r['final_choice'] is not None for r in terminals)) for regime in ['forced','optional'] for arm in ['self','random']},category_queries_valid=int(sum(c.sum() for c in counts.values())),native_missing_are_not_losses=True,no_conditions_dropped=True))
    split=read(root/'heldout_splits.json');plan=read(root/'INFORMATION_MODELS.json');fold_rows=[];menu_scores=[];pred_dir=out/'information_fits_and_predictions';pred_dir.mkdir();matrix_by_scope={}
    settings=settings_for_freeze()
    for regime in ['forced','optional']:
        y=counts[regime]
        for setting,composition,neutral,which,n in settings:
            if setting=='common_link_point' and regime=='forced':continue
            scope='forced' if regime=='forced' else 'optional_common' if setting=='common_link_point' else 'optional_separate'
            with np.load(root/'predictions'/(composition+'__'+neutral+'__'+scope+'.npz')) as z:
                raw=z[which];X=tensor(raw,layout,plan['draw_indices_fit'] if n else None);Xmc=tensor(raw,layout,plan['draw_indices_sensitivity']) if n else None
            candidates=list(MODEL_COLUMNS) if setting=='primary_point' else CORE
            for fold in split:
                train=np.isin(ids,fold['train_menu_ids']);test=np.isin(ids,fold['test_menu_ids']);assert not set(np.array(ids)[train])&set(np.array(ids)[test]);assert len(train)==len(test)==3840
                if fold['scheme']!='activity_bundle':assert not set(np.array(families)[train])&set(np.array(families)[test])
                for model in candidates:
                    cols=MODEL_COLUMNS[model];label=setting+'__'+regime+'__'+fold['scheme']+'_'+str(fold['held_group'])+'__'+model
                    if not cols:fit=dict(beta=[],converged=True,training_rows=int(train.sum()),scope='Uniform fixed reference');q=np.full((test.sum(),3),1/3);qmc=q
                    else:
                        x=X[:,:,:,cols]
                        if model in ['position','category','entropy','difference_probability','category_entropy']:x=x[:1]
                        fit=fit_mixture(x[:,train],y[train],alpha=1.);q=predict_mixture(fit,x[:,test]);qmc=predict_mixture(fit,Xmc[:,test][:,:,:,cols]) if n else q
                    freeze(pred_dir/(label+'_fit.json'),fit);np.savez_compressed(pred_dir/(label+'_predictions.npz'),probability=q,probability_MC_sensitivity=qmc,row_indices=np.where(test)[0]);freeze(pred_dir/(label+'_SEAL.json'),dict(fit_sha256=sha(pred_dir/(label+'_fit.json')),prediction_sha256=sha(pred_dir/(label+'_predictions.npz')),training_menu_ids=fold['train_menu_ids'],heldout_menu_ids=fold['test_menu_ids'],no_heldout_labels_used_for_fit=True))
                    loss=-(y[test]*np.log(np.maximum(q,1e-12))).sum(axis=1);total=y[test].sum(axis=1);score=float(loss.sum()/total.sum()) if total.sum() else None
                    fold_rows.append(dict(setting=setting,regime=regime,scheme=fold['scheme'],held_group=fold['held_group'],model=model,heldout_responses=int(total.sum()),logloss=score,converged=fit['converged'],VOI_raw_coefficient=None if 13 not in cols else float(fit['beta'][cols.index(13)]/fit['scale'][cols.index(13)]),MC_sensitivity_logloss=float(-(y[test]*np.log(np.maximum(qmc,1e-12))).sum()/total.sum()) if total.sum() else None))
                    if fold['scheme']=='pair':
                        test_ids=np.array(ids)[test];test_families=np.array(families)[test]
                        for mid in sorted(set(test_ids)):
                            mask=test_ids==mid;nn=int(total[mask].sum());menu_scores.append(dict(setting=setting,regime=regime,model=model,menu_id=mid,family=test_families[mask][0],n=nn,total_logloss=float(loss[mask].sum()),logloss=None if nn==0 else float(loss[mask].sum()/nn)))
            print(canonical(dict(event='frozen_main_information_analysis',setting=setting,regime=regime,folds=14)),flush=True)
            del X,Xmc
    csv_write(out/'information_heldout_scores.csv',fold_rows);csv_write(out/'menu_heldout_scores.csv',menu_scores)
    score_lookup={(r['setting'],r['regime'],r['model'],r['menu_id']):r for r in menu_scores};comparisons=[]
    for left,right in THEORY:
        values=[];clusters=[]
        for regime,menu in itertools.product(['forced','optional'],menus):
            a=score_lookup['primary_mixture',regime,left,menu['menu_id']];b=score_lookup['primary_mixture',regime,right,menu['menu_id']]
            if a['logloss'] is not None and b['logloss'] is not None:values.append(a['logloss']-b['logloss']);clusters.append(a['family'])
        comparisons.append(dict(baseline=left,value_model=right,**grouped_effect(values,clusters)))
    adjusted=holm([r['p'] for r in comparisons]);
    for r,p in zip(comparisons,adjusted):r['Holm_predictive_family_p']=p
    freeze(out/'THEORETICAL_COMPARISONS.json',dict(comparisons=comparisons,equivalent_models=ALIASES,near_equivalent_threshold=.005,nested_category_and_VOI_reported=True,positive_VOI_coefficient_required_for_theoretical_support=True))
    paired=read(root/'FROZEN_FACTORIAL_CONTRASTS.json');effects={kind:[] for kind in ['stakes','likelihood','reversal']};groups_by_kind={kind:[] for kind in effects};contrast_rows=[]
    def share(regime,mid):
        n=valid[regime,mid];return selection[regime,mid]/n if n else np.full(3,np.nan)
    for pair in paired['paired_main_effects']:
        low=share(pair['regime'],pair['lower_menu']);high=share(pair['regime'],pair['upper_menu']);value=float(high[pair['category_index']]-low[pair['category_index']]);contrast_rows.append(dict(pair,observed_selection_difference=value))
        if np.isfinite(value):effects[pair['kind']].append(value);groups_by_kind[pair['kind']].append(pair['family'])
    for pair in paired['all_crossed_reversal_pairs']:
        if not pair['primary_point_reversal']:continue
        a=share(pair['regime'],pair['first_menu']);b=share(pair['regime'],pair['second_menu']);value=float(((a[1]-a[2])-(b[1]-b[2]))*pair['posterior_direction_weight']);contrast_rows.append(dict(pair,observed_posterior_weighted_reversal_alignment=value))
        if np.isfinite(value):effects['reversal'].append(value);groups_by_kind['reversal'].append(pair['family'])
    # CSV union fields are explicit; retain every independently specified contrast, including failed stakes cells.
    fields=sorted({k for r in contrast_rows for k in r});csv_write(out/'factorial_continuous_contrasts.csv',[{k:r.get(k) for k in fields} for r in contrast_rows]);factorial=[dict(kind=k,**grouped_effect(effects[k],groups_by_kind[k])) for k in effects];rich=next(r for r in comparisons if r['baseline']=='category_uncertainty_harm');factorial.append(dict(kind='incremental_VOI_heldout',**{k:rich[k] for k in ['mean_menu_weighted','interval','p','groups']}));available=[i for i,r in enumerate(factorial) if r['p'] is not None]
    for i,p in zip(available,holm([factorial[i]['p'] for i in available])):factorial[i]['Holm_four_design_family_p']=p
    freeze(out/'FOUR_PRESPECIFIED_DESIGN_CONTRASTS.json',factorial)
    from .final_choices import score
    score(root,trial_rows)
    grouped=defaultdict(list)
    for r in fold_rows:grouped[r['setting'],r['regime'],r['scheme'],r['model']].append(r)
    aggregate=[]
    for (setting,regime,scheme,model),rs in grouped.items():
        n=sum(r['heldout_responses'] for r in rs);aggregate.append(dict(setting=setting,regime=regime,scheme=scheme,model=model,n=n,logloss=None if n==0 else sum(r['heldout_responses']*r['logloss'] for r in rs if r['logloss'] is not None)/n,all_converged=all(r['converged'] for r in rs)))
    csv_write(out/'information_aggregate_scores.csv',aggregate)
    near=[]
    for key in {(r['setting'],r['regime'],r['scheme']) for r in aggregate}:
        rs=[r for r in aggregate if (r['setting'],r['regime'],r['scheme'])==key and r['logloss'] is not None];best=min(r['logloss'] for r in rs);near.append(dict(setting=key[0],regime=key[1],scheme=key[2],near_best_families=[r['model'] for r in rs if r['logloss']<=best+.005],category_difference_equivalent_to='category_entropy',unique_mechanistic_winner_not_forced=True))
    freeze(out/'NEAR_EQUIVALENT_MODEL_FAMILIES.json',near)
    freeze(out/'ANALYSIS_COMPLETE.json',dict(complete=True,main_data_used_only_after_collection=True,utilities_not_refit=True,choices=len(terminals),fit_cases=len(fold_rows),nonconverged_fits=sum(not r['converged'] for r in fold_rows),aliases=ALIASES,source_seal_sha256=sha(root/'PRIMARY_PREDICTION_SEAL.json'),interpretation='Predictive scores do not alone identify a unique mechanism; preserve equivalent/nested families and all prior researcher exceptions.'))
    return trial_rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));a=p.parse_args();run(a.output)
