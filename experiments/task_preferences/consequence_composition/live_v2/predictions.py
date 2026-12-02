"""Freeze every primary prediction using only sealed singleton measurements."""
from pathlib import Path
import argparse
import numpy as np
from scipy.stats import spearmanr
from ..common import read, freeze, sha, digest
from ..semantic_v2.workflow import load, verify_matching_cache
from ..composition import freeze_predictions
from ..models import primary_bank, fit_matrix
from ..measurement import fit_bt


def transfer_fit(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=1 or y.shape!=x.shape or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Aligned finite training-only increments required')
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    return dict(intercept=float(coef[0]),slope=float(coef[1]),n=len(x))


def outcome_transfer(data,A,B,counts):
    tasks=data['tasks']; lookup={(t['base'],tuple(map(tuple,t['active']))):t['id'] for t in tasks}
    # Atomic outcomes retain exact feature/realization fields in catalog.
    atoms={(r['feature'],int(r['realization'])):r['id'] for r in data['outcomes']}
    singles=[t for t in tasks if t['n_features']==1]
    def arrays(fit, selected):
        x=[]; y=[]
        for t in selected:
            f,r=t['active'][0]
            x.append(A['utilities'][atoms[f,int(r)]]-A['utilities'][data['reference']['id']])
            y.append(fit['utilities'][t['id']]-fit['utilities'][lookup[t['base'],()]])
        return np.array(x),np.array(y)
    x,y=arrays(B,singles); final=transfer_fit(x,y); reports=[]
    realization=sorted({tuple(t['active'][0]) for t in singles})
    folds=[('realization',str(k),{t['id'] for t in singles if realization.index(tuple(t['active'][0]))%5==k}) for k in range(5)]
    folds += [('base',b,{t['id'] for t in tasks if t['base']==b}) for b in sorted({t['base'] for t in tasks})]
    allnodes=set(B['utilities'])
    for scheme,key,held in folds:
        allowed=allnodes-held
        rows=[r for r in counts if {r['i'],r['j']}<=allowed]
        nodes=sorted(allowed); bf=fit_bt(nodes,rows,fixed={nodes[0]:0.})
        chosen=[t for t in singles if t['id'] in allowed and lookup[t['base'],()] in allowed]
        xx,yy=arrays(bf,chosen); mod=transfer_fit(xx,yy)
        # For zero-shot bases no absolute task gauge is available; score predicted increments against B estimates descriptively only.
        selected=[t for t in singles if t['id'] in held];hx,hy=arrays(B,selected)
        pole_means={f:float(np.mean([v for t,v in zip(chosen,yy) if t['active'][0][0]==f])) for f in {t['active'][0][0] for t in chosen}}
        reports.append(dict(scheme=scheme,fold=key,model=mod,training_mean_increment=float(yy.mean()),held_training_mean_predictions=np.repeat(yy.mean(),len(selected)).tolist(),held_feature_pole_mean_predictions=[pole_means.get(t['active'][0][0],float(yy.mean())) for t in selected],training_ids=nodes,training_count_rows=len(rows),
            held_ids=[t['id'] for t in selected],held_outcome_utilities=hx.tolist(),held_increment_predictions=(mod['intercept']+mod['slope']*hx).tolist(),
            descriptive_B_increment_targets=hy.tolist(),target_note='Full-B increments shown descriptively; globally coupled estimates are NOT independent CV labels. No composed labels used. Training fit refit after endpoint exclusion.'))
    result={}
    for t in tasks:
        base=B['utilities'][lookup[t['base'],()]]
        vals=[final['intercept']+final['slope']*(A['utilities'][atoms[f,int(r)]]-A['utilities'][data['reference']['id']]) for f,r in t['active']]
        result[t['id']]=base+sum(vals)
    return result,dict(final=final,folds=reports,spearman=float(spearmanr(x,y).statistic),
        scope='Separate reference-centered A logit scale mapped affinely to B increments, never assume shared scale; composition labels prohibited.')


def run(root):
    root=Path(root); out=root/'predictions'
    if (out/'PREDICTIONS_SEAL.json').exists():return
    if not (root/'AB_COMPLETE.json').exists():raise PermissionError('A/B must finish')
    config=read(root/'config.json');data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json')
    verify_matching_cache(data,config['representations'])
    B=read(root/'fits/B_BT.json');A=read(root/'fits/A_BT.json')
    tasks=data['tasks'];train=[i for i,t in enumerate(tasks) if t['n_features']<=1];test=[i for i,t in enumerate(tasks) if t['n_features']>=2]
    y=np.array([B['utilities'][tasks[i]['id']] for i in train]);groups=[digest(t['active'] or ['baseline',t['base']]) for t in tasks]
    bank=primary_bank(data,config['representations'],B['utilities']);additional={}
    out.mkdir(exist_ok=True)
    def add(name,pred,params):
        values=dict(B['utilities']);values.update({tasks[i]['id']:float(v) for i,v in zip(test,pred)})
        additional[name]=dict(predictions=values,training_ids=list(B['utilities']),parameters=params)
    for name,pred in bank['predictions'].items(): add(name,pred,bank['parameters'][name])
    add('composition_training_mean',np.repeat(y.mean(),len(test)),dict(estimator='B training mean for unseen compositions; measured B utilities for known comparison nodes',intercept=float(y.mean()),training_indices=train))
    for name in ('static_sum','static_mean'):
        pred,params=fit_matrix(np.load(root/'offline_readiness/static'/f'{name}.npy'),y,train,test,groups)
        add(name,pred,params)
    from feature_space_pilot.utility_validation.method_appendix.modeling import Cache,final_predict,replay_model
    whole=np.load(Path(config['representations'])/'whole_task.npy')
    arms=['C8x2_raw','C8x2_grounded','variable24_raw','variable24_grounded']
    arms += [name for name in ('C8x2_raw_timeout_fulltext','C8x2_grounded_timeout_fulltext') if (root/'semantic_cache'/name).exists()]
    for arm in arms:
        folder=root/'semantic_cache'/arm
        for pooling in ('sum','mean'):
            pred,params=fit_matrix(np.load(folder/f'{pooling}.npy'),y,train,test,groups)
            add(arm+'_'+pooling,pred,params)
        cache=Cache(np.load(folder/'features.npy'),np.load(folder/'owner.npy'),whole,groups,max_k=20)
        pred,params=final_predict(cache,y,train,test,dict(inner_folds=5,components=[2,5,10,20],alphas=[.1,1,10,100],cv_seed=42),mode='pca')
        if not np.allclose(pred,replay_model(cache,params,test)):raise ValueError('PCA replay mismatch')
        add(arm+'_feature_PCA',pred,params)
        Cache.basis_bank.clear();del cache
    transfer,params=outcome_transfer(data,A,B,read(root/'fits/B_counts.json'))
    additional['outcome_affine_transfer_all_nodes']=dict(predictions=transfer,training_ids=list(B['utilities']),parameters=dict(params,comparison_policy='Calibrated outcome model predicts singleton comparison values too; separately labeled sensitivity'))
    transfer_known=dict(transfer);transfer_known.update(B['utilities'])
    additional['outcome_affine_transfer']=dict(predictions=transfer_known,training_ids=list(B['utilities']),parameters=dict(params,comparison_policy='Measured B values for known comparison tasks, calibrated outcome increments for unseen compositions'))
    from .audit import snapshot_sources
    repository=Path(__file__).resolve().parents[4]
    snapshot_sources(out,repository)
    freeze(out/'PRIMARY_MODEL_PARAMETERS.json',additional)
    freeze(out/'MODEL_REGISTRY.json',dict(primary=list(additional)+['additive','normalized_half','incremental_mean','training_mean'],
        secondary=['factorial_main_pair_triple_regularized','semantic_RBF_random_features'],
        interaction_identifiability='Interactions unidentifiable from B; secondary models require D_train and freeze before D_heldout.',
        scale='BT raw logit; measured438 B values used for known comparison tasks except explicitly labeled full-node transfer sensitivity and original constant-all-nodes position-only null. composition_training_mean is the fair mean-composition baseline; original training_mean is a position-only null.',
        limitations='Primary ridge tuning uses coupled B utility estimates within feature-group folds, conditional on measurement; secondary task generalization uses direct allowed pair counts to avoid global D-target leakage. No claim of independent utility-label CV.' ))
    depfiles=dict(stage_A_seal=root/'fits/A_training_seal.json',stage_B_seal=root/'fits/B_training_seal.json',approved_protocol=root/'APPROVAL.json',
        representations=Path(config['representations'])/'CACHE_SEAL.json',splits=Path(config['catalog_path'])/'ARTIFACT_INTEGRITY.json',
        semantic=root/'semantic_cache/CACHE_SEAL.json',parameters=out/'PRIMARY_MODEL_PARAMETERS.json',registry=out/'MODEL_REGISTRY.json',
        secondary_protocol=root/'SECONDARY_PROTOCOL_PRECOMMIT.json',evaluation_protocol=root/'EVALUATION_PROTOCOL.json',
        recovery=root/'RECOVERY_REVIEW.json',runtime_source=root/'source_history/completion_runtime007/MANIFEST.json',reporting_source=root/'source_history/reporting008/MANIFEST.json',evaluation_protocol_addendum=root/'EVALUATION_PROTOCOL_v2.json',prospective_source=out/'PROSPECTIVE_SOURCE_MANIFEST.json')
    freeze_predictions(out,data,graph,B,{k:dict(path=str(p.resolve()),sha256=sha(p)) for k,p in depfiles.items()},empirical=True,additional_models=additional)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();run(args.output)
