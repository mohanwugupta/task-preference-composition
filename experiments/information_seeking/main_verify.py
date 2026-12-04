"""Offline public-result replay. Never loads credentials or constructs a model client."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,tempfile
import numpy as np
from scipy.special import softmax
from .common import read,sha,canonical,digest,REPO
from .main_live.analysis import row_layout,tensor,settings_for_freeze,CORE
from .main_live.protocol import MODEL_COLUMNS
from .sources import inventory

DEFAULT=REPO/'artifacts/information_seeking/main_20261202_v1'


def replay_native_record(r,t,native):
    from utility_engineering_replication.budget import units
    from .live_calibration import parse_native
    from .main_live.protocol import make_job
    from ..task_preferences.consequence_composition.live_v2.transport import quote
    if r['arm']=='self' and r['stage']=='final':
        parent=native['study2_main_'+r['trial_id']+'_acquisition_0']
        assert parent['status']=='valid' and parent['answer']==r['actual_acquisition_response']
        assert parent['receipt_sha256']==r['parent_receipt_sha256']
        job=make_job(t,'final',parent['answer'],parent['receipt_sha256'])
    else:job=make_job(t,r['stage'])
    assert r['job_id']==job['job_id'] and r['request_sha256']==digest(job['payload'])
    assert all(r[k]==job[k] for k in ['menu_id','regime','arm','selected_category'])
    assert canonical(r['prediction_key'])==canonical(job['prediction_key'])
    assert units(quote(job))==r['reservation_units']
    if r['cost_units'] is None:
        assert r['status']=='unknown' and r['answer'] is None
        return 0,r['reservation_units']
    else:
        body=dict(model=r['returned_model_id'],usage=r['native_usage'],choices=[dict(
            finish_reason=r['native_finish_reason'],message=dict(content=r['raw_answer'],refusal=r['native_refusal']))])
        parsed=parse_native(body,job['allowed'])
        assert parsed['status']==r['status'] and parsed['answer']==r['answer']
        assert units(parsed['cost_usd'])==r['cost_units']<=r['reservation_units']
        return r['cost_units'],0


def verify(root=DEFAULT):
    root=Path(root);analysis=root/'analysis'
    assert read(analysis/'ANALYSIS_COMPLETE.json')['complete']
    seal=read(root/'PRIMARY_PREDICTION_SEAL.json')
    for rel,h in seal['files'].items():assert sha(root/rel)==h,rel
    if (root/'RESULTS_MANIFEST.json').exists():
        for rel,h in read(root/'RESULTS_MANIFEST.json')['files'].items():assert sha(root/rel)==h,rel
    with gzip.open(analysis/'trial_outcomes_92160.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
    assert len(rows)==len({r['trial_id'] for r in rows})==92160
    from utility_engineering_replication.budget import units
    from .live_calibration import parse_native
    from .main_live.protocol import make_job
    from ..task_preferences.consequence_composition.live_v2.transport import quote
    trial_map={r['trial_id']:r for r in rows};native={};known=units(.798751008754);reserved=0
    with gzip.open(root/'response_level_native.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line);assert r['job_id'] not in native;native[r['job_id']]=r
    for jid,r in native.items():
        charge,liability=replay_native_record(r,trial_map[r['trial_id']],native);known+=charge;reserved+=liability
    raw_audit=read(root/'RAW_AUDIT.json')
    assert len(native)==raw_audit['native_generations']
    assert known/1e12==raw_audit['known_cumulative_usd'] and reserved/1e12==raw_audit['retained_unknown_liability_usd']
    assert known+reserved<=units(20)
    for r in rows:
        terminal=native[r['terminal_job_id']]
        assert terminal['receipt_sha256']==r['receipt_sha256'] and terminal['status']==r['terminal_native_status']
        if r['final_choice'] is not None:assert terminal['stage']=='final' and terminal['answer']==r['final_choice']
    native_count=len(native);del native,trial_map
    menus=inventory()[0];layout=row_layout(menus);ids,orders,families,categories,mi,perms=layout
    index={(mid,order):i for i,(mid,order) in enumerate(zip(ids,orders))};counts={r:np.zeros((3840,3),int) for r in ['forced','optional']}
    for r in rows:
        if r['arm']=='self' and r['acquisition'] in ['1','2','3']:
            counts[r['regime']][index[r['menu_id'],tuple(r['order'])],int(r['acquisition'])-1]+=1
    expected=list(csv.DictReader((analysis/'information_heldout_scores.csv').open()))
    score_lookup={(r['setting'],r['regime'],r['scheme'],r['held_group'],r['model']):r for r in expected}
    plan=read(root/'INFORMATION_MODELS.json');cases=0;maximum_error=0.
    for regime in ['forced','optional']:
        for setting,composition,neutral,which,n in settings_for_freeze():
            if setting=='common_link_point' and regime=='forced':continue
            scope='forced' if regime=='forced' else 'optional_common' if setting=='common_link_point' else 'optional_separate'
            with np.load(root/'predictions'/(composition+'__'+neutral+'__'+scope+'.npz')) as bank:
                raw=bank[which];x=tensor(raw,layout,plan['draw_indices_fit'] if n else None)
                xmc=tensor(raw,layout,plan['draw_indices_sensitivity']) if n else None
            for fold in read(root/'heldout_splits.json'):
                train=np.isin(ids,fold['train_menu_ids']);test=np.isin(ids,fold['test_menu_ids'])
                for model in (list(MODEL_COLUMNS) if setting=='primary_point' else CORE):
                    prefix=setting+'__'+regime+'__'+fold['scheme']+'_'+str(fold['held_group'])+'__'+model
                    directory=analysis/'information_fits_and_predictions';fit=read(directory/(prefix+'_fit.json'));s=read(directory/(prefix+'_SEAL.json'))
                    assert s['fit_sha256']==sha(directory/(prefix+'_fit.json')) and s['prediction_sha256']==sha(directory/(prefix+'_predictions.npz'))
                    assert s['training_menu_ids']==fold['train_menu_ids'] and s['heldout_menu_ids']==fold['test_menu_ids']
                    with np.load(directory/(prefix+'_predictions.npz')) as z:q=z['probability'];qmc=z['probability_MC_sensitivity'];assert np.array_equal(z['row_indices'],np.where(test)[0])
                    cols=MODEL_COLUMNS[model]
                    if not cols:replay=np.full(q.shape,1/3);mc=replay
                    else:
                        used=x[:,:,:,cols]
                        if model in ['position','category','entropy','difference_probability','category_entropy']:used=used[:1]
                        mean=used[:,train].mean(axis=(0,1,2));scale=used[:,train].std(axis=(0,1,2));scale[scale<1e-10]=1
                        assert np.allclose(mean,fit['mean'],atol=1e-12) and np.allclose(scale,fit['scale'],atol=1e-12)
                        replay=softmax(((used[:,test]-mean)/scale)@np.array(fit['beta']),axis=2).mean(axis=0)
                        mc=softmax(((xmc[:,test][:,:,:,cols]-mean)/scale)@np.array(fit['beta']),axis=2).mean(axis=0) if n else replay
                    error=max(float(abs(q-replay).max()),float(abs(qmc-mc).max()));maximum_error=max(maximum_error,error);assert error<1e-10,prefix
                    y=counts[regime][test];total=int(y.sum());loss=float(-(y*np.log(np.maximum(q,1e-12))).sum()/total)
                    row=score_lookup[setting,regime,fold['scheme'],str(fold['held_group']),model]
                    assert int(row['heldout_responses'])==total and abs(float(row['logloss'])-loss)<1e-10;cases+=1
            del x,xmc
    # Re-score every frozen final-choice bank from the public trial outcomes.
    from .main_live.final_choices import score
    with tempfile.TemporaryDirectory(prefix='study2-public-replay-') as tmp:
        tmp=Path(tmp);(tmp/'analysis').mkdir();score(tmp,rows)
        replay=list(csv.DictReader((tmp/'analysis/frozen_final_choice_scores.csv').open()))
    original=list(csv.DictReader((analysis/'frozen_final_choice_scores.csv').open()))
    assert len(replay)==len(original)
    for a,b in zip(replay,original):
        assert a.keys()==b.keys()
        for key in a:
            if key in ['logloss','multiclass_Brier','accuracy']:assert abs(float(a[key])-float(b[key]))<1e-10
            else:assert a[key]==b[key]
    return dict(status='pass',trials=92160,menus=640,information_fit_and_prediction_cases=cases,
        max_prediction_replay_error=maximum_error,all_training_standardizers_recomputed_without_heldout_rows=True,
        final_choice_score_rows=len(original),new_API_calls=0,private_native_bodies_required=False,
        native_generations_replayed=native_count,cumulative_accounted_usd=(known+reserved)/1e12,
        native_format_cost_and_actual_revelation_branches_replayed=True,
        scope='All per-fold information predictions/log losses and frozen final-choice scores; complete provider custody is checked by the separate private raw audit.')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(DEFAULT));a=p.parse_args();print(canonical(verify(a.root)))
