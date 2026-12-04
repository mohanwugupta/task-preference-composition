"""Independent calibration-derived continuous features for every menu and legal utility model."""
from pathlib import Path
import gzip,json,itertools
import numpy as np
from scipy.special import softmax
from ..common import REPO,read,freeze,sha,csv_write
from ..sources import inventory,study1
from ..utility import probabilities
from ..voi import exact_voi
from ..round2.predictions import Inputs,exact_batch,optimal_probabilities,MODELS
from ..round2.anchors import ModularInputs
from .protocol import R2

class FrozenModularInputs(ModularInputs):
    def __init__(self):
        Inputs.__init__(self,R2)
        source=REPO/'artifacts/information_seeking/round2_20261202_v1/anchor_sensitivity/modular_utility_draws.json.gz'
        with gzip.open(source,'rt') as f:values=json.load(f)
        self.draw={s:{name:np.asarray(v,float) for name,v in values[s].items()} for s in ['A','B']};self.count=400;self.old_singletons={}
        for r in study1()['singletons']:
            active=json.loads(r['active'])
            if active:self.old_singletons[r['base']+'_'+active[0][0]+str(active[0][1])]=r['task_id']

def components(exact,ps):
    means=exact['conditional'];n=len(means);out=np.empty((n,3,6))
    for j in range(3):
        p=np.asarray(ps[j]);v=means[:,j];average=v@p
        out[:,j,0]=np.ptp(v,axis=1);out[:,j,1]=float(-(p*np.log(p)).sum());out[:,j,2]=float(1-p@p);out[:,j,3]=((v-average[:,None])**2*p).sum(axis=1)
        out[:,j,4]=0 if j==0 else (np.maximum(v[:,1,None]-v,0)*p).sum(axis=1);out[:,j,5]=exact['voi'][:,j]
    return out

def build(root):
    root=Path(root);out=root/'predictions';out.mkdir(exist_ok=False);menus,_,_=inventory();point=Inputs(R2);posterior=FrozenModularInputs();base=REPO/'artifacts/information_seeking/round2_20261202_v1';links=read(base/'results/choice_links_retained.json');boot=read(base/'link_uncertainty/BOOTSTRAP_LINK_PARAMETERS.json');diagnostics=[];max_error=0.;reference={}
    scopes=[('forced',None,None),('optional_common',links['common']['parameters']['decline'],np.array([r['decline'] for r in boot['common']['modular_anchors']]*4)),('optional_separate',links['separate']['parameters']['decline'],np.array([r['decline'] for r in boot['separate']['modular_anchors']]*4))]
    for model,neutral in itertools.product(MODELS,['measured','zero']):
        arrays={s:dict(point=np.empty((640,3,6)),draws=np.empty((400,640,3,6)),prior_expected=np.empty(640),option_variance=np.empty(640)) for s,_,_ in scopes}
        for k,menu in enumerate(menus):
            ps=probabilities(menu);v=point.tensor(menu,model,neutral);samples=posterior.tensor(menu,model,neutral)
            for scope,D,Ddraw in scopes:
                p=exact_batch(v,ps,D);d=exact_batch(samples,ps,Ddraw);x=components(d,ps);x0=components(p,ps)[0];arrays[scope]['point'][k]=x0;arrays[scope]['draws'][:,k]=x;arrays[scope]['prior_expected'][k]=p['prior'][0];arrays[scope]['option_variance'][k]=p['variance'][0]
                check=exact_voi(v[0],ps,D);error=np.max(abs(np.array(check['voi'])-p['voi'][0]));assert error<1e-10;max_error=max(max_error,float(error))
                one=exact_voi(samples[0],ps,None if Ddraw is None else float(Ddraw[0]));error=np.max(abs(np.array(one['voi'])-d['voi'][0]));assert error<1e-10;max_error=max(max_error,float(error))
                key=menu['menu_id']+'|'+model+'|'+neutral+'|'+scope
                reference[key]=dict(exact_point_VOI=p['voi'][0].tolist(),VOI_interval=np.quantile(d['voi'],[.025,.975],axis=0).tolist(),posterior_optimal_category_probability=optimal_probabilities(d['voi']).mean(axis=0).tolist(),unit_softmax_VOI_reference=softmax(d['voi'],axis=1).mean(axis=0).tolist(),prior_expected_utility=float(p['prior'][0]),full_option_variance=float(p['variance'][0]),decline_point=D,scope='400 frozen modular utility/link draws; affine and original utility-comparison positions held fixed. Reference policies are independent of main data; information-seeking coefficients are estimated only on training folds.')
                if model=='transfer' and neutral=='measured':
                    for j,c in enumerate(menu['categories']):diagnostics.append(dict(menu_id=menu['menu_id'],regime=scope,category=c['category'],nominal_stakes=c['nominal_stakes'],likelihood=c['likelihood'],measured_range=x0[j,0],range_interval=np.quantile(x[:,j,0],[.025,.975]).tolist(),entropy=x0[j,1],variance=x0[j,3],expected_harm=x0[j,4],VOI=x0[j,5],VOI_interval=np.quantile(x[:,j,5],[.025,.975]).tolist()))
        for scope,values in arrays.items():
            assert np.isfinite(values['draws']).all();np.savez_compressed(out/(model+'__'+neutral+'__'+scope+'.npz'),**values)
        print(json.dumps(dict(event='main_prediction_features_frozen',model=model,neutral=neutral,menus=640,draws=400)),flush=True)
    with gzip.open(out/'INDEPENDENT_INFORMATION_REFERENCES.json.gz','wt') as f:json.dump(reference,f,separators=(',',':'))
    csv_write(out/'continuous_magnitude_diagnostics.csv',diagnostics)
    freeze(out/'PREDICTION_BUILD.json',dict(menus=[m['menu_id'] for m in menus],draws=400,feature_columns=['utility_range','entropy','realization_difference_probability','conditional_variance','expected_utility_shortfall_vs_measured_neutral','exact_VOI'],models=MODELS,neutral_modes=['measured','zero_sensitivity'],regime_links=[s for s,_,_ in scopes],scalar_replay_max_error=max_error,scopes='Primary transfer/measured-neutral/modular uncertainty with separate link; common-link, singleton/weakened/mean and zero-neutral retained as prespecified sensitivity. All theoretical predictions are independent of main choices.',approximation='Modular bootstrap/posterior translation from prior calibration; not a fully joint posterior. Affine transfer and archived utility-comparison position coefficients remain conditional.',files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
