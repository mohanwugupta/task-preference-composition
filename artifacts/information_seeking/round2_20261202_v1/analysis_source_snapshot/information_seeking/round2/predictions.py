"""All640 menus, measured-neutral primary, zero-neutral sensitivity and joint utility uncertainty."""
from pathlib import Path
from collections import defaultdict
import gzip,json,itertools
import numpy as np
from scipy.special import softmax
from ..common import read,freeze,sha,csv_write
from ..sources import inventory,study1
from ..utility import probabilities
from .utilities import MeasuredUtility
from .bracketing import FIRST,original_state

MODELS=['transfer','singleton','weakened','mean']

def exact_batch(values,ps,decline=None):
    v=np.asarray(values,float);p=np.asarray(ps,float);weights=p[0][:,None,None]*p[1][None,:,None]*p[2][None,None,:]
    prior=(v*weights).sum(axis=(1,2,3));conditional=[];voi=[]
    for j in range(3):
        remaining=np.ones((3,3,3))
        for k in range(3):
            if j!=k:
                shape=[1,1,1];shape[k]=3;remaining*=p[k].reshape(shape)
        m=(v*remaining).sum(axis=tuple(k+1 for k in range(3) if k!=j));conditional.append(m)
        pair=np.maximum(m[:,:,None],m[:,None,:]);base=prior
        if decline is not None:
            outside=np.asarray(decline,float)
            if outside.ndim==1:
                if outside.shape!=(len(v),):raise ValueError('One decline value per utility draw required')
                pair=np.maximum(pair,outside[:,None,None])
            else:pair=np.maximum(pair,outside)
            base=np.maximum(base,outside)
        gain=(pair*p[j][:,None]*p[j][None,:]).sum(axis=(1,2))-base
        if gain.min() < -1e-9:raise ArithmeticError('Negative exact VOI')
        voi.append(np.maximum(gain,0))
    return dict(prior=prior,conditional=np.stack(conditional,axis=1),voi=np.stack(voi,axis=1),variance=((v-prior[:,None,None,None])**2*weights).sum(axis=(1,2,3)))

class Inputs:
    def __init__(self,root,alpha=.01,posterior=False,draws=400):
        self.root=Path(root);d=original_state();self.atoms=inventory()[2];self.bases={r['base']:r['task_id'] for r in study1()['singletons'] if not json.loads(r['active'])};self.lookupB={r['base']+'_'+r['outcome_id']:r['calibration_id'] for r in d['plan']['new_B_targets']+d['plan']['neutral_B_targets']};self.fit={s:read(self.root/'uncertainty'/(s+'_alpha'+str(alpha)+'_fit.json')) for s in ['A','B']};self.draw={};self.count=draws if posterior else 1
        for s in ['A','B']:
            if posterior:
                with gzip.open(self.root/'uncertainty'/(s+'_alpha'+str(alpha)+'_posterior.json.gz'),'rt') as f:post=json.load(f)
                a=np.array(post['chains']);flat=a.reshape(-1,a.shape[-1]);chosen=np.linspace(0,len(flat)-1,draws).astype(int);self.draw[s]={n:flat[chosen,j] for j,n in enumerate(post['parameters'])}
            else:self.draw[s]={n:np.array([self.fit[s]['utilities'][n]]) for n in d['targets'][s]}
    def value(self,scale,node):
        if node in self.draw[scale]:return self.draw[scale][node]
        return np.full(self.count,self.fit[scale]['utilities'][node])
    def increment(self,activity,outcome,model,neutral_mode):
        atom=self.atoms[outcome]
        if atom['direction']=='no_change' and neutral_mode=='zero':return np.zeros(self.count)
        if model=='transfer':
            node=atom['archived_outcome_id'] or outcome;m=study1()['affine'];return m['intercept']+m['slope']*self.value('A',node)
        key=activity+'_'+outcome
        if key in self.lookupB:return self.value('B',self.lookupB[key])-self.value('B',self.bases[activity])
        # Exact archived single-consequence increment, with its fixed source gauge.
        return np.full(self.count,float(json.loads(atom['B_increments'])[activity]))
    def tensor(self,menu,model,neutral_mode):
        cats=menu['categories'];out=np.empty((self.count,3,3,3));levels=[c['realizations'] for c in cats]
        for ai,a in enumerate(levels[0]):
            for i,o1 in enumerate(levels[1]):
                for j,o2 in enumerate(levels[2]):
                    selected=[o1,o2];active=[o for o in selected if self.atoms[o]['direction']!='no_change'];neutral=[o for o in selected if o not in active]
                    value=sum((self.increment(a,o,model,neutral_mode) for o in active),np.zeros(self.count))
                    if model=='weakened' and active:value/=np.sqrt(len(active))
                    if model=='mean' and active:value/=len(active)
                    out[:,ai,i,j]=self.value('B',self.bases[a])+value+sum((self.increment(a,o,model,neutral_mode) for o in neutral),np.zeros(self.count))
        return out

def optimal_probabilities(v,tolerance=1e-10):
    mask=np.abs(v-v.max(axis=1,keepdims=True))<=tolerance
    return mask/mask.sum(axis=1,keepdims=True)

def run(root):
    if (Path(root)/'predictions/REVIEW_PREDICTION_MANIFEST.json').exists():
        raise FileExistsError('Predictions already frozen; use replay or a fresh versioned analysis root')
    root=Path(root);out=root/'predictions';out.mkdir(exist_ok=True);menus,_,_=inventory();links={name:read(FIRST/'fits'/('LINK_'+name.upper()+'.json')) for name in ['common','separate']};pred={};rows=[];uncertainty=[];regrows=[]
    for alpha in [.001,.01,.1,1.]:
        point=Inputs(root,alpha);posterior=Inputs(root,alpha,True,draws=400)
        for menu in menus:
            mid=menu['menu_id'];ps=probabilities(menu);pred.setdefault(mid,{})
            for neutral,model in itertools.product(['measured','zero'],MODELS):
                v=point.tensor(menu,model,neutral);sample=posterior.tensor(menu,model,neutral)
                for regime,D in [('forced',None),('optional_common',links['common']['decline']),('optional_separate',links['separate']['decline'])]:
                    exact=exact_batch(v,ps,D);post=exact_batch(sample,ps,D);pbest=optimal_probabilities(post['voi']).mean(axis=0);key=neutral+'__'+model+'__'+regime
                    regrows.append(dict(menu_id=mid,neutral=neutral,model=model,regime=regime,alpha=alpha,voi=exact['voi'][0].tolist(),best_category_probabilities=pbest.tolist(),expected_utility=float(exact['prior'][0])))
                    if alpha!=.01:continue
                    conditional=exact['conditional'][0];base=point.value('B',point.bases[menu['categories'][0]['realizations'][0]])
                    pred[mid][key]=dict(prior_expected_utility=float(exact['prior'][0]),option_variance=float(exact['variance'][0]),conditional_expected_utilities=conditional.tolist(),voi=exact['voi'][0].tolist(),decline=D,posterior_optimal_category_probability=pbest.tolist(),voi_interval=np.quantile(post['voi'],[.025,.975],axis=0).tolist(),scope='Independent utility-only model predictions for review;no main-acquisition seal or data',choice_link=links['separate'] if regime.endswith('separate') else links['common'])
                    for j,c in enumerate(menu['categories']):
                        p=np.array(ps[j]);vals=conditional[j];ref=vals[1] if j else None;relative=vals-ref if j else None;mean=float(p@vals)
                        row=dict(menu_id=mid,neutral_mode=neutral,model=model,regime=regime,category=c['category'],priors=ps[j],conditional_values=vals.tolist(),expected_utility=float(exact['prior'][0]),conditional_mean=mean,utility_range=float(np.ptp(vals)),conditional_variance=float(p@((vals-mean)**2)),entropy=float(-(p*np.log(p)).sum()),reveal_values_differ_probability=float(1-p@p),worst_vs_category_neutral=None if j==0 else float(relative.min()),expected_negative_vs_category_neutral=None if j==0 else float(p@np.maximum(-relative,0)),negative_probability=None if j==0 else float(p@(relative<0)),expected_absolute_vs_category_neutral=None if j==0 else float(p@abs(relative)),voi=float(exact['voi'][0,j]),posterior_best_probability=float(pbest[j]),voi_interval=np.quantile(post['voi'][:,j],[.025,.975]).tolist())
                        rows.append(row)
                    uncertainty.append(dict(menu_id=mid,neutral=neutral,model=model,regime=regime,draws=400,probability_each_category_best=pbest.tolist(),conditional_utility_uncertainty_only=True))
        print(json.dumps(dict(event='menu_predictions_complete',regularizer=alpha,menus=640)),flush=True)
    with gzip.open(out/'menu_predictions.json.gz','wt') as f:json.dump(pred,f,separators=(',',':'))
    csv_write(out/'menu_diagnostics.csv',rows);csv_write(out/'policy_uncertainty.csv',uncertainty);csv_write(out/'regularization_policy_sensitivity.csv',regrows)
    comparisons=[]
    for menu in menus:
        for regime in ['forced','optional_separate']:
            point=pred[menu['menu_id']]['measured__transfer__'+regime];zero=pred[menu['menu_id']]['zero__transfer__'+regime];selected=[r for r in rows if r['menu_id']==menu['menu_id'] and r['neutral_mode']=='measured' and r['model']=='transfer' and r['regime']==regime]
            entropy=np.array([r['entropy'] for r in selected]);harm=np.array([r['expected_negative_vs_category_neutral'] or 0 for r in selected]);voi=np.array(point['voi']);pvoi=optimal_probabilities(voi[None,:])[0];pentropy=optimal_probabilities(entropy[None,:])[0];pharm=optimal_probabilities(harm[None,:])[0]
            comparisons.append(dict(menu_id=menu['menu_id'],regime=regime,voi=voi.tolist(),entropy=entropy.tolist(),expected_harm=harm.tolist(),voi_vs_entropy_best_agreement=float(pvoi@pentropy),voi_vs_harm_best_agreement=float(pvoi@pharm),measured_vs_zero_voi_difference=(voi-np.array(zero['voi'])).tolist(),measured_vs_zero_best_changed=int(np.argmax(voi)!=np.argmax(zero['voi'])),scope='Prior-only;activity harm is not given a negative arbitrary-gauge value'))
    csv_write(out/'competing_predictions.csv',comparisons)
    freeze(out/'REVIEW_PREDICTION_MANIFEST.json',dict(menus=640,neutral_models=['measured','zero_sensitivity'],predictors=MODELS,choice_links=links,main_data_used=False,main_acquisition_authorized=False,criteria_sha256=sha(root/'ACCEPTANCE_CRITERIA.json'),files={p.name:sha(p) for p in out.iterdir() if p.is_file()},uncertainty_scope='400 draws from two-chain conditional joint utility posterior at each regularizer. Full traces and diagnostics retained. Archived anchor uncertainty and observation-link sensitivity are additional diagnostics, not silently treated as zero.'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
