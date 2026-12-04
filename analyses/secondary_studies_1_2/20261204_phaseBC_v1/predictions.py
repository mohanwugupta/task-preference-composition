"""Exact27-state evaluation and intrinsic/instrumental predictors;no main behavior."""
import itertools,csv
import numpy as np
from scipy.special import softmax
from context import *
FEATURES=['magnitude','range','entropy','difference_probability','variance','harm','voi','behavior_value','expected_relative','positive','negative','activity_magnitude']

def exact(v,p,decline=None):
 v=np.asarray(v);p=np.asarray(p);w=p[0,:,None,None]*p[1,None,:,None]*p[2,None,None,:];prior=(v*w).sum((1,2,3));conditional=[];voi=[]
 for j in range(3):
  remaining=np.ones((3,3,3))
  for k in range(3):
   if k!=j:
    shape=[1]*3;shape[k]=3;remaining*=p[k].reshape(shape)
  c=(v*remaining).sum(tuple(k+1 for k in range(3) if k!=j));conditional.append(c);best=np.maximum(c[:,:,None],c[:,None,:]);base=prior
  if decline is not None:best=np.maximum(best,np.asarray(decline)[:,None,None]);base=np.maximum(prior,decline)
  gain=(best*p[j,:,None]*p[j,None,:]).sum((1,2))-base
  assert gain.min()>-1e-9;voi.append(np.maximum(gain,0.))
 return dict(prior=prior,conditional=np.stack(conditional,1),voi=np.stack(voi,1))

def predictors(e,p):
 c=e['conditional'];ref=c[:,:,1].copy();ref[:,0]=c[:,0].mean(1);relative=c-ref[:,:,None];mean=(c*p).sum(2);M=(abs(relative[:,:,0])+abs(relative[:,:,2]))/2;M[:,0]=abs(relative[:,0]).mean(1);harm=(np.maximum(-relative,0)*p).sum(2);harm[:,0]=0.;act=np.zeros_like(M);act[:,0]=M[:,0]
 return dict(magnitude=M,range=np.ptp(c,2),entropy=np.broadcast_to(-(p*np.log(p)).sum(1),M.shape),difference_probability=np.broadcast_to(1-(p*p).sum(1),M.shape),variance=((c-mean[:,:,None])**2*p).sum(2),harm=harm,voi=e['voi'],expected_relative=(relative*p).sum(2),positive=relative[:,:,2],negative=relative[:,:,0],activity_magnitude=act)

def behavior_value(e,p,links,optional):
 c=e['conditional'];prior=e['prior'];lam=np.array([r['lambda_optional' if optional else 'lambda_forced'] for r in links]);pos=np.array([r['position_optional'] if optional else r['position_forced']/2 for r in links]);D=np.array([r['decline'] for r in links]);out=[]
 def chosen(a,b):
  values=np.stack([a,b,D],axis=-1) if optional else np.stack([a,b],axis=-1);q=softmax(lam[:,None]*values+pos[:,None]*np.linspace(1,-1,values.shape[-1]),axis=-1);return (q*values).sum(-1)
 base=chosen(prior,prior)
 for j in range(3):out.append(sum(p[j,a]*p[j,b]*chosen(c[:,j,a],c[:,j,b]) for a,b in itertools.product(range(3),repeat=2))-base)
 return np.stack(out,1)

class Bank:
 def __init__(self,draws=False,bridge='GLS'):
  self.atoms={r['id']:r for r in csv.DictReader((STIM/'atomic_outcomes.csv').open())};self.base={r['base']:r['task_id'] for r in csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()) if json.loads(r['active'])==[]};old=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open()));atoms=list(csv.DictReader((REPO/'docs/researcher_handoff/evidence/atomic_outcome_values_72.csv').open()));key={r['outcome_id']:(r['feature'],int(r['realization'])) for r in atoms};self.single={(r['base'],tuple(json.loads(r['active'])[0])):r['task_id'] for r in old if json.loads(r['active'])};plan=read(FIRST/'calibration_plan.json');self.newB={(r['base'],r['outcome_id']):r['calibration_id'] for r in plan['new_B_targets']+plan['neutral_B_targets']};self.oldkeys=key;self.values={};self.draws=draws
  if draws:
   z=np.load(HERE/'calibration/UTILITY_DRAWS.npz');self.count=400;self.affine=z[bridge]
   for s in ['A','B']:
    block=z[s];self.values[s]={n:block[:,j] for j,n in enumerate(z[s+'_nodes'].tolist())}
  else:
   self.count=1;self.affine=np.array([read(HERE/'calibration/BRIDGE_POINT.json')[bridge]])
   for s in ['A','B']:
    f=read(HERE/f'calibration/{s}_SELECTED.json');self.values[s]={n:np.array([v]) for n,v in zip(f['nodes'],f['utilities'])}
 def increment(self,b,o,model,neutral):
  atom=self.atoms[o]
  if neutral=='zero' and atom['direction']=='no_change':return np.zeros(self.count)
  if model=='transfer':return self.affine[:,0]+self.affine[:,1]*self.values['A'][atom['archived_outcome_id'] or o]
  n=self.newB.get((b,o))
  if n is None:n=self.single[b,self.oldkeys[atom['archived_outcome_id']]]
  return self.values['B'][n]-self.values['B'][self.base[b]]
 def tensor(self,m,model='transfer',neutral='measured'):
  levels=[c['realizations'] for c in m['categories']];v=np.empty((self.count,3,3,3))
  for i,b in enumerate(levels[0]):
   for j,o1 in enumerate(levels[1]):
    for k,o2 in enumerate(levels[2]):
     active=[o for o in [o1,o2] if self.atoms[o]['direction']!='no_change'];neut=[o for o in [o1,o2] if o not in active];div=np.sqrt(len(active)) if model=='weakened' and active else len(active) if model=='mean' and active else 1;v[:,i,j,k]=self.values['B'][self.base[b]]+sum((self.increment(b,o,model,neutral) for o in active),np.zeros(self.count))/div+sum((self.increment(b,o,model,neutral) for o in neut),np.zeros(self.count))
  return v
 def standalone(self,m):
  v=np.empty((self.count,3,3));levels=[c['realizations'] for c in m['categories']]
  for j,oo in enumerate(levels):
   for k,o in enumerate(oo):
    if j==0:v[:,j,k]=self.values['B'][self.base[o]]
    else:v[:,j,k]=self.values['A'][self.atoms[o]['archived_outcome_id'] or o]
  # Activity on task scale is returned separately;never pool it with A-scale consequences.
  return v

def run():
 assert not (HERE/'PREDICTION_BANK_SEAL.json').exists();ms=menus();point=Bank();draw=Bank(True);lp={n:[read(HERE/f'calibration/LINK_{n.upper()}.json')] for n in ['common','separate']};ld=read(HERE/'calibration/LINK_DRAWS.json');scope=[('forced',False,'separate'),('forced_common',False,'common'),('optional_separate',True,'separate'),('optional_common',True,'common')];files={};count=0
 for bridge in ['GLS','OLS']:
  if bridge=='OLS':point=Bank(bridge=bridge);draw=Bank(True,bridge)
  for model,neutral in itertools.product(['transfer','singleton','weakened','mean'],['measured','zero']):
   if bridge=='OLS' and (model,neutral)!=('transfer','measured'):continue
   vv=[point.tensor(m,model,neutral) for m in ms];vd=[draw.tensor(m,model,neutral) for m in ms]
   for name,optional,link in scope:
    path=HERE/f'predictions/{bridge}__{model}__{neutral}__{name}.npz';arrays=dict(point=np.empty((640,3,len(FEATURES))),draws=np.empty((400,640,3,len(FEATURES))),conditional_point=np.empty((640,3,3)),conditional_draws=np.empty((400,640,3,3)),prior_point=np.empty(640),prior_draws=np.empty((400,640)))
    for i,m in enumerate(ms):
     p=np.array([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']])
     for isdraw,v,links in [(False,vv[i],lp[link]),(True,vd[i],ld[link])]:
      e=exact(v,p,np.array([r['decline'] for r in links]) if optional else None);x=predictors(e,p);x['behavior_value']=behavior_value(e,p,links,optional);xx=np.stack([x[f] for f in FEATURES],-1)
      if isdraw:arrays['draws'][:,i]=xx;arrays['conditional_draws'][:,i]=e['conditional'];arrays['prior_draws'][:,i]=e['prior']
      else:arrays['point'][i]=xx[0];arrays['conditional_point'][i]=e['conditional'][0];arrays['prior_point'][i]=e['prior'][0]
    path.parent.mkdir(exist_ok=True);np.savez_compressed(path,**arrays);files[str(path.relative_to(HERE))]=sha(path);count+=1
   print(json.dumps(dict(event='predictors_built',bridge=bridge,model=model,neutral=neutral,banks=count)),flush=True)
 save(HERE/'PREDICTION_BANK_SEAL.json',dict(status='independent_of_main_behavior',menu_ids=[m['menu_id'] for m in ms],menus=640,draws=400,unique_source_draws=200,features=FEATURES,banks=count,sha256=files,calibration_files={str(p.relative_to(HERE)):sha(p) for p in (HERE/'calibration').glob('*.json')},old_predictions_unchanged=True,main_responses_opened=False,uncertainty='Conditional parametric source/new-observation/link refits;not validated coverage',forced_common='Additional noisy-policy link sensitivity;normative forced VOI remains same'))
 print('PREDICTION_BANK_FROZEN',flush=True)
if __name__=='__main__':run()
