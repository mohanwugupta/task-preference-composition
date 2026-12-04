"""Study2 final-choice diagnosis and fixed,training-only bounded alternatives."""
import itertools,time
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar,minimize
from context import *
from policy import behavior
from predictions import Bank
from choice import state_evaluations,choice_probabilities,tie_loss_gradient
DRAWS=np.linspace(0,399,32).astype(int);DATA=None

def init():
 global DATA
 if DATA is not None:return DATA
 ms=menus();mi={m['menu_id']:i for i,m in enumerate(ms)};rows=behavior();links=read(HERE/'calibration/LINK_DRAWS.json')['separate'];links=[links[i] for i in DRAWS];bank=Bank(True);parts=[];ps=[]
 for m in ms:
  levels=[c['realizations'] for c in m['categories']];v=np.empty((400,3,3))
  for j,ls in enumerate(levels):
   for k,o in enumerate(ls):v[:,j,k]=bank.values['B'][bank.base[o]] if j==0 else bank.increment(levels[0][0],o,'transfer','measured')
  parts.append(v[DRAWS]);ps.append([[1/3]*3 if c['category']=='activity' else np.array(c['percent'])/100 for c in m['categories']])
 parts=np.stack(parts,1);ps=np.array(ps);groups=defaultdict(lambda:np.zeros(3,int));planned=Counter();missing=[];msby={m['menu_id']:m for m in ms};lookup=[]
 for r in rows:
  if r['selected_category'] is None:missing.append(r);continue
  j=[c['category'] for c in msby[r['menu_id']]['categories']].index(r['selected_category']);a,b=r['hidden'][r['selected_category']];a,b=(b,a) if r['swap'] else (a,b);key=(r['regime'],r['arm'],mi[r['menu_id']],j,a,b);planned[key]+=1
  if r['final_choice'] in ['A','B','DECLINE']:groups[key][['A','B','DECLINE'].index(r['final_choice'])]+=1
  lookup.append((r,key))
 keys=sorted(planned);ix={k:i for i,k in enumerate(keys)};Y=np.array([groups[k] for k in keys]);DATA=dict(ms=ms,mi=mi,rows=rows,links=links,parts=parts,p=ps,keys=keys,Y=Y,planned=np.array([planned[k] for k in keys]),lookup=lookup,missing=missing,key_ix=ix)
 return DATA

def conditional(parts,p,model='EU',theta=None):
 # parts:draw,menu,category,realization. All primary tensors are additive.
 v=parts.copy();pp=p.copy()
 if model=='power':pp=pp**theta;pp/=pp.sum(-1,keepdims=True)
 if model=='reference':
  v[:,:,1:]+= (theta-1)*np.minimum(parts[:,:,1:]-parts[:,:,1:,1,None],0)
 expected=(v*pp[None]).sum(-1);prior=expected.sum(-1);C=prior[:,:,None,None]-expected[:,:,:,None]+v
 if model=='revealed_only':
  unknown=parts[:,:,:,1].copy();unknown[:,:,0]=expected[:,:,0];C=unknown.sum(-1)[:,:,None,None]-unknown[:,:,:,None]+parts
 if model=='worst':
  worst=parts.min(-1);C=(1-theta)*C+theta*(worst.sum(-1)[:,:,None,None]-worst[:,:,:,None]+parts)
 if model=='revelation':
  ref=parts[:,:,:,1].copy();ref[:,:,0]=parts[:,:,0].mean(-1);C+=theta*(parts-ref[:,:,:,None])
 return C

def probability(C,keys,links,zero=False,position=None,tie=None,return_draws=False):
 n=len(keys);i=np.array([k[2] for k in keys]);j=np.array([k[3] for k in keys]);a=np.array([k[4] for k in keys]);b=np.array([k[5] for k in keys]);Avalue=C[:,i,j,a];Bvalue=C[:,i,j,b];optional=np.array([k[0]=='optional' for k in keys]);L=np.array([[l['lambda_forced'],l['lambda_optional']] for l in links]);bias=np.array([[l['position_forced']/2,l['position_optional']] for l in links]);D=np.array([l['decline'] for l in links]);q=np.zeros((len(links),n,3))
 for op in [False,True]:
  mask=optional==op;val=np.stack([Avalue[:,mask],Bvalue[:,mask],np.broadcast_to(D[:,None],Avalue[:,mask].shape)],-1) if op else np.stack([Avalue[:,mask],Bvalue[:,mask]],-1);bo=np.zeros(len(links)) if zero else bias[:,int(op)]
  if position is not None:bo[:]=position
  qq=softmax(L[:,int(op),None,None]*val+bo[:,None,None]*np.linspace(1,-1,val.shape[-1]),-1)
  if tie is not None:
   weight=tie[0]*np.exp(-abs(Avalue[:,mask]-Bvalue[:,mask])/.05);default=np.array([tie[1],1-tie[1],0] if op else [tie[1],1-tie[1]]);qq=(1-weight[:,:,None])*qq+weight[:,:,None]*default
  q[:,mask,:val.shape[-1]]=qq
 return q if return_draws else q.mean(0)

def loss(y,q):return float(-np.sum(y*np.log(np.maximum(q,1e-15)))/y.sum())
def one(job):
 regime,arm,fi=job;d=init();fold=read(MAIN/'heldout_splits.json')[fi];path=HERE/f'choices/{regime}/{arm}/fold{fi:02}';path.mkdir(parents=True,exist_ok=True)
 if (path/'SCORES.json').exists():return read(path/'SCORES.json')
 ids=np.array([d['ms'][k[2]]['menu_id'] for k in d['keys']]);same=np.array([k[0]==regime and k[1]==arm for k in d['keys']]);tr=np.flatnonzero(same&np.isin(ids,fold['train_menu_ids']));te=np.flatnonzero(same&np.isin(ids,fold['test_menu_ids']));trainkeys=[d['keys'][i] for i in tr];testkeys=[d['keys'][i] for i in te];y=d['Y'];base=conditional(d['parts'],d['p']);fitparams={};scores=[];allq={}
 def evaluate(name,C,position=None,zero=False,tie=None,theta=None,links_override=None):
  q=probability(C,testkeys,d['links'] if links_override is None else links_override,zero,position,tie);n=int(y[te].sum());brier=float(np.sum(y[te].sum(1)*(q*q).sum(1)-2*(y[te]*q).sum(1)+y[te].sum(1))/n);scores.append(dict(model=name,regime=regime,arm=arm,fold=fi,scheme=fold['scheme'],held_group=fold['held_group'],n=n,planned=int(d['planned'][te].sum())+sum(m['regime']==regime and m['arm']==arm and m['menu_id'] in fold['test_menu_ids'] for m in d['missing']),logloss=loss(y[te],q),brier=brier,accuracy=float(y[te,np.argmax(q,1)].sum()/n),parameter=theta,position=position));allq[name]=q
 evaluate('independently_revised_EU',base);evaluate('zero_position_EU',base,zero=True)
 opt=minimize_scalar(lambda b:loss(y[tr],probability(base,trainkeys,d['links'],position=b)),bounds=(-10,10),method='bounded',options={'xatol':1e-8});beta=float(opt.x);assert opt.success;fitparams['position']=dict(value=beta,objective=float(opt.fun),train_menus=fold['train_menu_ids']);evaluate('EU_train_position',base,position=beta)
 flat=np.zeros_like(base);positionlinks=[dict(l,decline=0.) for l in d['links']];posonly=minimize_scalar(lambda b:loss(y[tr],probability(flat,trainkeys,positionlinks,position=b)),bounds=(-10,10),method='bounded');evaluate('position_only',flat,position=float(posonly.x),links_override=positionlinks)
 for name,model,bounds in [('revealed_only','revealed_only',None),('worst_case','worst',(0,1)),('probability_weighting','power',(.25,4)),('revelation_overweighting','revelation',(0,2)),('reference_dependent','reference',(.25,4))]:
  if bounds is None:theta=None;C=conditional(d['parts'],d['p'],model);meta=dict(parameter=None)
  else:
   def objective(t):return loss(y[tr],probability(conditional(d['parts'],d['p'],model,t),trainkeys,d['links'],position=beta))
   opt=minimize_scalar(objective,bounds=bounds,method='bounded',options={'xatol':1e-5});assert opt.success;theta=float(opt.x);C=conditional(d['parts'],d['p'],model,theta);meta=dict(parameter=theta,objective=float(opt.fun),bounds=bounds,near_boundary=bool(min(abs(theta-bounds[0]),abs(theta-bounds[1]))<.001))
  fitparams[name]=meta;evaluate(name,C,position=beta,theta=theta)
 rawbase=probability(base,trainkeys,d['links'],position=beta,return_draws=True);ii=np.array([k[2] for k in trainkeys]);jj=np.array([k[3] for k in trainkeys]);aa=np.array([k[4] for k in trainkeys]);bb=np.array([k[5] for k in trainkeys]);concentration=np.exp(-abs(base[:,ii,jj,aa]-base[:,ii,jj,bb])/.05)
 def tieobj(x):return tie_loss_gradient(x,rawbase,concentration,y[tr])
 opt=minimize(tieobj,[.5,.5],jac=True,bounds=[(0,1),(0,1)],method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8});save(path/'TIE_OPTIMIZER_ATTEMPT.json',dict(success=bool(opt.success),message=str(opt.message),parameters=opt.x.tolist(),objective=float(opt.fun),analytic_gradient=True));assert opt.success;fitparams['tie_sensitive']=dict(t=float(opt.x[0]),default_A=float(opt.x[1]),objective=float(opt.fun),scope='Requires numerical-rank/identifiability diagnosis;two parameters may not be separately identified');evaluate('tie_sensitive',base,position=beta,tie=opt.x)
 # The original frozen EU is scored separately from its original response-level bank later.
 save(path/'PARAMETERS.json',fitparams);np.savez_compressed(path/'PREDICTIONS.npz',row_indices=te,counts=y[te],planned=d['planned'][te],**allq);save(path/'SCORES.json',scores);return scores

def run():
 d=init();z=read(HERE/'PREDICTION_BANK_SEAL.json');assert len(d['rows'])==92160
 # Verify optimized additive evaluation against literal tensor interventions on an actual menu.
 bank=Bank(True);m=d['ms'][0];V=bank.tensor(m)[DRAWS];p=d['p'][0];errors={}
 for model,theta in [('EU',None),('revealed_only',None),('worst',.4),('power',1.3),('revelation',.6),('reference',1.7)]:
  C=conditional(d['parts'][:,:1],d['p'][:1],model,theta);err=0.
  for j,r in itertools.product(range(3),repeat=2):err=max(err,float(np.max(abs(state_evaluations(V,p,j,r,model,theta)-C[:,0,j,r]))))
  assert err<1e-9;errors[model]=err
 save(HERE/'evidence/CHOICE_ACCOUNT_REFERENCE.json',dict(actual_menu=m['menu_id'],draws=32,max_errors=errors))
 # Every trial remains;invalids are separate dispositions,never filled with A/B.
 save(HERE/'choices/GROUPED_INPUTS.json',dict(keys=d['keys'],counts=d['Y'].tolist(),planned=d['planned'].tolist(),no_selected_category_trials=[r['trial_id'] for r in d['missing']],source_sha256=sha(MAIN/'analysis/trial_outcomes_92160.jsonl.gz')))
 jobs=list(itertools.product(['forced','optional'],['self','random'],range(14)));results=[];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=4) as ex:
  for n,f in enumerate(as_completed([ex.submit(one,j) for j in jobs]),1):
   results.extend(f.result());save(HERE/'results/CHOICE_FOLD_SCORES.json',results)
   if n%4==0:print(json.dumps(dict(folds=n,total=56,seconds=time.monotonic()-start)),flush=True)
 print('CHOICE_FITS_COMPLETE',flush=True)
if __name__=='__main__':run()
