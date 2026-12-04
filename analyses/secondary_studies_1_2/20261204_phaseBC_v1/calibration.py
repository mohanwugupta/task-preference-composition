"""Independent existing-response calibration;no main outcomes imported."""
import copy,sqlite3,itertools,hashlib,csv
import numpy as np
from scipy.special import expit
from context import *
ALPHAS=[.0001,.001,.01,.1,1,10,100,1000,10000]

def records(root):
 conn=sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro',uri=True);out=[json.loads(r[0]) for r in conn.execute('select response from jobs where response is not null')];conn.close();return out

def count_rows(records,scale,initial=False):
 out={}
 for r in records:
  j=r.get('job',{});stage=j.get('stage');stages=['new_A','neutral_A'] if scale=='A' else ['new_B','neutral_B']
  if (initial and stage not in stages) or (not initial and j.get('scale')!=scale):continue
  choices=j['original']['choices'];a,b=sorted(choices);z=1 if choices[0]==a else -1;v=out.setdefault((a,b,z),dict(i=a,j=b,z=z,n=0,wins=0,attempts=0,role='train',edge_id='|'.join([a,b])))
  v['attempts']+=1
  if r['status']=='valid':
   answer=j['answer_to_node'][r['answer']];assert answer in choices;v['n']+=1;v['wins']+=int(answer==a)
 return list(out.values())

def merge_counts(*banks):
 out={}
 for rr in banks:
  for r in rr:
   key=r['i'],r['j'],r['z'];o=out.setdefault(key,dict(r,n=0,wins=0,attempts=0))
   for key in ['n','wins','attempts']:o[key]+=r[key]
 return list(out.values())

def anchored_folds(rows,nodes,fixed,k=5):
 edges={r['edge_id']:(r['i'],r['j']) for r in rows if r['n']};folds=[]
 for fold in range(k):
  test={e for e in edges if int(hashlib.sha256(e.encode()).hexdigest()[:8],16)%k==fold};parent={n:n for n in nodes};anch={n:n in fixed for n in nodes}
  def find(n):
   while parent[n]!=n:parent[n]=parent[parent[n]];n=parent[n]
   return n
  def join(a,b):
   a,b=find(a),find(b)
   if a!=b:parent[b]=a;anch[a]=anch[a] or anch[b]
  for e,(a,b) in edges.items():
   if e not in test:join(a,b)
  protected=set()
  for e in sorted(test):
   a,b=edges[e];aa,bb=find(a),find(b)
   if aa!=bb and not(anch[aa] and anch[bb]):join(a,b);protected.add(e)
  assert all(anch[find(n)] for n in nodes if n not in fixed)
  folds.append(dict(fold=fold,train=sorted(set(edges)-(test-protected)),test=sorted(test-protected),protected=sorted(protected)))
 return folds

def reanchor_links(rows,utilities):
 out=copy.deepcopy(rows)
 for r in out:
  tasks=sorted(n for n in r['choices'] if n!='DECLINE');r['utilities']=[utilities[tasks[0]],utilities[tasks[1]] if len(tasks)>1 else 0.]
 return out

def reference_objective(fit,rows):
 u=dict(zip(fit['nodes'],fit['utilities']));b=fit['base_position'];labels=fit.get('verification_base_labels',{n:'A' for n in u});v=np.array(list(u.values()));eta=np.array([u[r['i']]-u[r['j']]+r['z']*(b[labels[r['i']]]+b[labels[r['j']]])/2 for r in rows]);n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows]);return float(np.sum(n*np.logaddexp(0,eta)-w*eta)+fit['alpha']/2*np.sum((v-v.mean())**2))

def prepare():
 proposal=read(A/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json');plan=read(FIRST/'calibration_plan.json');r1=records(FIRST);r2=records(SECOND);out={};baseline={}
 with (REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv').open() as f:
  for r in csv.DictReader(f):
   if json.loads(r['active'])==[]:baseline[r['base']]=r['task_id']
 by={r['task_id']:r['base'] for r in csv.DictReader((REPO/'docs/researcher_handoff/evidence/all_task_values_and_predictions_4164.csv').open())};by.update({r['calibration_id']:r['base'] for r in plan['new_B_targets']+plan['neutral_B_targets']})
 for scale in ['A','B']:
  fixed=proposal['point_anchors']['A' if scale=='A' else 'B_D'];targets=[r['outcome_id' if scale=='A' else 'calibration_id'] for r in plan['new_'+scale+'_targets']+plan['neutral_'+scale+'_targets']];rows=merge_counts(count_rows(r1,scale,True),count_rows(r2,scale,False));nodes=list(fixed)+targets;labels=['A']*len(nodes) if scale=='A' else [by[n] for n in nodes];position={'A':proposal['recommended_source']['A_position']} if scale=='A' else read(A/'study1/B_selected.json')['base_position'];splits=anchored_folds(rows,nodes,fixed)
  out[scale]=dict(fixed=fixed,targets=targets,nodes=nodes,labels=labels,position=position,rows=rows,folds=splits);save(HERE/f'calibration/{scale}_INPUTS.json',out[scale])
 # Link counts/mapping are exported from independent original calibration only.
 from experiments.information_seeking.calibration_results import link_rows
 links={s:link_rows(r1,s) for s in ['train','heldout']};save(HERE/'calibration/LINK_COUNTS_ORIGINAL.json',links)
 save(HERE/'calibration/INPUT_SUMMARY.json',dict(scales={s:dict(nodes=len(v['nodes']),fixed=len(v['fixed']),targets=len(v['targets']),oriented_counts=len(v['rows']),valid=sum(r['n'] for r in v['rows']),attempts=sum(r['attempts'] for r in v['rows'])) for s,v in out.items()},original_receipts=len(r1),targeted_receipts=len(r2),link_train_rows=len(links['train']),link_heldout_rows=len(links['heldout']),new_API_calls=0,main_responses_opened=False))
 return out,links

def fit_one(d,rows,alpha,warm=None,fixed=None,position=None):
 ds=M.Dataset(d['nodes'],d['labels'],rows,fixed=d['fixed'] if fixed is None else fixed,position_fixed=d['position'] if position is None else position);fit=M.fit(ds,alpha,'none',1.,warm=warm);fit['verification_base_labels']=dict(zip(d['nodes'],d['labels']));assert np.isclose(reference_objective(fit,rows),fit['objective'],atol=1e-9,rtol=1e-7);return fit

def select(d,scale):
 records=[]
 for fold in d['folds']:
  tr=[r for r in d['rows'] if r['edge_id'] in set(fold['train'])];va=[r for r in d['rows'] if r['edge_id'] in set(fold['test'])];warm=None;assert va
  for alpha in ALPHAS:
   path=HERE/f'calibration/{scale}/fold{fold["fold"]}_alpha{alpha}.json.gz'
   if path.exists():fit=read(path)
   else:fit=fit_one(d,tr,alpha,warm);save(path,fit)
   warm=fit['theta'];u=dict(zip(fit['nodes'],fit['utilities']));b=fit['base_position'];label=fit['verification_base_labels'];p=expit([u[r['i']]-u[r['j']]+r['z']*(b[label[r['i']]]+b[label[r['j']]])/2 for r in va]);records.append(dict(alpha=alpha,fold=fold['fold'],**M.metrics(va,p)))
 scores=[]
 for a in ALPHAS:
  rr=[r for r in records if r['alpha']==a];scores.append(dict(alpha=a,loss=sum(r['n']*r['logloss'] for r in rr)/sum(r['n'] for r in rr),SE=float(np.std([r['logloss'] for r in rr],ddof=1)/np.sqrt(5))))
 best=min(scores,key=lambda r:r['loss']);chosen=max((r for r in scores if r['loss']<=best['loss']+best['SE']),key=lambda r:r['alpha']);full={};warm=None
 for a in sorted(set([chosen['alpha'],.001,.01,.1,1.])):
  path=HERE/f'calibration/{scale}/full_alpha{a}.json.gz';fit=read(path) if path.exists() else fit_one(d,d['rows'],a,warm);save(path,fit);warm=fit['theta'];full[a]=fit
 save(HERE/f'calibration/{scale}_SELECTION.json',dict(selected=chosen,scores=scores,fold_scores=records,heldout_main_used=False,rule='One-SE then largest alpha;all utility estimates refit per training fold'));save(HERE/f'calibration/{scale}_SELECTED.json',full[chosen['alpha']]);return full[chosen['alpha']]

def run():
 d,links=prepare();fits={}
 for scale in ['A','B']:
  fits[scale]=select(d[scale],scale);print(json.dumps(dict(event='independent_scale_selected',scale=scale,alpha=fits[scale]['alpha'])),flush=True)
 from experiments.information_seeking.calibration import fit_link
 from experiments.information_seeking.calibration_results import link_probabilities
 source=read(A/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json')['point_anchors']['B_D'];train=reanchor_links(links['train'],source);held=reanchor_links(links['heldout'],source);ll={}
 for name in ['common','separate']:
  fit=fit_link(train,common_sensitivity=name=='common');ll[name]=fit;save(HERE/f'calibration/LINK_{name.upper()}.json',fit)
 save(HERE/'calibration/LINK_TRAINING_FREEZE.json',dict(links=ll,training_counts_sha256=sha(HERE/'calibration/LINK_COUNTS_ORIGINAL.json'),main_information_or_final_responses_used=False,source_anchor_bank_sha256=sha(A/'study1/PROPOSED_STUDY2_SOURCE_ANCHORS.json')))
 diagnostics=[]
 for name,fit in ll.items():
  for group in ['all','decline_binary','choice_link_forced','choice_link_optional']:
   rr=[r for r in held if group=='all' or r['stage']==group];p=[link_probabilities(r,fit) for r in rr];n=sum(sum(r['counts']) for r in rr);loss=sum(-np.dot(r['counts'],np.log(np.maximum(q,1e-15))) for r,q in zip(rr,p))/n;diagnostics.append(dict(model=name,stage=group,n=n,logloss=float(loss),retrospective_heldout=True))
 save(HERE/'results/INDEPENDENT_LINK_HELDOUT.json',diagnostics);print('POINT_CALIBRATION_COMPLETE',flush=True)
if __name__=='__main__':run()
