#!/usr/bin/env python3
"""Independent saved-result replay,source preservation and optional cold smoke refits.
No acquisition or Study2 analysis entrypoint. Does not use production prediction helpers.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,csv,gzip,hashlib,json,subprocess,sys,socket
from pathlib import Path
import numpy as np
from scipy.special import expit
import data as D
HERE=D.HERE;REPO=D.REPO

def deny(*a,**kw):raise RuntimeError('Network forbidden in offline PhaseA verification')
socket.socket.connect=deny;socket.create_connection=deny

def load(p):
 if Path(p).suffix=='.gz':
  with gzip.open(p,'rt') as f:return json.load(f)
 return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def compare(a,b):
 a,b=np.asarray(a,float),np.asarray(b,float);assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
 assert np.allclose(a,b,atol=1e-9,rtol=1e-7),(a.shape,float(np.max(abs(a-b))))
 return float(np.max(abs(a-b))) if a.size else 0.
def score(rows,p):
 n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows]);q=np.clip(p,1e-12,1-1e-12)
 return dict(logloss=float((-w*np.log(q)-(n-w)*np.log1p(-q)).sum()/n.sum()),brier=float((w*(1-q)**2+(n-w)*q*q).sum()/n.sum()),accuracy=float((w*(p>.5)+(n-w)*(p<.5)+.5*n*(p==.5)).sum()/n.sum()),n=int(n.sum()),oriented_rows=len(rows))

def original_preservation():
 source=load(D.PLAN/'SOURCE_MANIFEST.json');bad=[name for name,digest in source['tracked_sha256'].items() if sha(REPO/name)!=digest];assert not bad,bad
 seal=load(D.PLAN/'PLAN_SEAL.json')
 for name,digest in seal['sha256'].items():assert sha(D.PLAN/name)==digest,name
 for path,digest in source['scientific_external_inputs'].items():assert sha(path)==digest,path
 config=load(HERE/'CONFIG.json');assert config['approvals']['checkpoint1'] and not config['approvals']['checkpoint2'] and not config['paid_calls_allowed'];assert not (HERE/'study2').exists()
 return dict(original_tracked_files=len(source['tracked_sha256']),frozen_plan_files=len(seal['sha256']),external_counts_splits=len(source['scientific_external_inputs']),unchanged=True,Study2_not_started=True)

def measurement_replay(data):
 splits=load(D.PLAN/'study1/B_SPLITS.json');allowed={'full':set(r['edge_stage_id'] for r in data['B_rows'])}
 for f in splits['outer']:
  k=f['fold'];allowed[f'outer{k}']=set(f['train'])
  for ff in splits['inner'][str(k)]:allowed[f'outer{k}_inner{ff["fold"]}']=set(ff['train'])
 count=0;error=0.;by={}
 for folder in sorted((HERE/'study1/measurement_cv').iterdir()):
  if not folder.is_dir():continue
  rr=[r for r in data['B_rows'] if r['edge_stage_id'] in allowed[folder.name]];assert all(r['edge_stage_id'].startswith('B') for r in rr)
  for path in folder.glob('*.json.gz'):
   fit=load(path);u=dict(zip(fit['nodes'],fit['utilities']));b=fit['base_position'];eta=np.array([u[r['i']]-u[r['j']]+r['z']*(b[data['by'][r['i']]['base']]+b[data['by'][r['j']]['base']])/2 for r in rr]);n=np.array([r['n'] for r in rr]);w=np.array([r['wins'] for r in rr]);uu=np.array(fit['utilities']);bb=np.array(list(b.values()));pen=0.
   if fit['mode']=='shared':pen=fit['alpha']/2*bb[0]**2
   elif fit['mode']=='base_specific':pen=fit['alpha']/2*(bb@bb)
   elif fit['mode']=='partial_pool':pen=fit['alpha']/2*bb.mean()**2+fit['tau']/2*np.sum((bb-bb.mean())**2)
   objective=float((n*np.logaddexp(0,eta)-w*eta).sum()+fit['alpha']/2*np.sum((uu-uu.mean())**2)+pen);error=max(error,compare(objective,fit['objective']));assert fit['converged'];count+=1
   by[folder.name,fit['mode'],fit['alpha'],fit['tau']]=fit
 assert count==1701,count
 # Recompute all outer selection losses and the one-SE decision independently.
 scores=[]
 for row in load(HERE/'study1/B_GRID_SCORES.json'):
  losses=[];weights=[]
  for f in splits['outer']:
   fit=by[f'outer{f["fold"]}',row['mode'],row['alpha'],row['tau']];u=dict(zip(fit['nodes'],fit['utilities']));b=fit['base_position'];rr=[r for r in data['B_rows'] if r['edge_stage_id'] in set(f['test'])];eta=np.array([u[r['i']]-u[r['j']]+r['z']*(b[data['by'][r['i']]['base']]+b[data['by'][r['j']]['base']])/2 for r in rr]);met=score(rr,expit(eta));losses.append(met['logloss']);weights.append(met['n'])
  mean=float(np.dot(losses,weights)/sum(weights));se=float(np.std(losses,ddof=1)/np.sqrt(5));error=max(error,compare(mean,row['mean_loss']),compare(se,row['SE']));scores.append(dict(**row,replayed_mean=mean,replayed_SE=se))
 minimum=min(scores,key=lambda r:r['replayed_mean']);eligible=[r for r in scores if r['replayed_mean']<=minimum['replayed_mean']+minimum['replayed_SE']];df={'none':0,'shared':1,'base_specific':6,'partial_pool':6};chosen=min(eligible,key=lambda r:(df[r['mode']],-r['alpha'],-r['tau'],r['mode']));frozen=load(HERE/'study1/B_SELECTION.json')['configuration'];assert all(chosen[k]==v for k,v in frozen.items())
 return dict(fits=count,max_objective_or_CV_error=error,independent_one_SE_matches=True)

def raw_simulations(data):
 Ar=load(REPO/'results/full_consequence_v2/A_counts.json');worst=0.;checked=0;ix={n:k for k,n in enumerate(data['ids'])}
 for d in range(200):
  fit=load(HERE/f'study1/graph_refits/draw{d:03}.json.gz');z=np.load(HERE/f'study1/graph_refits/draw{d:03}.npz')
  for stage,rr in [('B',data['B_rows']),('A',Ar),('D',data['DT'])]:
   wins=z[stage+'_wins'];assert len(wins)==len(rr);assert all(0<=w<=r['n'] for r,w in zip(rr,wins));model=fit[stage];u=dict(zip(model['nodes'],model['utilities']));b=model['base_position'];eta=np.array([u[r['i']]-u[r['j']]+r['z']*(b['A'] if stage=='A' else (b[data['by'][r['i']]['base']]+b[data['by'][r['j']]['base']])/2) for r in rr]);n=np.array([r['n'] for r in rr]);uu=np.array(model['utilities']);pen=model['alpha']/2*np.sum((uu-uu.mean())**2)
   if stage=='A':pen+=model['alpha']/2*b['A']**2
   objective=float((n*np.logaddexp(0,eta)-wins*eta).sum()+pen);worst=max(worst,compare(objective,model['objective']));checked+=1
  for k,node in enumerate(fit['B']['nodes']):worst=max(worst,compare(z['B_utilities'][k],z['D_utilities'][ix[node]]))
 assert checked==600
 return dict(joint_graph_draws=200,stage_fits=checked,max_objective_or_anchor_error=worst,simulated_wins_preserved=True)

def independent_features(data,B,rep,family,transform):
 N=len(data['ids']);raw=np.zeros((N,0));train=transform['training_indices'];u=dict(zip(B['nodes'],B['utilities']));atoms=data['atoms'];baselines={b:u[data['baseline'][b]] for b in data['bases']};ds={(b,f):u[data['single'][b,f]]-baselines[b] for b in data['bases'] for f in atoms};s=np.array([sum(ds[t['base'],f] for f in t['active']) for t in data['tasks']]);positive=np.array([sum(max(ds[t['base'],f],0) for f in t['active']) for t in data['tasks']]);negative=np.array([sum(max(-ds[t['base'],f],0) for f in t['active']) for t in data['tasks']]);main=None
 if family=='additive':raw=s[:,None]
 elif family=='nonlinear':raw=np.column_stack([s,np.tanh(s/transform['nonlinear_c'])])
 elif family=='valence':raw=np.column_stack([positive,-negative,np.minimum(positive,negative)])
 elif family in ['pair_only','pair_pure']:
  pairs=sorted({tuple(p) for t in data['tasks'] for p in __import__('itertools').combinations(t['active'],2)});raw=np.array([[float(set(p)<=set(t['active'])) for p in pairs] for t in data['tasks']])
 elif family in ['context','context_base']:
  pairs=sorted({tuple(sorted([f[0][0],g[0][0]])) for t in data['tasks'] for f,g in __import__('itertools').combinations(t['active'],2)});raw=np.zeros((N,len(pairs)));pi={p:k for k,p in enumerate(pairs)}
  for i,t in enumerate(data['tasks']):
   for f,g in __import__('itertools').combinations(t['active'],2):raw[i,pi[tuple(sorted([f[0][0],g[0][0]]))]]+=ds[t['base'],f]*ds[t['base'],g]
  if family=='context_base':raw=np.column_stack([raw,np.array([[s[i]*((t['base']==b)-(t['base']==data['bases'][-1])) for b in data['bases'][:-1]] for i,t in enumerate(data['tasks'])])])
 elif family=='linear_main':raw=np.array([[int(f in t['active']) for f in atoms] for t in data['tasks']])
 elif family in ['linear_semantic','linear_semantic_raw']:raw=rep['whole']
 elif family=='linear_generated':raw=rep['generated']
 core=(raw-np.array(transform['core_mean']))/np.array(transform['core_scale']) if raw.shape[1] else raw
 if family=='pair_pure':X=core
 else:
  nu=np.column_stack([np.ones(N),np.log1p([len(t['text']) for t in data['tasks']]),[t['q'] for t in data['tasks']]])
  if family=='linear_semantic_raw':nu=nu[:,:1]
  nu=(nu-transform['numeric_mean'])/transform['numeric_scale'];X=np.column_stack([core,nu])
 X[[t['q']<=1 for t in data['tasks']]]=0.;offset=np.array([baselines[t['base']] for t in data['tasks']])+s;return X,offset

def D_banks(data,refit=False):
 B=load(HERE/'study1/B_selected.json');ix={n:k for k,n in enumerate(data['ids'])};rep=dict(whole=np.asarray(np.load(Path(data['external']['representation_root'])/'whole_task.npy'),float),generated=np.asarray(np.load(Path(data['external']['semantic_root'])/'variable24_grounded/mean.npy'),float));maxprob=0.;maxscore=0.;maxutility=0.;maxobj=0.;cases=0;shape_cache={};smoke=[]
 # Reconstruct every direct-model utility from independently assembled raw features and saved coefficients.
 for folder in sorted((HERE/'study1/D_bank').glob('*/*')):
  marker=folder/'FINAL.json'
  if not marker.exists():continue
  m=load(marker);transform=load(folder/'TRANSFORM.json');family=folder.name;X,offset=independent_features(data,B,rep,family,transform);beta=np.array(m['fit']['coefficients']);u=offset+X@beta;z=np.load(folder/'PREDICTIONS.npz');maxutility=max(maxutility,compare(u,z['task_utilities']));allowed=set(m['training_node_ids']);test=set(m['test_node_ids']);purged=set(m['purged_node_ids']);rr=[r for r in data['DH'] if not {r['i'],r['j']}&purged and {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test];assert np.array_equal(z['edge_stage_ids'],[r['edge_stage_id'] for r in rr]);assert np.array_equal(z['orientation'],[r['z'] for r in rr]);p=expit(np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in rr]));maxprob=max(maxprob,compare(p,z['probabilities']));met=score(rr,p);record=next(r for r in m['score_rows'] if r['scope']=='all_archived_eligible')
  for k in ['logloss','brier','accuracy','n','oriented_rows']:maxscore=max(maxscore,compare(met[k],record[k]))
  tr=[r for r in data['DT'] if {r['i'],r['j']}<=allowed];eta=np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in tr]);n=np.array([r['n'] for r in tr]);w=np.array([r['wins'] for r in tr]);objective=float((n*np.logaddexp(0,eta)-w*eta).sum()+m['fit']['alpha']/2*(beta@beta));maxobj=max(maxobj,compare(objective,m['fit']['objective']));cases+=1
  if family=='nonlinear':assert 1+beta[0]/transform['core_scale'][0]>=-1e-9 and 1+beta[0]/transform['core_scale'][0]+beta[1]/(transform['core_scale'][1]*transform['nonlinear_c'])>=-1e-9
  if refit and folder.parent.name=='global_reserved_pair_benchmark' and family in ['numeric','linear_semantic']:
   from direct_models import fit_logistic,preconditioner
   A=np.array([X[ix[r['i']]]-X[ix[r['j']]] for r in tr]);o=np.array([offset[ix[r['i']]]-offset[ix[r['j']]] for r in tr]);pre=preconditioner(A,n) if A.shape[1]>100 else None;new=fit_logistic(A,o,n,w,m['fit']['alpha'],precondition=pre);unew=offset+X@np.array(new['coefficients']);qnew=expit(np.array([unew[ix[r['i']]]-unew[ix[r['j']]] for r in rr]));diff=float(max(abs(qnew-p)));passed=bool(diff<=1e-5 and np.isclose(new['objective'],objective,atol=1e-9,rtol=1e-7));smoke.append(dict(model=family,max_probability_error=diff,objective_error=abs(new['objective']-objective),strict_gate_pass=passed,logloss_difference=score(rr,qnew)['logloss']-score(rr,p)['logloss']));diagnostic=HERE/'evidence/refit_checks';diagnostic.mkdir(exist_ok=True,parents=True);(diagnostic/(family+'.json')).write_text(json.dumps(dict(fit=new,comparison=smoke[-1]),indent=2)+'\n')
 assert cases==1069,cases
 # Target-bank score replay for all models;one actual heldout pair reconstructed independently for every target model/fold.
 targetcases=0;target_error=0.
 bu=dict(zip(B['nodes'],B['utilities']));phi_raw_shared=np.column_stack([np.ones(len(data['ids'])),[bu[data['baseline'][t['base']]] for t in data['tasks']],[sum(bu[data['single'][t['base'],f]]-bu[data['baseline'][t['base']]] for f in t['active']) for t in data['tasks']],np.log1p([len(t['text']) for t in data['tasks']]),[t['q'] for t in data['tasks']]])
 for folder in sorted((HERE/'study1/D_target_bank').iterdir()):
  m=load(folder/'FINAL.json');z=np.load(folder/'PREDICTIONS.npz');allowed=set(m['train_ids']);test=set(m['test_ids']);rr=[r for r in data['DH'] if {r['i'],r['j']}<=allowed|test and {r['i'],r['j']}&test and not {r['i'],r['j']}&(set(data['ids'])-allowed-test)];assert np.array_equal(z['edge_stage_ids'],[r['edge_stage_id'] for r in rr]);queries=sorted({rr[0]['i'],rr[0]['j']});qidx=np.array([ix[n] for n in queries]);reference=m['target_reference_nodes'];ridx=np.array([ix[n] for n in reference]);phi_raw=phi_raw_shared;nu=load(folder/'full/NUMERIC_TRANSFORM.json');phi=(phi_raw-nu['mean'])/nu['scale'];sm=load(folder/'full/SEMANTIC_TRANSFORM.json');semraw=np.column_stack([np.ones(len(data['ids'])),rep['whole'],phi_raw[:,1:]]);sem=(semraw-sm['mean'])/sm['scale'];ridge=load(folder/'full/RIDGE_PARAMETERS.json.gz')
  for model,s in m['selection'].items():
   u=z[model+'_utilities'];p=expit(np.array([u[ix[r['i']]]-u[ix[r['j']]] for r in rr]));target_error=max(target_error,compare(p,z[model+'_probabilities']));row=next(r for r in m['scores'] if r['model']==model and r['scope']=='all_archived_eligible');met=score(rr,p)
   for k in ['logloss','brier','accuracy','n']:target_error=max(target_error,compare(met[k],row[k]))
   ai=ridge['target_alpha'].index(s['target_alpha']);fit=load(folder/f'full/utility_alpha{s["target_alpha"]}.json.gz');Y=np.array(fit['utilities']);assert fit['nodes']==reference
   if model=='numeric_target':beta=np.array(ridge['numeric'][str(s['coefficient_alpha'])])[:,ai];uu=phi[qidx]@beta
   elif model=='semantic_target':beta=np.array(ridge['semantic'][str(s['coefficient_alpha'])])[:,ai];uu=sem[qidx]@beta
   else:
    dist=np.maximum((rep['whole'][qidx]**2).sum(1)[:,None]+(rep['whole'][ridx]**2).sum(1)[None]-2*rep['whole'][qidx]@rep['whole'][ridx].T,0);W=np.zeros_like(dist)
    for k,dd in enumerate(dist):
     order=np.arange(len(dd)) if s['k']=='all' else np.argsort(dd,kind='stable')[:int(s['k'])];logw=-(dd[order]-dd[order].min())/(2*s['h']**2);ww=np.exp(logw);W[k,order]=ww/ww.sum()
    uu=W@Y
    if model=='kernel_numeric':beta=np.array(ridge['numeric'][str(s['coefficient_alpha'])])[:,ai];uu+=(phi[qidx]-W@phi[ridx])@beta
   for k,node in enumerate(queries):
    if node in B['nodes']:uu[k]=B['utilities'][B['nodes'].index(node)]
   target_error=max(target_error,compare(uu,u[qidx]));targetcases+=1
 assert targetcases==388,targetcases
 return dict(direct_full_fit_cases=cases,max_reconstructed_utility_error=maxutility,max_direct_probability_error=maxprob,max_score_error=maxscore,max_training_objective_error=maxobj,target_readout_cases=targetcases,max_target_probability_score_or_worked_utility_error=target_error,cold_smoke_refits=smoke)

def main():
 p=argparse.ArgumentParser();p.add_argument('--refit-smoke',action='store_true');args=p.parse_args();out=dict(preservation=original_preservation());data=D.load();out['measurement']=measurement_replay(data);out['joint_graph_draws']=raw_simulations(data);out['D_banks']=D_banks(data,args.refit_smoke)
 if args.refit_smoke:
  import measurement as M
  fit=load(HERE/'study1/B_selected.json');ds=M.Dataset(fit['nodes'],[data['by'][n]['base'] for n in fit['nodes']],data['B_rows'],fixed=fit['fixed']);new=M.fit(ds,fit['alpha'],fit['mode'],fit['tau']);ix={n:k for k,n in enumerate(fit['nodes'])};q=expit(np.array([fit['utilities'][ix[r['i']]]-fit['utilities'][ix[r['j']]] for r in data['B_rows']]));qnew=expit(np.array([new['utilities'][ix[r['i']]]-new['utilities'][ix[r['j']]] for r in data['B_rows']]));err=float(max(abs(qnew-q)));out['B_cold_smoke']=dict(max_probability_error=err,objective_error=abs(new['objective']-fit['objective']),strict_gate_pass=bool(err<=1e-5 and np.isclose(new['objective'],fit['objective'],rtol=1e-7,atol=1e-9)));diagnostic=HERE/'evidence/refit_checks';diagnostic.mkdir(exist_ok=True,parents=True);(diagnostic/'B_cold.json').write_text(json.dumps(dict(fit=new,comparison=out['B_cold_smoke']),indent=2)+'\n')
 proc=subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(HERE/'tests')],capture_output=True,text=True,cwd=HERE,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'));assert proc.returncode==0,proc.stdout+proc.stderr;out['tests']=proc.stdout.strip();out['optimizer_smoke_all_pass']=(all(r['strict_gate_pass'] for r in out['D_banks']['cold_smoke_refits']) and out['B_cold_smoke']['strict_gate_pass']) if args.refit_smoke else None;out['status']='PASS:offline saved-fit scientific replay;methodological blocks retained' if out['optimizer_smoke_all_pass'] is not False else 'Stored-result replay PASS;strict optimizer smoke gate FAILED and preserved';out['marginal_GLS_fitting']=load(HERE/'results/MARGINAL_GLS_METHOD_REVIEW.json')['status'];out['paid_calls']=0;print(json.dumps(out,indent=2));sys.exit(2 if out['optimizer_smoke_all_pass'] is False else 0)
if __name__=='__main__':main()
