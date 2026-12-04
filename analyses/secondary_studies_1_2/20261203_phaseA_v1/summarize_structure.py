"""Unique-condition valence/extra-triple/marginal effects with joint graph draws."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,itertools
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import data as D
from run_measurement import save,load
HERE=D.HERE

def bh(p):
 p=np.array(p,float);order=np.argsort(p);q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];out=np.empty_like(q);out[order]=np.minimum(q,1);return out

def valence(a,b,eps=.05):return np.where((a>eps)&(b>eps),'positive_positive',np.where((a<-eps)&(b<-eps),'negative_negative',np.where(((a>eps)&(b<-eps))|((a<-eps)&(b>eps)),'mixed','near_zero')))

def diagnostic_separation(nodes,rows,anchors):
 ix={n:k for k,n in enumerate(nodes)};N=len(nodes);r=[];c=[]
 for x in rows:
  if x['wins']>0:r.append(ix[x['i']]);c.append(ix[x['j']])
  if x['wins']<x['n']:r.append(ix[x['j']]);c.append(ix[x['i']])
 for n in anchors:r.extend([N,ix[n]]);c.extend([ix[n],N])
 graph=coo_matrix((np.ones(len(r)),(r,c)),shape=(N+1,N+1)).tocsr();nc,labels=connected_components(graph,directed=True,connection='strong');return {n:bool(labels[ix[n]]==labels[N]) for n in nodes},int(nc)

def extract(data,U,draws,bank):
 ix={n:k for k,n in enumerate(data['ids'])};base=data['baseline'];single=data['single'];lookup=data['lookup'];pairrows=[];triples=[];margins=[];pairdraw=[];pairlabels=[];tripledraw=[];margindraw=[];basedraw=[]
 for t in data['tasks']:
  b=t['base'];S=t['active'];j=ix[t['id']];bix=ix[base[b]];di=np.array([U[ix[single[b,f]]]-U[bix] for f in S]);ddi=np.array([draws[:,ix[single[b,f]]]-draws[:,bix] for f in S])
  if t['q']==2:
   a,c=S;idx=[j,ix[single[b,a]],ix[single[b,c]],bix];v=float(U[idx]@np.array([1,-1,-1,1]));d=draws[:,idx]@np.array([1,-1,-1,1]);label=str(valence(di[0],di[1]));labels=valence(ddi[0],ddi[1]);lo,hi=np.percentile(d,[2.5,97.5]);pairrows.append(dict(bank=bank,task_id=t['id'],base=b,atoms=S,valence=label,nominal_valence='mixed' if ('+' in a[0])!=('+' in c[0]) else 'positive_positive' if '+' in a[0] else 'negative_negative',delta1=float(di[0]),delta2=float(di[1]),summed_increment=float(di.sum()),interaction=v,interval=[float(lo),float(hi)],direction_relative_to_addition=None if abs(di.sum())<=.05 else float(np.sign(di.sum())*v)));pairdraw.append(d);pairlabels.append(labels)
  if t['q']==3:
   pairs=list(itertools.combinations(S,2));pu=np.array([U[ix[lookup[b,tuple(sorted(p))]]] for p in pairs]);dpu=np.array([draws[:,ix[lookup[b,tuple(sorted(p))]]] for p in pairs]);pair_sum=float(pu.sum()-2*sum(U[ix[single[b,f]]] for f in S)+3*U[bix]);extra=float(U[j]-pu.sum()+sum(U[ix[single[b,f]]] for f in S)-U[bix]);dex=draws[:,j]-dpu.sum(0)+sum(draws[:,ix[single[b,f]]] for f in S)-draws[:,bix];triples.append(dict(bank=bank,task_id=t['id'],base=b,atoms=S,main_increment_sum=float(di.sum()),sum_pair_interactions=pair_sum,extra_triple=extra,additive_residual=float(U[j]-U[bix]-di.sum()),interval=np.percentile(dex,[2.5,97.5]).tolist(),identity_error=float((U[j]-U[bix]-di.sum())-(pair_sum+extra))));tripledraw.append(dex)
  if t['q']>=2:
   for f in S:
    context=tuple(g for g in S if g!=f);cix=ix[lookup[b,context]];six=ix[single[b,f]];dm=draws[:,j]-draws[:,cix];db=draws[:,six]-draws[:,bix];v=float(U[j]-U[cix]);v0=float(U[six]-U[bix]);lo,hi=np.percentile(dm,[2.5,97.5]);blo,bhi=np.percentile(db,[2.5,97.5]);forward=(blo>.05 and hi<-.05);reverse=(bhi<-.05 and lo>.05);prob=max(float(np.mean((db>.05)&(dm<-.05))),float(np.mean((db<-.05)&(dm>.05))));margins.append(dict(bank=bank,task_id=t['id'],base=b,atom=f,context=context,context_count=len(context),singleton_marginal=v0,contextual_marginal=v,change=v-v0,singleton_interval=[float(blo),float(bhi)],contextual_interval=[float(lo),float(hi)],joint_direction_probability=prob,interval_supported_candidate=bool((forward or reverse) and prob>=.975)));margindraw.append(dm);basedraw.append(db)
 pairdraw=np.array(pairdraw).T;pairlabels=np.array(pairlabels).T;tripledraw=np.array(tripledraw).T;margindraw=np.array(margindraw).T;basedraw=np.array(basedraw).T;summaries=[]
 for label in ['positive_positive','negative_negative','mixed','near_zero']:
  vals=[r['interaction'] for r in pairrows if r['valence']==label];drawmeans=[];counts=[]
  for d in range(len(draws)):
   mask=pairlabels[d]==label;counts.append(int(mask.sum()));drawmeans.append(float(pairdraw[d,mask].mean()) if mask.any() else np.nan)
  summaries.append(dict(bank=bank,valence=label,n=len(vals),mean=float(np.mean(vals)) if vals else None,interval=np.nanpercentile(drawmeans,[2.5,97.5]).tolist(),draw_membership_count_range=[min(counts),max(counts)],empirical_valence_reclassified_inside_each_draw=True))
 # Centered paired bootstrap IUT test for either reversal direction;finite MC resolution retained.
 for k,r in enumerate(margins):
  db=basedraw[:,k];dm=margindraw[:,k];v0=r['singleton_marginal'];v=r['contextual_marginal'];B=len(draws)
  def positive(x,hat):return 1. if hat<=.05 else (1+int(np.sum(x-hat>=hat-.05)))/(B+1)
  def negative(x,hat):return 1. if hat>=-.05 else (1+int(np.sum(x-hat<=hat+.05)))/(B+1)
  r['centered_bootstrap_p']=min(1.,2*min(max(positive(db,v0),negative(dm,v)),max(negative(db,v0),positive(dm,v))))
 q=bh([r['centered_bootstrap_p'] for r in margins])
 for r,a in zip(margins,q):r['BH_q']=float(a);r['FDR_supported_reversal']=bool(r['interval_supported_candidate'] and a<=.05)
 return dict(pairs=pairrows,triples=triples,marginals=margins,pair_summaries=summaries,extra_summary=dict(mean=float(np.mean([r['extra_triple'] for r in triples])),interval=np.percentile(tripledraw.mean(1),[2.5,97.5]).tolist()),context_summary=dict(eligible_marginals=len(margins),interval_supported_candidates=sum(r['interval_supported_candidate'] for r in margins),FDR_supported=sum(r['FDR_supported_reversal'] for r in margins),minimum_bidirectional_bootstrap_p=2/(len(draws)+1),limitation='Finite200/100draw tail resolution can prevent local BH discoveries;non-discovery is not evidence of no contextual contribution')),dict(pair=pairdraw,triple=tripledraw,marginal=margindraw,singleton=basedraw)

def main():
 data=D.load();DD=load(HERE/'study1/D_selected.json');U=np.array(DD['utilities']);draws=np.array([np.load(HERE/f'study1/graph_refits/draw{d:03}.npz')['D_utilities'] for d in range(200)]);new,mat=extract(data,U,draws,'revised');np.savez_compressed(HERE/'study1/CONTRAST_DRAW_MATRICES.npz',**mat);save(HERE/'results/REVISED_CONTEXT_INTERACTIONS.json.gz',new)
 oldpoint=np.array([t['archived_D'] for t in data['tasks']]);oldgraph=D.read(data['private']/'results/JOINT_GRAPH_BOOTSTRAP.json')['draws'];oldU=np.array([[r['D']['utilities'][n] for n in data['ids']] for r in oldgraph]);old,_=extract(data,oldpoint,oldU,'archived');save(HERE/'results/ARCHIVED_CONTEXT_INTERACTIONS.json.gz',old)
 # Regularization envelope is reported without redefining a success cutoff.
 sensitivities=[]
 for bank in ['original','selected']:
  for a in [.001,.01,.1,1]:
   fit=load(HERE/f'study1/D_measurement/{bank}/full_alpha{a}.json.gz');uu=np.array(fit['utilities']);rr,_=extract(data,uu,uu[None],bank+'_'+str(a));sensitivities.append(dict(bank=bank,alpha=a,pair_means=rr['pair_summaries'],extra_triple_mean=rr['extra_summary']['mean'],note='Point regularizer sensitivity;single draw does not supply an uncertainty interval'))
 save(HERE/'results/INTERACTION_REGULARIZATION_SENSITIVITY.json',sensitivities)
 anchors=data['B']['utilities'];identified,components=diagnostic_separation(data['ids'],data['DT'],anchors);incident={n:dict(rows=0,valid=0,saturated_rows=0,near_unanimous_rows=0,data_curvature=0.) for n in data['ids']};ix={n:i for i,n in enumerate(data['ids'])}
 from scipy.special import expit
 for r in data['DT']:
  p=float(expit(U[ix[r['i']]]-U[ix[r['j']]]))
  for n in [r['i'],r['j']]:
   z=incident[n];z['rows']+=1;z['valid']+=r['n'];z['saturated_rows']+=int(r['wins'] in [0,r['n']]);z['near_unanimous_rows']+=int(r['wins']/r['n']<=.05 or r['wins']/r['n']>=.95);z['data_curvature']+=r['n']*p*(1-p)
 for n in incident:incident[n].update(two_way_anchor_win_loss_reachability=identified[n],degree_info='Oriented observed comparisons;not independent utilities')
 save(HERE/'results/SATURATION_DIAGNOSTICS.json.gz',dict(nodes=incident,potentially_separated_free_nodes=sum(not identified[n] for n in data['ids'] if n not in anchors),strong_components=components,scope='Directed win/loss reachability given finite fixed position. Finite regularized MAP does not establish finite unpenalized utility MLE.'))
 save(HERE/'results/STRUCTURE_SUMMARY.json',dict(revised_pairs=new['pair_summaries'],archived_pairs=old['pair_summaries'],revised_extra=new['extra_summary'],archived_extra=old['extra_summary'],revised_context=new['context_summary'],archived_context=old['context_summary'],unique_pair_conditions=len(new['pairs']),unique_triple_conditions=len(new['triples']),original_source_graph_draws=100,revised_joint_graph_draws=200));print('COMPLETE',flush=True)
if __name__=='__main__':main()
