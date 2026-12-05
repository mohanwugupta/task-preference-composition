"""Identical-case bank comparisons and complete response dispositions."""
from theory import *
from scipy.special import softmax

def information(d,old):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d
 models=['category','category_magnitude','category_voi','category_magnitude_voi','without_magnitude','combined'];splits=read(MAIN/'heldout_splits.json');scores=[];contr=[]
 for ri,r in enumerate(REG):
  X,layout=make_tensor(old[r]['point'][None],ms);yy=counts(rows,layout)[r];ids=np.array(layout['menu_ids']);rowix={(mid,tuple(o)):i for i,(mid,o) in enumerate(zip(layout['menu_ids'],layout['orders']))};qpair={m:np.zeros((2,3840,3)) for m in models}
  for fi,f in enumerate(splits):
   tr=np.isin(ids,f['train_menu_ids']);te=np.isin(ids,f['test_menu_ids'])
   assert not set(ids[tr])&set(ids[te]);assert tr.sum()+te.sum()==3840
   for m in models:
    cols=model_columns()[m];folder=HERE/f'original_information/{r}/fold{fi:02}/{m}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'FIT.json').exists():fit=read(folder/'FIT.json');z=np.load(folder/'PREDICTIONS.npz');q=z['q']
    else:
     fit=fit_guard(X[:,tr][:,:,:,cols],yy[tr]);q=predict_mixture(fit,X[:,te][:,:,:,cols]);save(str(folder.relative_to(HERE)/'FIT.json'),dict(fit,columns=cols,train_menu_ids=f['train_menu_ids'],test_menu_ids=f['test_menu_ids']));np.savez_compressed(folder/'PREDICTIONS.npz',q=q,row_indices=np.flatnonzero(te),counts=yy[te])
    new=np.load(BC/f'information/primary_point/{r}/fold{fi:02}/{m}/PREDICTIONS.npz')['q']
    for bank,qq in [('original',q),('revised_GLS',new)]:scores.append(dict(bank=bank,regime=r,fold=fi,scheme=f['scheme'],model=m,n=int(yy[te].sum()),logloss=float(-(yy[te]*np.log(np.maximum(qq,1e-15))).sum()/yy[te].sum())))
    if f['scheme']=='pair':qpair[m][0,te]=q;qpair[m][1,te]=new
  for m in models:
   loss=np.zeros((2,3840));nn=np.zeros(3840,int)
   for row in rows:
    if row['regime']!=r or row['arm']!='self' or row['acquisition'] not in ['1','2','3']:continue
    i=rowix[row['menu_id'],tuple(row['order'])];b=bi[row['draw_id']];j=int(row['acquisition'])-1;loss[:,b]-=np.log(np.maximum(qpair[m][:,i,j],1e-15));nn[b]+=1
   bd=W@(loss[1]-loss[0])/(W@nn);contr.append(dict(regime=r,scheme='pair',model=m,original_loss=float(loss[0].sum()/nn.sum()),revised_loss=float(loss[1].sum()/nn.sum()),difference=float((loss[1]-loss[0]).sum()/nn.sum()),response_interval=ci(bd),n=int(nn.sum()),scope='Point banks;paired heldout losses conditional on fits;no refit in this interval'))
  np.savez_compressed(HERE/f'BANK_OOF_{r}.npz',models=models,probabilities=np.stack([qpair[m] for m in models]),menu_ids=layout['menu_ids'],orders=layout['orders'])
  print('BANK_INFORMATION_'+r,flush=True)
 save('results/BANK_INFORMATION_FOLDS.json',scores);save('results/BANK_INFORMATION_PAIRED.json',contr)
 ag=[]
 for r,scheme,bank,m in itertools.product(REG,['pair','realization_bundle','activity_bundle'],['original','revised_GLS'],models):
  rr=[x for x in scores if (x['regime'],x['scheme'],x['bank'],x['model'])==(r,scheme,bank,m)];nn=sum(x['n'] for x in rr);ag.append(dict(regime=r,scheme=scheme,bank=bank,model=m,n=nn,logloss=sum(x['n']*x['logloss'] for x in rr)/nn))
 save('results/BANK_INFORMATION_BY_SCHEME.json',ag)

def probabilities(c,link,r,zero=False):
 if r=='forced':v=np.array(c[:2]);pos=link['position_forced']/2;lam=link['lambda_forced']
 else:v=np.array([c[0],c[1],link['decline']]);pos=link['position_optional'];lam=link['lambda_optional']
 q=softmax(lam*v+(0 if zero else pos)*np.linspace(1,-1,len(v)));return np.pad(q,(0,3-len(q)))

def choice(d,old,oldlink):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d
 models=['original','revised_GLS','revised_OLS','revised_GLS_zero_position'];links={'original':oldlink,'revised_GLS':read(BC/'calibration/LINK_SEPARATE.json'),'revised_OLS':read(BC/'calibration/LINK_SEPARATE.json'),'revised_GLS_zero_position':read(BC/'calibration/LINK_SEPARATE.json')}
 ols={r:dict(np.load(BC/f'predictions/OLS__transfer__measured__{"forced" if r=="forced" else "optional_separate"}.npz')) for r in REG}
 # Recorded response dispositions are joined to exact trial IDs; no guessing raw answers.
 dispositions=read(BC/'results/TRIAL_DISPOSITION_LEDGER.json.gz');dispositions=dispositions if isinstance(dispositions,list) else dispositions['rows'];disp={x['trial_id']:x for x in dispositions}
 led=[];B={};summary=[];strata={}
 for r,arm in itertools.product(REG,['self','random']):B[r,arm]=np.zeros((len(models),3840,5));strata[r,arm]={}
 for row in rows:
  r=row['regime'];arm=row['arm'];i=mi[row['menu_id']];b=bi[row['draw_id']];response=row['final_choice'];valid=response in ['A','B','DECLINE'];raw=disp[row['trial_id']];category=row['selected_category'];qdict={};diff=None;equal=None
  if category is not None:
   j=[c['category'] for c in ms[i]['categories']].index(category);a,bb=row['hidden'][category];a,bb=(bb,a) if row['swap'] else (a,bb);equal=a==bb
   cv={m:(old[r] if m=='original' else ols[r] if m=='revised_OLS' else banks[r])['conditional_point'][i,j,[a,bb]] for m in models};diff=float(cv['revised_GLS'][0]-cv['revised_GLS'][1]);qdict={m:probabilities(cv[m],links[m],r,m.endswith('zero_position')) for m in models}
  status='valid' if valid else 'missing' if category is None else 'indifferent' if raw.get('indifferent',False) else 'other_invalid'
  entry=dict(trial_id=row['trial_id'],menu_id=row['menu_id'],draw_id=row['draw_id'],regime=r,arm=arm,category=category,order=row['order'],swap=row['swap'],response=response,status=status,equal_codes=equal,utility_difference=diff,probabilities={m:q.tolist() for m,q in qdict.items()})
  led.append(entry)
  labels=[('all','all'),('category',str(category)),('equal_codes',str(equal)),('order','|'.join(row['order']))]
  for threshold in [1e-9,.01,.05]:labels.append(('tie_'+str(threshold),'unknown' if diff is None else str(abs(diff)<=threshold)))
  for group,label in labels:
   st=strata[r,arm].setdefault((group,label),dict(planned=0,valid=0,indifferent=0,other_invalid=0,missing=0,A=0,B=0,DECLINE=0));st['planned']+=1;st[status]+=1
   if valid:st[response]+=1
  for k,m in enumerate(models):
   B[r,arm][k,b,0]+=1
   if valid:
    assert m in qdict;kk=['A','B','DECLINE'].index(response);q=qdict[m];ac,split=accuracy(q,kk);B[r,arm][k,b,1:]+=np.array([1,-np.log(max(q[kk],1e-15)),ac,split])
 for (r,arm),v in B.items():
  for k,m in enumerate(models):
   tot=v[k].sum(0);bs=W@v[k];valid=tot[1];qs=[x['probabilities'][m] for x in led if x['regime']==r and x['arm']==arm and x['status']=='valid'];ys=[['A','B','DECLINE'].index(x['response']) for x in led if x['regime']==r and x['arm']==arm and x['status']=='valid'];q=np.array(qs);brier=float(np.mean((q*q).sum(1)-2*q[np.arange(len(ys)),ys]+1));low=tot[3]/tot[0];high=(tot[3]+tot[0]-tot[1])/tot[0]
   summary.append(dict(regime=r,arm=arm,bank=m,planned=int(tot[0]),valid=int(valid),logloss=float(tot[2]/valid),logloss_response_interval=ci(bs[:,2]/bs[:,1]),brier=brier,first_max_accuracy=float(tot[3]/valid),accuracy_response_interval=ci(bs[:,3]/bs[:,1]),split_tie_accuracy=float(tot[4]/valid),planned_accuracy_bounds=[float(low),float(high)]))
  delta=v[1,:,2]-v[0,:,2];nn=v[0,:,1];bt=W@delta/(W@nn);summary.append(dict(regime=r,arm=arm,comparison='revised_GLS_minus_original_point_loss',n=int(nn.sum()),difference=float(delta.sum()/nn.sum()),response_interval=ci(bt)))
 save('results/FINAL_CHOICE_ALL_ARMS.json',summary);save('results/FINAL_RESPONSE_STRATA.json',[dict(regime=r,arm=a,group=g,label=l,**st) for (r,a),ss in strata.items() for (g,l),st in ss.items()])
 with gzip.open(HERE/'results/FINAL_RESPONSE_PREDICTION_LEDGER.jsonl.gz','wt') as f:
  for x in led:f.write(json.dumps(x)+'\n')
 np.savez_compressed(HERE/'FINAL_CHOICE_BLOCK_SCORES.npz',models=models,**{r+'_'+a:v for (r,a),v in B.items()})
 print('CHOICES_COMPLETE',flush=True)

if __name__=='__main__':
 d=load();old,link=original_bank(d[0]);choice(d,old,link);information(d,old)
