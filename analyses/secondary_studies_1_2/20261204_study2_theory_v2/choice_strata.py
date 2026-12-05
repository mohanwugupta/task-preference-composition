from theory import *
def run():
 with gzip.open(HERE/'results/FINAL_RESPONSE_PREDICTION_LEDGER.jsonl.gz','rt') as f:ledger=list(map(json.loads,f))
 with gzip.open(MAIN/'analysis/trial_outcomes_92160.jsonl.gz','rt') as f:raw={r['trial_id']:r for r in map(json.loads,f)}
 z=np.load(HERE/'BLOCK_RESAMPLES.npz');bi={b:i for i,b in enumerate(z['block_ids'].tolist())};W=z['weights'];ms=menus();mi={m['menu_id']:i for i,m in enumerate(ms)};inp=read(BC/'choices/GROUPED_INPUTS.json');keys=[tuple(k) for k in inp['keys']];ki={k:i for i,k in enumerate(keys)};models=['original','revised_GLS','revised_OLS','EU_train_position','tie_sensitive'];Q={m:np.zeros((len(keys),3)) for m in models[-2:]}
 for r,a in itertools.product(REG,['self','random']):
  for fi,f in enumerate(read(MAIN/'heldout_splits.json')):
   if f['scheme']!='pair':continue
   q=np.load(BC/f'choices/{r}/{a}/fold{fi:02}/PREDICTIONS.npz')
   for m in Q:Q[m][q['row_indices']]=q[m]
 records=[]
 for r,a in itertools.product(REG,['self','random']):
  # Each stratum retained; missing/invalid never assigned a response.
  labels=['all','equal_codes','unequal_codes','numeric_tie_1e-9','non_tie_1e-9','numeric_tie_.01','numeric_tie_.05','activity','consequence'];array=np.zeros((3840,len(labels),2+len(models)*3))
  for x in ledger:
   if (x['regime'],x['arm'])!=(r,a):continue
   b=bi[x['draw_id']];diff=x['utility_difference'];ss=['all'];cat=x['category']
   if cat is not None:
    ss+=['equal_codes' if x['equal_codes'] else 'unequal_codes','numeric_tie_1e-9' if abs(diff)<=1e-9 else 'non_tie_1e-9','activity' if cat=='activity' else 'consequence']
    if abs(diff)<=.01:ss+=['numeric_tie_.01']
    if abs(diff)<=.05:ss+=['numeric_tie_.05']
   ix=[labels.index(s) for s in ss];array[b,ix,0]+=1
   if x['status']!='valid':continue
   array[b,ix,1]+=1;row=raw[x['trial_id']];j=[c['category'] for c in ms[mi[x['menu_id']]]['categories']].index(cat);aa,bb=row['hidden'][cat];aa,bb=(bb,aa) if row['swap'] else (aa,bb);key=(r,a,mi[x['menu_id']],j,aa,bb);kk=['A','B','DECLINE'].index(x['response'])
   for k,m in enumerate(models):
    q=Q[m][ki[key]] if m in Q else np.array(x['probabilities'][m]);ac,split=accuracy(q,kk);array[b,ix,2+3*k:5+3*k]+=np.array([-np.log(max(q[kk],1e-15)),ac,split])
  point=array.sum(0);bt=(W@array.reshape(3840,-1)).reshape(1000,len(labels),-1)
  for i,label in enumerate(labels):
   for k,m in enumerate(models):
    planned,valid=point[i,:2];loss,acc,split=point[i,2+3*k:5+3*k];bn=bt[:,i,1]
    records.append(dict(regime=r,arm=a,stratum=label,model=m,planned=int(planned),valid=int(valid),unscorable=int(planned-valid),logloss=float(loss/valid),response_interval=ci(bt[:,i,2+3*k]/bn),accuracy=float(acc/valid),split_tie_accuracy=float(split/valid),planned_accuracy_bounds=[float(acc/planned),float((acc+planned-valid)/planned)]))
 save('results/FINAL_CHOICE_STRATIFIED_SCORES.json',records);print('CHOICE_STRATA_COMPLETE',flush=True)
if __name__=='__main__':run()
