"""Original-map-method sensitivity isolates GLS weighting from B measurement changes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np
import data as D
import measurement as M
from run_measurement import save,load
HERE=D.HERE

def main():
 data=D.load();A=np.array([data['A'][f] for f in data['atoms']]);B=load(HERE/'study1/B_selected.json');u=dict(zip(B['nodes'],B['utilities']));delta=np.array([[u[data['single'][b,f]]-u[data['baseline'][b]] for f in data['atoms']] for b in data['bases']]);X=np.column_stack([np.ones(delta.size),np.tile(A,len(data['bases']))]);coef=np.linalg.lstsq(X,delta.ravel(),rcond=None)[0];inc={(b,f):float(coef[0]+coef[1]*data['A'][f]) for b in data['bases'] for f in data['atoms']};pred=D.predictions(data,B,inc);q=D.probabilities(data,pred,B['base_position'],data['DH']);score=M.metrics(data['DH'],q);scores={r['model']:r['logloss'] for r in D.read(HERE/'results/R1_SCORES.json')};G=scores['archived_addition']-scores['archived_transfer'];out=dict(status='Method-matched OLS sensitivity;not an additional selected primary winner',coefficients=coef.tolist(),**score,matched_gap_fraction_closed=1-(scores['revised_addition']-score['logloss'])/G,scope='Same original OLS map formula after independently selected B revision. Primary planned GLS transfer and its gap ratio remain separately reported. No D used in either map fit.',predictions=pred)
 boot=[]
 for d in range(200):
  z=np.load(HERE/f'study1/graph_refits/draw{d:03}.npz');r=load(HERE/f'study1/graph_refits/draw{d:03}.json.gz');b=dict(zip(r['B']['nodes'],z['B_utilities']));a=dict(zip(r['A']['nodes'],z['A_utilities']));av=np.array([a[data['atomids'][f]] for f in data['atoms']]);dv=np.array([[b[data['single'][bb,f]]-b[data['baseline'][bb]] for f in data['atoms']] for bb in data['bases']]);coef_=np.linalg.lstsq(np.column_stack([np.ones(dv.size),np.tile(av,6)]),dv.ravel(),rcond=None)[0];ii={(bb,f):float(coef_[0]+coef_[1]*a[data['atomids'][f]]) for bb in data['bases'] for f in data['atoms']};pp=D.predictions(data,r['B'],ii);qq=D.probabilities(data,pp,r['B']['base_position'],data['DH']);boot.append(dict(draw=d,coefficients=coef_.tolist(),score=M.metrics(data['DH'],qq)))
 out['graph_measurement_percentiles_logloss']=np.percentile([r['score']['logloss'] for r in boot],[2.5,97.5]).tolist();out['graph_refits']=boot;save(HERE/'results/ORIGINAL_OLS_MAP_SENSITIVITY.json',out);print(json.dumps({k:out[k] for k in ['coefficients','logloss','matched_gap_fraction_closed']}),flush=True)
if __name__=='__main__':main()
