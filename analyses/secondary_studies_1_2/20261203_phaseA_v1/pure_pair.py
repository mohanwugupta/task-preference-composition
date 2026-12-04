"""A7 pure-pair contract;controlled pair bank is a separate nuisance-adjusted model."""
import numpy as np

def pure_features(rep,train_indices,family='pair_pure'):
 train=np.array(train_indices,int);raw=rep['pair'];scale=raw[train].std(0);scale[scale<1e-10]=1.;X=raw/scale;X[rep['known']]=0;offset=rep['base']+rep['s'];meta=dict(family='pair_pure',core_scale=scale.tolist(),core_mean=np.zeros(raw.shape[1]).tolist(),training_indices=train.tolist(),dimensions=raw.shape[1],numeric_controls=False,extra_triple_contract='Identically zero for every complete subset under matched base/realizations;no composition-only intercept or text/count nuisance',known_B_override='Automatic because pair indicators vanish for q<=1',source='pure_pair.py')
 return X,offset,meta,None,None
