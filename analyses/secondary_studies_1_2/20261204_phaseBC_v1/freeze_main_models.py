"""Freeze analysis inputs/specifications before new main relationships are inspected."""
from context import *
from policy import model_columns
from run_information import SETTINGS
from predictions import Bank,predictors
import numpy as np

def run():
 assert (HERE/'PREDICTION_BANK_SEAL.json').exists();assert not (HERE/'MAIN_MODEL_FREEZE.json').exists()
 # Independent standalone magnitudes: activity value has its own task-scale control.
 ms=menus();values={};points=Bank();draws=Bank(True)
 for name,bank in [('point',points),('draws',draws)]:
  z=[]
  for m in ms:
   c=bank.standalone(m);p=np.array([[1/3]*3 if cat['category']=='activity' else np.array(cat['percent'])/100 for cat in m['categories']]);x=predictors(dict(conditional=c,prior=np.zeros(bank.count),voi=np.zeros((bank.count,3))),p);mag=x['magnitude'];act=x['activity_magnitude'];mag[:,0]=0;z.append(np.stack([mag,act],-1))
  values[name]=np.stack(z,1)
 np.savez_compressed(HERE/'predictions/STANDALONE_MAGNITUDES.npz',**values)
 save(HERE/'MAIN_MODEL_FREEZE.json',dict(status='frozen_before_new_main_analysis',parent_plan_sha256=sha(PLAN/'ANALYSIS_PLAN.md'),prediction_bank_seal_sha256=sha(HERE/'PREDICTION_BANK_SEAL.json'),standalone_bank_sha256=sha(HERE/'predictions/STANDALONE_MAGNITUDES.npz'),model_columns=model_columns(),settings=SETTINGS,outer_splits_sha256=sha(MAIN/'heldout_splits.json'),fit_draw_ids=np.linspace(0,399,32).astype(int).tolist(),prediction_sensitivity_draw_ids=np.linspace(0,399,128).astype(int).tolist(),information_alpha=1.,standalone_model='Category+standalone consequence magnitude+separate task-scale activity magnitude;no uncalibrated shared coefficient',primary_contrasts=[['without_magnitude','combined'],['without_voi','combined'],['category_voi','category_behavior'],['category_magnitude_voi','magnitude_likelihood']],block_inference=dict(replicates=1000,refits=100,draw_unit='3840linked hidden-draw blocks;24trials kept together',family_sensitivity='20pair-by-consequence bundle families',scope='Conditional fitted model estimates;source uncertainty integrated through frozen draws'),final_choice_models='Frozen plan section9;one-dimensional bounded alternatives and same14outer groups;no utility refit from main',code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},main_responses_opened=False,new_API_calls=0))
 print('MAIN_MODELS_FROZEN',flush=True)
if __name__=='__main__':run()
