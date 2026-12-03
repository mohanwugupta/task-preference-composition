"""Complete machine-readable model inventory and pinned function citations."""
import ast,csv,json,hashlib
from pathlib import Path
from functools import lru_cache
from audit_study1 import HERE,REPO,read,rows,gz
S1='e895121d54608ffc150a8273adacf8b06e967e5b';S2='a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e'
PREFIX='experiments/task_preferences/consequence_composition/'

@lru_cache(None)
def cite(path,function,study=1):
 tree=ast.parse((REPO/path).read_text());n=next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name==function)
 commit=S1 if study==1 else S2
 return f'https://github.com/mohanwugupta/task-preference-composition/blob/{commit}/{path}#L{n.lineno}-L{n.end_lineno}'

def export_csv(path,records):
 keys=list(dict.fromkeys(k for r in records for k in r))
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for r in records:w.writerow({k:json.dumps(r.get(k),sort_keys=True,separators=(',',':')) if isinstance(r.get(k),(list,dict,tuple)) else r.get(k) for k in keys})

def family(name):
 if name in ['additive','normalized_half','incremental_mean']:return 'singleton composition',{'additive':'S1.ADD','normalized_half':'S1.WEAK','incremental_mean':'S1.MEAN'}[name]
 if name in ['training_mean','composition_training_mean','chance']:return 'constant/null','S1.NULL'
 if name.startswith('outcome_affine'):return 'standalone outcome transfer','S1.TRANSFER'
 if name in ['length_only','consequence_count_only','controlled_indicators']:return 'experimental/numeric indicators','S1.RIDGE'
 if name.startswith('lexical_'):return 'lexical readout','S1.RIDGE'
 if name.startswith('static_'):return 'static MPNet input readout','S1.RIDGE'
 if name.startswith('contextual_'):return 'contextual token readout','S1.RIDGE'
 if name=='whole_task_kernel':return 'whole-task bounded similarity','S1.KERNEL'
 if name=='whole_task_nearest_neighbor':return 'whole-task nearest neighbor','S1.NN'
 if name=='whole_task':return 'whole-task embedding ridge','S1.RIDGE'
 if name.endswith('_feature_PCA'):return 'generated proposition PCA readout','S1.PCA'
 return 'generated proposition pooled readout','S1.RIDGE'

def run():
 params=gz(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz');models=read(REPO/'results/full_consequence_v2/PUBLIC_PREDICTION_MANIFEST.json')['models'];dims=read(HERE/'evidence/study1/representation_dimensions_and_kernel_bounds.json');records=[]
 for name in models+['chance']:
  fam,eq=family(name);p=params.get(name,{}).get('parameters',{});sources=[]
  if name=='chance':sources=[cite(PREFIX+'live_v2/scoring.py','run')]
  elif eq in ['S1.ADD','S1.WEAK','S1.MEAN','S1.NULL']:sources=[cite(PREFIX+'composition.py','controlled_predictions'),cite(PREFIX+'live_v2/predictions.py','run')]
  elif eq=='S1.TRANSFER':sources=[cite(PREFIX+'live_v2/predictions.py','outcome_transfer'),cite(PREFIX+'live_v2/predictions.py','transfer_fit')]
  else:sources=[cite(PREFIX+'models.py','primary_bank'),cite(PREFIX+'models.py','fit_kernel' if eq=='S1.KERNEL' else 'fit_matrix')]
  records.append(dict(study=1,role='primary',variant=name,family=fam,equation_id=eq,dimension=dims.get(name,{}).get('dimensions',0),source=' | '.join(sources),input='None; uniform probability' if name=='chance' else 'B438 independent baseline/singleton utilities; named representation or measured A outcomes',parameters='results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz#/'+name if name in params else 'Controlled rule; B_BT.json and composition.py',hyperparameters={k:p.get('ridge',p)[k] for k in ['alpha','k','bandwidth'] if k in p.get('ridge',p)},training_units='None; fixed uniform comparator' if name=='chance' else '438 known task nodes only; no D labels',evaluation_units='3726 unseen composed task nodes represented in reserved D edges;74511 valid responses/7452 oriented rows',known_node_policy='No task utility or position model;P=.5' if name=='chance' else 'All tasks predicted constant; position-only null' if name=='training_mean' else 'A-transfer also predicts known B nodes' if name.endswith('_all_nodes') else 'Measured B utilities for known nodes',choice_link='Fixed probability .5' if name=='chance' else 'sigmoid(u_i-u_j+beta_B*z); beta_B fixed from B',selection='Grouped B-only MAE selection' if name not in ['additive','normalized_half','incremental_mean','training_mean','chance','composition_training_mean'] else 'Fixed rule',fidelity='Faithful narrow bounded smoother; not all similarity theories' if eq in ['S1.KERNEL','S1.NN'] else 'Context-sensitive representation with stable global linear readout; no explicit constituent-value modulation' if 'readout' in fam else 'Operationalized predictive account; no internal-mechanism identification'))
 private=Path(read(HERE/'EXTERNAL_SOURCE_MANIFEST.json')['private_scientific_root'])
 for row in rows(REPO/'docs/researcher_handoff/evidence/secondary_reserved_scores.csv'):
  folder=private/'secondary'/row['fold'];par=read(folder/(row['model']+'_parameters.json'));split=read(folder/'SPLIT.json')
  records.append(dict(study=1,role='secondary_existing_replay',variant=row['fold']+'::'+row['model'],family='factorial pair/triple contrast regression' if row['model']=='factorial' else '64-feature random Fourier semantic logistic contrast',equation_id='S1.SECONDARY',dimension=len(par['coefficients'])-1,source=cite(PREFIX+'live_v2/secondary_models.py','nested_model')+' | '+cite(PREFIX+'live_v2/secondary_models.py','transform')+' | '+cite(PREFIX+'live_v2/secondary_models.py','fit_pairwise'),input='Named factorial indicators or frozen variable24 grounded mean embeddings',parameters=str(folder/(row['model']+'_parameters.json')),hyperparameters=dict(alpha=par['alpha'],transform=par['transform']['kind']),training_units=f"{len(split['train'])} whitelisted nodes; observed D_train counts with both endpoints allowed; no global D targets",evaluation_units=split['scope']+'; reserved valid responses='+row['valid_responses'],known_node_policy='No measured-node override; direct coefficient predictions; no test gauge alignment',choice_link='sigmoid((x_i-x_j)^T w+beta*z); beta estimated jointly',selection='3 grouped inner folds;alpha in[.1,1,10]; all transforms train-only',fidelity='Statistical whole-utility context proxy, not a constituent-specific contextual valuation mechanism'))
 # Already reported measurement robustness variants; no new estimation.
 for row in rows(REPO/'docs/researcher_handoff/evidence/measurement_robustness.csv'):
  records.append(dict(study=1,role='measurement_robustness',variant=row['model'],family='BT measurement sensitivity' if row['model']!='original_Thurstonian' else 'Original normalized heteroskedastic Gaussian',equation_id='S1.BT' if row['model']!='original_Thurstonian' else 'S1.THURSTONIAN',dimension=4164,source=cite(PREFIX+'live_v2/secondary_models.py','run')+' | '+cite(PREFIX+'live_v2/secondary_models.py','sparse_thurstonian'),input='Observed B/D training comparisons according to named sensitivity; no reserved labels',parameters=str(private/'secondary'),hyperparameters=dict(BT_alpha=.01,source_Gaussian_epochs=1000),training_units='See measurement sensitivity card: conditional-D, no-position, D-only, joint-B+D or original Gaussian',evaluation_units='Seen-node reserved D comparisons;74511 valid responses',known_node_policy='Conditional-D fixes438 B anchors; other sensitivities explicitly differ',choice_link='Logistic with orientation bias or Gaussian probit without position',selection='Fixed descriptive sensitivity; no new model selection',fidelity='Estimator robustness changes weighting, scale and/or anchoring; not a pure link-function-only test'))
 # Actual1680 information fit variants, with exact retained column subsets.
 columns=read(REPO/'artifacts/information_seeking/main_20261202_v1/INFORMATION_MODELS.json')['columns'];info=rows(REPO/'artifacts/information_seeking/main_20261202_v1/analysis/information_heldout_scores.csv')
 for row in info:
  folder='artifacts/information_seeking/main_20261202_v1/analysis/information_fits_and_predictions/';prefix=row['setting']+'__'+row['regime']+'__'+row['scheme']+'_'+row['held_group']+'__'+row['model'];fit=read(REPO/(folder+prefix+'_fit.json'))
  records.append(dict(study=2,role='information_saved_fit',variant=prefix,family=row['model'],equation_id='S2.MIXTURE' if row['setting']=='primary_mixture' else 'S2.POINT',dimension=len(columns[row['model']]),source=cite('experiments/information_seeking/main_live/policy.py','fit_mixture',2)+' | '+cite('experiments/information_seeking/main_live/analysis.py','run',2),input=columns[row['model']],parameters=folder+prefix+'_fit.json',hyperparameters=dict(alpha=1,draws=fit.get('utility_draws',0),setting=row['setting']),training_units='Only declared train_menu_ids; grouped menu replicas/orders retained; train-only means/scales',evaluation_units=row['scheme']+' holdout '+row['held_group']+'; n='+row['heldout_responses'],known_node_policy='No outcome utility or choice-link refit; main data estimate information-policy coefficients only',choice_link='Average of per-draw softmax; uniform fixed1/3 if no columns',selection='Frozen coefficient objective/alpha1/L-BFGS settings; no main-driven hyperparameter or model retuning',fidelity='Predictive relevance conditional on utility bank; not unique internal mechanism'))
 # Every final-choice score variant/arm; parameters remain independent of main responses.
 for row in rows(REPO/'artifacts/information_seeking/main_20261202_v1/analysis/frozen_final_choice_scores.csv'):
  name='::'.join(row[k] for k in ['variant','model','neutral','choice_link','regime','arm']);records.append(dict(study=2,role='final_choice_frozen',variant=name,family=row['model'],equation_id='S2.FINAL',dimension=2 if row['regime']=='forced' else 3,source=cite('experiments/information_seeking/models.py','final_probabilities',2)+' | '+cite('experiments/information_seeking/main_live/final_choices.py','score',2),input='Conditional expected utilities after actual revealed states; integrate all unrevealed states;neutral='+row['neutral'],parameters='artifacts/information_seeking/main_20261202_v1/INDEPENDENT_CHOICE_LINKS.json; frozen point/posterior banks under round2_20261202_v1',hyperparameters=dict(link=row['choice_link'],uncertainty=row['variant']),training_units='Independent calibration only; source A/B and decline/link observations',evaluation_units=row['regime']+'/'+row['arm']+' valid final responses='+row['n'],known_node_policy='No main utility, lambda, position or decline refit',choice_link='Binary sigmoid or three-way softmax, fixed physical-position trend;400-draw mean if uncertainty variant',selection='No selection on main responses; all variants retained',fidelity='Conditional-on-valid final task-choice prediction; fixed tie-position transport is a limitation'))
 export_csv(HERE/'MODEL_REGISTRY.csv',records)
 return dict(total_variants=len(records),study1_primary=40,study1_secondary=192,study2_information=1680,study2_final=208)

if __name__=='__main__':print(json.dumps(run()))
