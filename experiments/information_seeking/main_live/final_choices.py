"""Score frozen legal final-choice branches; never condition on unrevealed hidden states."""
from collections import defaultdict
import gzip,json
import numpy as np
from ..common import REPO,read,csv_write,freeze,sha
from ..sources import inventory,study1
from ..models import final_probabilities

CAL=REPO/'artifacts/information_seeking/round2_20261202_v1'

def score(root,rows):
    menus={m['menu_id']:m for m in inventory()[0]};observed=defaultdict(lambda:np.zeros(3,int));expected=defaultdict(int)
    for r in rows:
        if r['final_choice'] not in ['A','B','DECLINE']:continue
        names=[c['category'] for c in menus[r['menu_id']]['categories']];cat=r['selected_category'];j=names.index(cat);states=r['hidden'][cat];states=states[::-1] if r['swap'] else states;a,b=states;key=(r['regime'],r['arm'],r['menu_id'],j,a,b);observed[key][['A','B','DECLINE'].index(r['final_choice'])]+=1;expected[r['regime'],r['arm']]+=1
    scores=defaultdict(lambda:np.zeros(4))
    def update(variant,model,neutral,link,regime,mid,j,a,b,q):
        q=np.asarray(q,float)
        for arm in ['self','random']:
            y=observed.get((regime,arm,mid,j,a,b))
            if y is None:continue
            y=y[:len(q)];n=y.sum();key=(variant,model,neutral,link,regime,arm);s=scores[key];s[0]+=n;s[1]-=float(y@np.log(np.maximum(q,1e-12)));s[2]+=float(n*(q@q)-2*(y@q)+n);s[3]+=y[int(np.argmax(q))]
    with gzip.open(CAL/'results/final_choice_predictions.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line);j=[c['category'] for c in menus[r['menu_id']]['categories']].index(r['revealed_category'])
            for case in r['cases']:update('point',r['model'],r['neutral'],r['choice_link'],r['regime'],r['menu_id'],j,case['A_state'],case['B_state'],case['probabilities'])
    with gzip.open(CAL/'link_uncertainty/final_choice_uncertainty.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)
            for case in r['cases']:update(r['scope']+'_utility_link_uncertainty',r['model'],r['neutral'],r['link'],r['regime'],r['menu_id'],case['category_index'],case['A_state'],case['B_state'],case['probability_mean'])
    with gzip.open(CAL/'predictions/menu_predictions.json.gz','rt') as stream:point=json.load(stream)
    unit={'lambda_forced':1.,'position_forced':study1()['B']['position']}
    for mid,data in point.items():
        for model in ['transfer','singleton','weakened','mean']:
            for neutral in ['measured','zero']:
                means=data[neutral+'__'+model+'__forced']['conditional_expected_utilities']
                for j in range(3):
                    for a in range(3):
                        for b in range(3):update('archived_unit_B_forced_benchmark',model,neutral,'unit','forced',mid,j,a,b,final_probabilities(means[j][a],means[j][b],'forced',unit))
    table=[]
    for key,s in scores.items():
        variant,model,neutral,link,regime,arm=key;assert s[0]==expected[regime,arm],(key,s[0],expected[regime,arm]);table.append(dict(variant=variant,model=model,neutral=neutral,choice_link=link,regime=regime,arm=arm,n=int(s[0]),logloss=float(s[1]/s[0]),multiclass_Brier=float(s[2]/s[0]),accuracy=float(s[3]/s[0])))
    csv_write(root/'analysis/frozen_final_choice_scores.csv',table)
    freeze(root/'analysis/FINAL_CHOICE_SCORING_SCOPE.json',dict(frozen_prediction_banks={str(p.relative_to(REPO)):sha(p) for p in [CAL/'results/final_choice_predictions.jsonl.gz',CAL/'link_uncertainty/final_choice_uncertainty.jsonl.gz',CAL/'predictions/menu_predictions.json.gz']},all_valid_final_responses_scored=True,no_unrevealed_state_used=True,no_utility_or_link_refit=True,arms_separate=True,random_arm_intention_to_treat=True,self_selected_reveal_comparisons_not_causal=True,full_native_missingness_preserved=True))
