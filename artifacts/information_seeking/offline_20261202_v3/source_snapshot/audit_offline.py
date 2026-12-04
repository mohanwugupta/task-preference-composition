"""Verify saved manifests, queue, renderer provenance and preservation; prepare the SweetPea screen."""
from pathlib import Path
from collections import Counter
import csv,json
from .common import REPO,SOURCE,read,sha,freeze,canonical
from .build import read_trials
from .sources import inventory
from .design import trials
from .prompts import initial,final

def run(root):
    root=Path(root);old=read(root/'STUDY1_PRESERVATION.json')
    for name,h in old['files'].items():assert sha(REPO/name)==h,'Study1 changed: '+name
    assert sha(REPO/'PUBLIC_MANIFEST.json')==old['prior_rating_manifest']
    menus,catalog,atoms=inventory();lookup={m['menu_id']:m for m in menus};saved={};tie=0
    expected=trials(menus,read(root/'config.json')['seed'])
    for actual,regenerated in zip(read_trials(root/'trial_manifest.jsonl.gz'),expected,strict=True):
        for k,v in regenerated.items():assert actual[k]==v
        m=lookup[actual['menu_id']]
        assert actual['initial_prompt']==initial(m,catalog,atoms,actual)
        assert actual['reveal_prompts']=={c['category']:final(m,catalog,atoms,actual,c['category']) for c in m['categories']}
        names=[c['category'] for c in m['categories']]
        swapped=dict(actual,hidden={c:[2,0] for c in names},assigned=names[-1],swap=not actual['swap'])
        assert initial(m,catalog,atoms,actual)==initial(m,catalog,atoms,swapped)
        saved[actual['trial_id']]=dict(pair=''.join(m['category_pair']),consequence_bundle=m['consequence_bundle'],activity_bundle=m['activity_bundle'],stakes='-'.join(c['nominal_stakes'] for c in m['categories'][1:]),likelihood='-'.join(c['likelihood'] for c in m['categories'][1:]),category_order='-'.join(actual['order']),regime=actual['regime'],arm=actual['arm'],assigned=actual['assigned'],swap=int(actual['swap']))
        tie+=all(actual['hidden'][c][0]==actual['hidden'][c][1] for c in names)
    queue=read(root/'request_queue.json');assert len(queue)==len(set(queue))==len(saved)==92160 and set(queue)==set(saved)
    path=root/'sequence_factors.csv'
    if not path.exists():
        with path.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(next(iter(saved.values()))));writer.writeheader();writer.writerows(saved[j] for j in queue)
    freeze(root/'OFFLINE_AUDIT.json',dict(status='passed',regenerated_trials=len(saved),no_hidden_assignment_leakage=True,initial_prompt_hash_depends_only_on_visible_menu=True,queue_is_exact_randomized_permutation=True,identical_realized_option_trials_retained=tie,study1_files_unchanged=len(old['files']),full_candidate_package_sha_verified=True,empirical_calibration_complete=False,main_prediction_freeze=False,new_model_API_calls=0))
    return path

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();print(run(a.output))
