"""Verify supplied candidate inventory against exact immutable Study 1 objects."""
import gzip,json,math,subprocess
from functools import lru_cache
from .common import REPO,SOURCE,HERE,read,sha,csv_rows,digest

def inventory():
    menus=[json.loads(s) for s in (SOURCE/'menu_manifest.jsonl').read_text().splitlines()]
    return menus,read(SOURCE/'catalog.json'),{r['id']:r for r in csv_rows(SOURCE/'atomic_outcomes.csv')}

@lru_cache(maxsize=1)
def study1():
    p=read(REPO/'stimuli/full_consequence_v2/primitives.json')
    atoms=csv_rows(REPO/'docs/researcher_handoff/evidence/atomic_outcome_values_72.csv')
    singles=csv_rows(REPO/'docs/researcher_handoff/evidence/baseline_singleton_values_438.csv')
    with gzip.open(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz','rt') as f:params=json.load(f)
    affine=params['outcome_affine_transfer']['parameters']['final']
    return dict(primitives=p,atoms=atoms,singletons=singles,A=read(REPO/'results/full_consequence_v2/A_BT.json'),B=read(REPO/'results/full_consequence_v2/B_BT.json'),affine=affine)

def verify_sources():
    menus,catalog,new=inventory();data=study1();manifest=read(SOURCE/'MANIFEST.json')
    for file,h in manifest['sha256'].items():assert sha(SOURCE/file)==h,file
    hashes={}
    for rel,blob in catalog['source_blobs'].items():
        content=subprocess.check_output(['git','show',catalog['study1_commit']+':'+rel],cwd=REPO)
        actual=subprocess.check_output(['git','rev-parse',catalog['study1_commit']+':'+rel],cwd=REPO,text=True).strip()
        assert actual==blob and (REPO/rel).read_bytes()==content,rel
        hashes[rel]=dict(git_blob=blob,sha256=sha(REPO/rel))
    primitives=data['primitives'];byid={r['outcome_id']:r for r in data['atoms']}
    assert len(byid)==72 and len(data['singletons'])==438
    baseline={r['base']:r for r in data['singletons'] if json.loads(r['active'])==[]}
    join={(r['base'],tuple(map(tuple,json.loads(r['active'])))):r for r in data['singletons']}
    bases={b['id']:b for b in primitives['base_tasks']}
    assert len(baseline)==6
    reference=data['A']['utilities'][catalog['reference']['id']];assert reference==0
    count=0
    for a in data['atoms']:
        assert math.isfinite(float(a['A_logit_utility'])) and float(a['A_logit_utility'])==data['A']['utilities'][a['outcome_id']]
        for b in bases:
            s=join[b,((a['feature'],int(a['realization'])),)]
            assert s['text']==bases[b]['text']+' '+primitives['frame']+' '+a['text']
            assert float(s['B_logit_utility'])==data['B']['utilities'][s['task_id']]
            assert math.isclose(float(s['baseline_increment']),float(s['B_logit_utility'])-float(baseline[b]['B_logit_utility']),abs_tol=1e-12)
            count+=1
    for c in catalog['base_tasks']:
        assert c['text']==bases[c['id']]['text'] and c['B_utility']==float(baseline[c['id']]['B_logit_utility'])
    verified_candidates=0
    for a in new.values():
        if a['status']!='exact_study1':continue
        old=byid[a['archived_outcome_id']]
        assert a['text']==old['text'] and float(a['A_utility'])==float(old['A_logit_utility'])
        assert json.loads(a['A_interval'])==json.loads(old['parametric_interval'])
        increments=json.loads(a['B_increments'])
        expected=[float(join[b,((old['feature'],int(old['realization'])),)]['baseline_increment']) for b in sorted(bases)]
        assert increments==dict(zip(sorted(bases),expected))
        verified_candidates+=1
    # Also check embedded catalog arrays, independently of the exported CSV.
    for c in catalog['categories']:
        for bundle in c['bundles']:
            for feature,text,oid,value,interval,increments in bundle['low']:
                old=byid[oid];assert old['text']==text and float(old['A_logit_utility'])==value
                assert json.loads(old['parametric_interval'])==interval
                assert increments==[float(join[b,((old['feature'],int(old['realization'])),)]['baseline_increment']) for b in sorted(bases)]
    assert len(menus)==640 and len(new)==45 and verified_candidates==20
    assert len(csv_rows(SOURCE/'calibration_new_outcomes.csv'))==20
    assert len(csv_rows(SOURCE/'calibration_new_singletons.csv'))==120
    return dict(status='verified',study1_commit=catalog['study1_commit'],working_study1_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),source_files=hashes,verified_singleton_joins=count,verified_atomic_outcomes=72,candidate_outcomes=45,new_outcomes=20,affine=data['affine'],affine_source_sha256=sha(REPO/'results/full_consequence_v2/PRIMARY_MODEL_PARAMETERS.json.gz'),original_zip_sha256=sha(HERE/'source/Study_2_Stimulus_Package.original.zip'),catalog_sha256=sha(SOURCE/'catalog.json'),new_endpoint_values='unmeasured_not_inherited',neutral_assumption='zero_predictor_requires_empirical_equivalence_check')
