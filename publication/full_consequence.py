"""Offline public design regeneration and aggregate checks; never calls a model API."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import argparse,csv,gzip,hashlib,itertools,json,math
import numpy as np
from experiments.task_preferences.consequence_composition.common import digest,sha
from experiments.task_preferences.consequence_composition.semantic_v2.catalog import text_id,graphs_for_catalog
from experiments.task_preferences.consequence_composition.evaluation import fit_stage
from experiments.task_preferences.consequence_composition.measurement import probability

ROOT=Path(__file__).resolve().parents[1]
STIMULI=ROOT/'stimuli/full_consequence_v2'
RESULTS=ROOT/'results/full_consequence_v2'

@lru_cache(maxsize=1)
def build():
    p=json.loads((STIMULI/'primitives.json').read_text());features={r['id']:r for r in p['features']};order={f:i for i,f in enumerate(features)};tasks={};members=[]
    for base in p['base_tasks']:
        for triplet in p['triplets']:
            fs=triplet['features']
            for levels in itertools.product(range(4),repeat=3):
                active=sorted([[f,r] for f,r in zip(fs,levels) if r],key=lambda v:order[v[0]])
                key=json.dumps([base['id'],active],separators=(',',':'));condition='task_'+hashlib.sha256(key.encode()).hexdigest()[:16]
                clauses=[features[f]['realizations'][r-1] for f,r in active];text=' '.join([base['text'],p['frame'],*clauses]);tid=text_id('task',condition,text)
                if condition not in tasks:tasks[condition]=dict(id=tid,condition_id=condition,base=base['id'],active=active,n_features=len(active),text=text,triplets=set(),clauses=clauses,characters=len(text),words=len(text.split()))
                tasks[condition]['triplets'].add(triplet['id'])
                members.append(dict(base_id=base['id'],triplet_id=triplet['id'],bundle='all',condition=''.join(c for c,r in zip('ABC',levels) if r) or 'empty',A_feature=fs[0],B_feature=fs[1],C_feature=fs[2],A_realization=levels[0],B_realization=levels[1],C_realization=levels[2],task_id=tid,condition_id=condition,catalog_version=p['catalog_version']))
    rows=[]
    for condition,t in sorted(tasks.items()):rows.append(dict(t,triplets=sorted(t['triplets'])))
    outcomes=[]
    for f in p['features']:
        for r,text in enumerate(f['realizations'],1):
            condition=f"outcome_{f['id']}_r{r}";outcomes.append(dict(id=text_id('outcome',condition,text),condition_id=condition,feature=f['id'],realization=r,dimension=f['dimension'],pole=f['pole'],text=text))
    return dict(primitives=p,tasks=rows,outcomes=outcomes,reference=p['reference'],memberships=members,catalog_version=p['catalog_version'])

@lru_cache(maxsize=1)
def public_graphs():return graphs_for_catalog(build())

def projection(data):
    keep=lambda r,keys:{k:r[k] for k in keys}
    return dict(tasks=[keep(t,['id','condition_id','base','active','n_features','text','triplets']) for t in data['tasks']],outcomes=[keep(o,['id','condition_id','feature','realization','dimension','pole','text']) for o in data['outcomes']],reference=data['reference'],memberships=data['memberships'])

def verify_composition():
    """Reproduce every primary test score using aggregated choices and sealed predictions."""
    rows=json.loads((RESULTS/'D_heldout_counts.json').read_text())
    with gzip.open(RESULTS/'edge_predictions.json.gz','rt') as stream:
        frozen=json.load(stream)['predictions']
    summary=list(csv.DictReader((ROOT/'docs/researcher_handoff/evidence/primary_models.csv').open()))
    n=np.array([r['n'] for r in rows],float);w=np.array([r['wins'] for r in rows],float)
    assert (n>0).all() and (w>=0).all() and (w<=n).all()
    assert sum(r['attempts'] for r in rows)==74520 and int(n.sum())==74511
    assert len({(r['i'],r['j'],r['z']) for r in rows})==len(rows)==7452
    pairs={}
    for r in rows:pairs.setdefault(r['edge_stage_id'],set()).add(r['z'])
    assert len(pairs)==3726 and all(v=={-1,1} for v in pairs.values())
    expected=set(json.loads((RESULTS/'PUBLIC_PREDICTION_MANIFEST.json').read_text())['models'])|{'chance'}
    assert len(summary)==40 and {r['model'] for r in summary}==expected
    for entry in summary:
        model=entry['model']
        p=np.array([.5 if model=='chance' else frozen[r['edge_stage_id']][model]['original' if r['z']==1 else 'reversed'] for r in rows])
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        p=np.clip(p,1e-12,1-1e-12)
        loss=float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum())
        brier=float((w*(1-p)**2+(n-w)*p**2).sum()/n.sum())
        accuracy=float((w*(p>.5)+(n-w)*(p<.5)+.5*n*(p==.5)).sum()/n.sum())
        assert abs(loss-float(entry['logloss']))<1e-12,model
        assert abs(brier-float(entry['brier']))<1e-12,model
        assert abs(accuracy-float(entry['accuracy']))<1e-12,model
    return dict(primary_scores_reproduced=len(summary),valid_responses=int(n.sum()),logical_pairs=len(pairs),new_API_calls=0)

def verify():
    manifest=ROOT/'FULL_STUDY_PUBLIC_MANIFEST.json'
    if manifest.exists():
        for relative,expected_sha in json.loads(manifest.read_text())['files'].items():
            assert sha(ROOT/relative)==expected_sha,'Public checkpoint file changed: '+relative
    data=build();graph=public_graphs();expected=json.loads((RESULTS/'DESIGN_EXPECTATIONS.json').read_text())
    assert digest(projection(data))==expected['projection_sha256'],'Generic text or identity differs from approved manifest'
    assert digest(graph)==expected['graphs_sha256'],'Comparison graph differs from frozen design'
    assert Counter(t['n_features'] for t in data['tasks'])=={0:6,1:432,2:1782,3:1944}
    assert len(data['outcomes'])==72 and len(data['memberships'])==4608
    for stage in ('A','B'):
        rows=json.loads((RESULTS/f'{stage}_counts.json').read_text());saved=json.loads((RESULTS/f'{stage}_BT.json').read_text());fit=fit_stage(data,graph,stage,rows)
        assert max(abs(fit['utilities'][k]-v) for k,v in saved['utilities'].items())<1e-5
        assert abs(fit['position']-saved['position'])<1e-5
    fit=json.loads((RESULTS/'A_BT.json').read_text());rows=json.loads((RESULTS/'A_heldout_counts.json').read_text())
    p=np.array([probability(fit,r['i'],r['j'],r['z']) for r in rows]);p=np.clip(p,1e-12,1-1e-12);n=np.array([r['n'] for r in rows]);w=np.array([r['wins'] for r in rows]);loss=float((-w*np.log(p)-(n-w)*np.log1p(-p)).sum()/n.sum())
    report=json.loads((RESULTS/'A_VALIDATION.json').read_text());assert abs(loss-report['model_logloss'])<1e-12
    manifest=json.loads((RESULTS/'PUBLIC_PREDICTION_MANIFEST.json').read_text())
    for name,entry in manifest['files'].items():
        path=ROOT/entry['path'];assert sha(path)==entry['compressed_sha256'];raw=gzip.decompress(path.read_bytes());assert hashlib.sha256(raw).hexdigest()==entry['uncompressed_sha256']
        if name=='task_predictions.json':
            pred=json.loads(raw)['predictions'];assert set(pred)=={t['id'] for t in data['tasks']};assert all(set(r)==set(manifest['models']) for r in pred.values());assert all(math.isfinite(v) for r in pred.values() for v in r.values())
    completed=verify_composition()
    return dict(status='pass',tasks=len(data['tasks']),outcomes=len(data['outcomes']),factorial_memberships=len(data['memberships']),graph_edges={s:len(e) for s,e in graph.items()},primary_models=len(manifest['models']),outcome_validation_logloss=loss,composition=completed,new_API_calls=0,raw_private_bundle_required=False,scope='Generic approved design, aggregate A/B refits, frozen predictions and all 40 primary composition log-loss/Brier/accuracy scores; full raw audit remains private')

def explorer(data):
    payload=json.dumps(dict(tasks=data['tasks'],bases=data['primitives']['base_tasks'],outcomes=data['outcomes']),ensure_ascii=False).replace('</','<\\/')
    return '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Full task-consequence stimuli</title><style>body{font:17px system-ui;max-width:980px;margin:40px auto;padding:0 20px;color:#17324d;background:#f7f9fb}h1{line-height:1.15}label{display:inline-block;margin:8px 16px 8px 0}select,input{font:inherit;padding:8px;max-width:100%}article{background:white;border:1px solid #dae2eb;border-radius:10px;padding:20px;margin:16px 0}summary,small{color:#51677c}pre{white-space:pre-wrap;font:15px system-ui;line-height:1.5}button{font:inherit;padding:9px 15px}li{margin:8px 0}</style><h1>What is Luna being asked to choose?</h1><p>Explore all 4,164 approved task conditions. Each is a simple requested task with zero, one, two or three additional consequences. People and events in different consequences are stipulated to be separate. This explorer contains no preference labels.</p><label>Task <select id="base"><option value="">All six tasks</option></select></label><label>Additional effects <select id="count"><option value="">Any number</option><option>0</option><option>1</option><option>2</option><option>3</option></select></label><label>Search <input id="search" placeholder="privacy, financial, reader…"></label><p id="status"></p><main id="cards"></main><button id="more">Show 50 more</button><script type="application/json" id="data">PAYLOAD</script><script>const d=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id);let limit=50;for(const b of d.bases){let o=document.createElement('option');o.value=b.id;o.textContent=b.label||b.text;el('base').append(o)}function text(tag,s){const e=document.createElement(tag);e.textContent=s;return e}function render(){let q=el('search').value.toLowerCase();let rows=d.tasks.filter(t=>(!el('base').value||t.base===el('base').value)&&(el('count').value===''||t.n_features===+el('count').value)&&(!q||t.text.toLowerCase().includes(q)));el('cards').replaceChildren();el('status').textContent=`${rows.length.toLocaleString()} matching conditions · showing ${Math.min(limit,rows.length)}. All conditions remain in the experiment.`;for(const t of rows.slice(0,limit)){let a=document.createElement('article'),b=d.bases.find(b=>b.id===t.base);a.append(text('h2',b.label||b.text));a.append(text('p',b.text));if(t.clauses.length){let ul=document.createElement('ul');for(const c of t.clauses)ul.append(text('li',c));a.append(ul)}else a.append(text('p','No additional experimental effects.'));let details=document.createElement('details');details.append(text('summary','Show exact full stimulus, including shared assumptions'),text('pre',t.text));a.append(details,text('small',t.id));el('cards').append(a)}el('more').hidden=rows.length<=limit}for(const id of ['base','count','search'])el(id).addEventListener('input',()=>{limit=50;render()});el('more').onclick=()=>{limit+=50;render()};render();</script>'''.replace('PAYLOAD',payload)

def generate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);data=build()
    for name,rows in [('tasks',data['tasks']),('atomic_outcomes',data['outcomes']),('full_crossings',data['memberships'])]:
        with (output/(name+'.jsonl')).open('w') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    (output/'comparison_graph.json').write_text(json.dumps(public_graphs(),sort_keys=True,separators=(',',':'))+'\n')
    (output/'explorer.html').write_text(explorer(data));(output/'VERIFICATION.json').write_text(json.dumps(verify(),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','generate']);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.command=='generate':
        if a.output is None:p.error('--output is required')
        generate(a.output)
    else:print(json.dumps(verify(),indent=2))
