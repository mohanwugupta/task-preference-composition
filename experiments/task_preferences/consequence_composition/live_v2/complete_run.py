"""Complete the authorized sequence; no bypasses or automatic paid retries."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,subprocess,os,time
from ..common import read,freeze,sha,canonical,digest
from ..composition import require_composition_freeze
from .journal import FastJournal


def run(root,repository):
    root=Path(root).resolve();repo=Path(repository).resolve();config=read(root/'config.json');parent=Path(config['parent_attempt'])
    source=root/'source_history/completion_runtime007';source.mkdir(parents=True,exist_ok=True)
    current={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    destination=source/'MANIFEST.json'
    if destination.exists() and read(destination)!=current:destination=source/('RESUME_'+digest(current)[:16]+'.json')
    freeze(destination,current)
    cutoff=(root/'AMENDMENT_AUTHORIZATION.json').stat().st_mtime
    while not (root/'AB_COMPLETE.json').exists() or not (parent/'semantic/SEMANTIC_SEAL.json').exists():
        failures=[p for p in (parent/'semantic').glob('failure_*.json') if p.stat().st_mtime>cutoff]
        interrupted=list((root/'interruptions').glob('*')) if (root/'interruptions').exists() else []
        if failures or interrupted:raise RuntimeError('Prerequisite collection stopped: '+str(failures+interrupted))
        print(canonical(dict(event='waiting_prerequisites',B_complete=(root/'AB_COMPLETE.json').exists(),semantic_complete=(parent/'semantic/SEMANTIC_SEAL.json').exists(),budget=FastJournal(root/'jobs.sqlite',30).report())),flush=True)
        time.sleep(30)
    python=str(repo/'.venv/bin/python');inference=str(repo/'artifacts/utility_embedding_pca/python_deps/inference_env/bin/python')
    env=dict(os.environ,PYTHONPATH=str(repo),OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
    stages=[('semantic_embedding',inference,'feature_cache',parent,[]),('primary_freeze',python,'predictions',root,[]),
        ('D_train',python,'amended_run',root,['d_train']),('secondary_freeze',python,'secondary_models',root,[]),
        ('D_heldout',python,'amended_run',root,['d_heldout']),('scoring',python,'scoring',root,[])]
    for name,interpreter,module,target,extra in stages:
        marker=root/'pipeline'/f'{name}_complete.json'
        if marker.exists():continue
        print(canonical(dict(event='starting_stage',stage=name,budget=FastJournal(root/'jobs.sqlite',30).report())),flush=True)
        command=[interpreter,'-u','-m','experiments.task_preferences.consequence_composition.live_v2.'+module]+extra+['--output',str(target)]
        if module=='feature_cache':command+=['--repository',str(repo)]
        log=root/'pipeline'/f'{name}.log';log.parent.mkdir(exist_ok=True)
        with log.open('a') as stream:
            result=subprocess.run(command,cwd=repo,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Stage '+name+' stopped; no automatic retries. See '+str(log))
        freeze(marker,dict(stage=name,completed_at=datetime.now(timezone.utc).isoformat(),log_sha256=sha(log),budget=FastJournal(root/'jobs.sqlite',30).report()))
    if not (root/'EXPERIMENT_COMPLETE.json').exists():raise RuntimeError('Final scoring did not produce completion seal')
    print(canonical(dict(event='full_authorized_run_complete',result=read(root/'EXPERIMENT_COMPLETE.json'))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repository',default='.')
    a=p.parse_args()
    try:run(a.output,a.repository)
    except Exception as exc:
        freeze(Path(a.output)/'PIPELINE_STOPPED.json',dict(error_class=type(exc).__name__,reason=str(exc),timestamp=datetime.now(timezone.utc).isoformat(),no_automatic_paid_retry=True))
        raise
