"""Reviewed protocol amendment; shared global ledger, separate measurement attempt."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,shutil,os
from itertools import islice
from ..common import read,freeze,sha,digest,canonical
from ..semantic_v2.workflow import load
from ..composition import require_composition_freeze
from .run import plan_jobs,fit_training
from .protocol_amendment import amended_job
from .collector import collect
from .journal import FastJournal
from .transport import API

INSTRUCTION='PUBLIC_EXPORT_REQUIRES_SEPARATE_PRIVATE_RUN_AUTHORIZATION'


def representative_preflight(edges):
    selected=[]
    # Six baseline bridges, one anchor and one cycle per base; whole edges include both orders and all10 repetitions.
    for kind in ('baseline_bridge','singleton_anchor','singleton_cycle'):
        rows=[e for e in edges if e['edge_class']==kind and e['role']=='train']
        if kind=='baseline_bridge': selected.extend(e['edge_stage_id'] for e in rows[:6])
        else:
            for base in sorted({e['base'] for e in rows}):
                selected.append(next(e['edge_stage_id'] for e in rows if e['base']==base))
    return sorted(set(selected))


def jobs(root,data,graph,stage,role):
    for j in plan_jobs(root,data,graph,stage,role):yield amended_job(j)


def prepare(root,parent):
    root=Path(root).resolve();parent=Path(parent).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'config.json').exists():return
    ledger=FastJournal(parent/'jobs.sqlite',30)
    if set(ledger.report()['states'])-{'complete'}:raise PermissionError('Unresolved original liabilities require explicit disposition')
    config=read(parent/'config.json');config.update(run_id=root.name,output_root=str(root),max_completion_tokens=64,
        measurement_run_id_filter=root.name,parent_attempt=str(parent),semantic_source=str(parent),global_ledger=str(parent/'jobs.sqlite'),
        protocol_amendment='explicit_no_effects_and_forced_choice_cap64_v1')
    freeze(root/'config.json',config)
    approval=read(parent/'APPROVAL.json');approval.update(config_sha256=digest(config),amendment_instruction=INSTRUCTION,
        amended_request_sha256=sha(parent/'researcher_review_001/PROPOSED_EXACT_REQUEST.json'),
        amendment='User approved reviewed exact wrapper and64token cap. Same global30USD cap; original partial B excluded from amended analysis.')
    freeze(root/'APPROVAL.json',approval)
    freeze(root/'AMENDMENT_AUTHORIZATION.json',dict(instruction=INSTRUCTION,approved_at=datetime.now(timezone.utc).isoformat(),
        parent=str(parent),review_integrity_sha256=sha(parent/'researcher_review_001/INTEGRITY.json'),budget_at_start=ledger.report(),
        old_B_not_pooled=True,all_conditions_retained=True))
    (root/'jobs.sqlite').symlink_to(parent/'jobs.sqlite')
    for name in ('GRAPH_DESIGN.json','STIMULUS_FREEZE.json','RECOVERY_REVIEW.json'):
        shutil.copy2(parent/name,root/name)
    (root/'fits').mkdir(exist_ok=True);(root/'phases').mkdir(exist_ok=True);(root/'preflight').mkdir(exist_ok=True)
    for p in (parent/'fits').glob('A_*'):shutil.copy2(p,root/'fits'/p.name)
    for p in (parent/'phases').glob('A_*'):shutil.copy2(p,root/'phases'/p.name)
    shutil.copy2(parent/'preflight/PASSED.json',root/'preflight/PASSED.json')
    for name in ('offline_readiness','semantic','semantic_cache'):
        (root/name).symlink_to(parent/name,target_is_directory=True)
    freeze(root/'A_REUSE.json',dict(reason='A outcome request protocol and72 exact texts unchanged; historical parent A sealed before reserved validation. No new A calls.',
        files={str(p.relative_to(parent)):sha(p) for p in (parent/'fits').glob('A_*') if p.is_file()},parent=str(parent)))
    freeze(root/'SECONDARY_PROTOCOL_PRECOMMIT.json',dict(status='prospective_before_D',
        methods=['factorial main/pair/pure triple binomial contrast L2','grounded variable24 semantic64 random Fourier RBF binomial contrast L2'],
        inner_folds=3,alpha=[.1,1,10],seed=42,semantic_bandwidth='Median positive training-node sampled pair distance',
        splits=sha(Path(config['catalog_path'])/'ARTIFACT_INTEGRITY.json'),
        leakage_policy='Train-only raw D comparisons with both endpoints permitted; train-only transforms. No globally fitted D utility labels, no held-out gauge alignment.',
        primary='B-only singleton models frozen before first D call; interaction models secondary only',
        descriptive='Conditional D BT anchored to438 frozen B values andB beta; no-position and joint-stage sensitivity; exact original Thurstonian estimator via sparse container'))
    freeze(root/'RUNTIME_SOURCE.json',{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    for name in ('RESEARCHER_HANDOFF.md','SCRATCHPAD.md'):
        (root/name).write_text('# Approved amended attempt\n\n'+INSTRUCTION+'\n\nGlobal budget includes parent attempt. A data reused; partial original B stays separate. All4164 tasks,72 atomic outcomes,12 triplets,6 bases retained. See parent researcher review and AMENDMENT_AUTHORIZATION.json.\n')
    (root/'phases').mkdir(exist_ok=True)
    shutil.copy2(parent/'phases/A_heldout_complete.json',root/'phases/A_heldout_complete.json')
    # Clear only the fully drained interruption latch after explicitly preserving it with this approval.
    history=parent/'operational_history/researcher_approved_amendment_003';history.mkdir(exist_ok=True)
    if (parent/'interruptions').exists():shutil.move(str(parent/'interruptions'),str(history/'drained_interruptions'))
    freeze(history/'AUTHORIZATION.json',read(root/'AMENDMENT_AUTHORIZATION.json'))


def run_b(root):
    root=Path(root);config=read(root/'config.json');data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json');api=API(root)
    selected=set(representative_preflight(graph['B']))
    marker=root/'preflight/B_AMENDED_PASSED.json'
    if not marker.exists():
        planned=[j for j in jobs(root,data,graph,'B','train') if j['edge_stage_id'] in selected]
        result=collect_preflight(root,planned,api,'B',len(planned))
        freeze(marker,dict(result,edge_ids=sorted(selected),part_of_planned_measurement=True))
    result=collect(root,jobs(root,data,graph,'B','train'),api,'B','train',expected=len(graph['B'])*20)
    fit_training(root,data,graph,'B')
    freeze(root/'AB_COMPLETE.json',dict(status='reused_A_and_amended_B_sealed_no_D',parent_A=str(Path(config['parent_attempt'])/'fits/A_training_seal.json'),budget=FastJournal(root/'jobs.sqlite',30).report(),predictions_frozen=False))
    print(canonical(dict(event='amended_AB_complete',result=result)),flush=True)


def collect_preflight(root,planned,api,stage,expected):
    return collect(root,planned,api,stage,'train',concurrency=8,expected=expected,phase_name=stage+'_planned_preflight')


def run_d(root,role):
    root=Path(root);config=read(root/'config.json');data=load(config['catalog_path']);graph=read(root/'GRAPH_DESIGN.json')
    require_composition_freeze(root/'predictions');api=API(root)
    freeze_marker=root/'predictions/composition_acquisition_started.json'
    if not freeze_marker.exists():freeze(freeze_marker,dict(created_at=datetime.now(timezone.utc).isoformat(),primary_seal_sha256=sha(root/'predictions/PREDICTIONS_SEAL.json'),note='Primary seal verified before first D dispatch.'))
    if role=='train' and not (root/'preflight/D_AMENDED_PASSED.json').exists():
        planned=list(islice(jobs(root,data,graph,'D','train'),200))
        result=collect_preflight(root,planned,api,'D',200)
        freeze(root/'preflight/D_AMENDED_PASSED.json',dict(result,part_of_planned_measurement=True))
    result=collect(root,jobs(root,data,graph,'D',role),api,'D',role,concurrency=int(os.environ.get('LIVE_CHOICE_CONCURRENCY','32')),expected=sum(e['role']==role for e in graph['D'])*20)
    print(canonical(dict(event='D_phase_complete',role=role,result=result)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','b','d_train','d_heldout']);p.add_argument('--output',required=True);p.add_argument('--parent')
    a=p.parse_args()
    if a.command=='prepare':prepare(a.output,a.parent)
    elif a.command=='b':run_b(a.output)
    else:run_d(a.output,'train' if a.command=='d_train' else 'heldout')
