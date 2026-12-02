"""Blind feature rows, explicit fallbacks, pinned local feature embeddings."""
from pathlib import Path
import argparse, os
import numpy as np
from ..common import read, freeze, sha, digest
from ..semantic_v2.workflow import load


def feature_rows(tasks, records, annotations, arm, grounded):
    bytask = {t['id']: [] for t in tasks}
    missing = {t['id']: [] for t in tasks}
    for rec in records:
        if rec['job']['arm'] == arm:
            bytask[rec['job']['task_id']].extend(rec['features'])
            if rec.get('missing_response'):missing[rec['job']['task_id']].append(rec['job']['job_id'])
    result=[]
    for task in tasks:
        raw=[r for r in bytask[task['id']] if r['proposition'].strip()]
        rows=[]; seen=set()
        for row in raw:
            ann=annotations.get(row['feature_id'], {})
            if grounded:
                if ann.get('support') != 'entailed' or not ann.get('evidence', '').strip() or ann['evidence'] not in task['text'] or ann.get('validation_flags') or row.get('validation_flags'):
                    continue
                key=ann['conservative_cluster']
                if key in seen: continue
                seen.add(key)
            rows.append(dict(row, review=ann))
        fallback=not rows
        if fallback:
            rows=[dict(feature_id='fallback_'+task['id'],proposition=task['text'],fallback=True)]
        result.append(dict(task_id=task['id'],raw_count=len(raw),fallback=fallback,missing_run_job_ids=missing[task['id']],
            duplicate_count=len(raw)-len({r['proposition'].strip().casefold() for r in raw}),rows=rows))
    return result


def build(root, repository):
    root=Path(root); folder=root/'semantic_cache'
    if (folder/'CACHE_SEAL.json').exists(): return
    if not (root/'semantic/SEMANTIC_SEAL.json').exists(): raise PermissionError('Blind review must finish first')
    data=load(read(root/'config.json')['catalog_path'])
    records=read(root/'semantic/FEATURE_RECORDS.json')
    reviews=read(root/'semantic/REVIEW_RECORDS.json')
    anns={a['feature_id']:a for rec in reviews for a in rec['annotations']}
    arms={a+('_grounded' if grounded else '_raw'): feature_rows(data['tasks'],records,anns,a,grounded)
          for a in ('C8x2','variable24') for grounded in (False,True)}
    affected={rec['job']['task_id'] for rec in records if rec.get('missing_response')}
    for name in ('C8x2_raw','C8x2_grounded'):
        sensitivity=[]
        for task,row in zip(data['tasks'],arms[name]):
            if task['id'] in affected:
                row=dict(row,fallback=True,timeout_sensitivity=True,rows=[dict(feature_id='timeout_fulltext_'+task['id'],proposition=task['text'],fallback=True)])
            sensitivity.append(row)
        if affected:arms[name+'_timeout_fulltext']=sensitivity
    vocabulary=sorted({r['proposition'] for rows in arms.values() for t in rows for r in t['rows']})
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from feature_space_pilot.utility_validation.embedding_pca.embeddings import model_files
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(4)
    config=read(Path(repository)/'configs/utility_feature_embedding_pca.json')
    config['output_root']=str(Path(repository)/config['output_root'])
    modelpath, hashes=model_files(config,'mpnet',allow_download=False)
    model=SentenceTransformer(str(modelpath.resolve()),device='cpu',local_files_only=True,trust_remote_code=False,token=False)
    model.eval()
    vectors=model.encode(vocabulary,batch_size=64,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
    folder.mkdir(exist_ok=True);np.save(folder/'vocabulary_vectors.npy',vectors,allow_pickle=False)
    index={t:i for i,t in enumerate(vocabulary)}
    freeze(folder/'vocabulary.json',vocabulary)
    for arm, rows in arms.items():
        out=folder/arm;out.mkdir(exist_ok=True)
        owner=[]; vidx=[]
        for i,t in enumerate(rows):
            for r in t['rows']:owner.append(i);vidx.append(index[r['proposition']])
        owner=np.asarray(owner,int);e=vectors[vidx];sums=np.zeros((len(rows),e.shape[1]),np.float64)
        np.add.at(sums,owner,e);count=np.bincount(owner,minlength=len(rows))
        np.save(out/'features.npy',e,allow_pickle=False);np.save(out/'owner.npy',owner,allow_pickle=False)
        np.save(out/'sum.npy',sums,allow_pickle=False);np.save(out/'mean.npy',sums/count[:,None],allow_pickle=False)
        freeze(out/'rows.json',rows)
    freeze(folder/'CACHE_SEAL.json',dict(model_files=hashes,task_ids=[t['id'] for t in data['tasks']],
        source_semantic_seal=sha(root/'semantic/SEMANTIC_SEAL.json'),individual_normalization=True,
        pooled_normalization=False,grounding='entailed only, valid evidence and source support, conservative same-binding clusters; explicit fulltext zero-row fallback',
        files={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repository',default='.')
    args=p.parse_args();build(args.output,args.repository)
