#!/usr/bin/env python3
"""Incrementally mirror campaign artifacts to a verified private HF model repo."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
from loopdit.storage.layout import atomic_json, read_json

METADATA_NAMES={'run_manifest.json','train_metrics.jsonl','eval_summary.json','eval_per_depth.jsonl','eval_results.jsonl','runs_summary.jsonl','results_table.csv','wave_gates.json','resolved_train.yaml','resolved_eval.yaml','ATLAS_REGISTRY.jsonl'}

def selected_files(root,mode='metadata',include_optimizer=False):
    if mode not in {'metadata','milestones','full'}:raise ValueError('Invalid sync mode')
    root=Path(root)
    selected=[]
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if not p.is_file() or p.is_symlink() or any(part.startswith('.') for part in rel.parts) or any(parent.is_symlink() for parent in p.parents if parent!=root.parent):continue
        if p.name in {'hf_sync_state.json','README.md'}:continue
        checkpoint=next((parent for parent in p.parents if parent.name.startswith('ckpt_step_')),None)
        if checkpoint:
            if not (checkpoint/'COMPLETED').is_file() or not (checkpoint/'checkpoint.pt').is_file():continue
            if mode=='metadata':continue
            if mode=='milestones':
                manifest=read_json(checkpoint.parent.parent/'run_manifest.json',{})
                step=int(checkpoint.name.removeprefix('ckpt_step_'))
                if step not in manifest.get('milestone_steps',[]):continue
                # checkpoint.pt bundles optimizer, RNG, model and EMA: never mistake it for lightweight weights.
                allowed={'ema.pt','model.safetensors'}
                if include_optimizer:allowed|={'checkpoint.pt','optimizer.pt','COMPLETED'}
                if p.name not in allowed:continue
            elif p.suffix not in {'.pt','.safetensors','.json'} and p.name!='COMPLETED':continue
        elif p.name not in METADATA_NAMES and not ((p.name.endswith('.train.yaml') or ('.eval.' in p.name and p.suffix=='.yaml')) or (mode=='full' and p.suffix=='.npz')):
            continue
        selected.append(p)
    return sorted(selected,key=lambda p:(p.name=='COMPLETED',str(p)))

def sync(root,repo_id=None,mode='metadata',include_optimizer=False,dry_run=False,api=None):
    from loopdit.storage.layout import exclusive_lock
    if dry_run:
        return _sync(root,repo_id,mode,include_optimizer,True,api)
    if not Path(root).is_dir():raise ValueError('Sync root must exist')
    with exclusive_lock(Path(root)/'.hf_sync.lock'):
        return _sync(root,repo_id,mode,include_optimizer,False,api)

def file_digest(value):
    if isinstance(value,bytes):return hashlib.sha256(value).hexdigest()
    digest=hashlib.sha256()
    with value.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def _sync(root,repo_id=None,mode='metadata',include_optimizer=False,dry_run=False,api=None):
    root=Path(root).resolve()
    if not root.is_dir():raise ValueError('Sync root must exist')
    repo_id=repo_id or os.environ.get('LOOPDIT_HF_REPO','YihDu/LoopDiT-Lab-runs')
    files=selected_files(root,mode,include_optimizer)
    # No credentials, environment dump, or absolute local paths in the generated index.
    readme=('# LoopDiT-Lab private experiment artifacts\n\nPrivate research campaign mirror. Negative and incomplete runs are retained.\n\n'
            + '\n'.join(f'- `{p.relative_to(root).as_posix()}`' for p in files)+'\n').encode()
    payloads={p.relative_to(root).as_posix():p for p in files};payloads['README.md']=readme
    state_path=root/'hf_sync_state.json';state=read_json(state_path,{'schema_version':'loopdit_hf_sync_v1','repos':{}})
    digests=state['repos'].setdefault(repo_id,{})
    hashes={name:file_digest(value) for name,value in payloads.items()}
    changed=[name for name in payloads if hashes[name]!=digests.get(name)]
    if dry_run:return {'repo_id':repo_id,'private':True,'upload':changed,'mode':mode}
    if api is None:
        from huggingface_hub import HfApi
        api=HfApi()  # Standard HF auth resolution; tokens never enter manifests/state/logging.
    api.create_repo(repo_id=repo_id,repo_type='model',private=True,exist_ok=True)
    if api.repo_info(repo_id=repo_id,repo_type='model').private is not True:
        raise ValueError('Refusing upload: target Hugging Face repo is not private')
    for name in changed:
        value=payloads[name]
        api.upload_file(path_or_fileobj=value if isinstance(value,bytes) else str(value),path_in_repo=name,repo_id=repo_id,repo_type='model')
        digests[name]=hashes[name];atomic_json(state_path,state)
    return {'repo_id':repo_id,'private':True,'uploaded':changed,'mode':mode}

def main():
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--repo-id')
    p.add_argument('--mode',choices=['metadata','milestones','full'],default='metadata');p.add_argument('--include-optimizer',action='store_true');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();print(json.dumps(sync(a.root,a.repo_id,a.mode,a.include_optimizer,a.dry_run),indent=2))

if __name__=='__main__':main()
