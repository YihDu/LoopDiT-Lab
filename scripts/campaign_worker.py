#!/usr/bin/env python3
"""Idempotent workers bridging campaign artifacts to train.py and generate.py."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from loopdit.config import canonical_config_hash, load_yaml, save_yaml, validate_config
from loopdit.evaluation.registry import compile_experiment_registry
from loopdit.storage.layout import atomic_json, build_manifest, build_eval_summary, checkpoint_dir, eval_dir, latest_checkpoint, read_json, read_jsonl, run_dir
from scripts.run_wave import ROOT, DEFAULT_WAVES, load_campaign, check_gate


def job_fingerprint(cfg, job, golden_checkpoint=None):
    payload = {
        'config_hash': canonical_config_hash(cfg),
        'kind': job.get('kind'),
        'train_steps': job.get('train_steps'),
        'milestone_steps': list(job.get('milestone_steps', [])),
        'eval_presets': list(job.get('eval_presets', [])),
        'eval_grid': job.get('eval_grid', {}),
        'num_samples': job.get('num_samples', 50000),
        'golden_checkpoint': str(Path(golden_checkpoint).resolve()) if golden_checkpoint else None,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]


def _summary_is_valid(summary, *, allow_placeholder=False):
    if not isinstance(summary, dict) or summary.get('status') != 'completed':
        return False
    records = summary.get('records') or []
    if not records:
        return False
    if allow_placeholder:
        return True
    for rec in records:
        metrics = rec.get('metrics') or {}
        fid = metrics.get('fid')
        if metrics.get('status') != 'evaluated' or not isinstance(fid, (int, float)) or not math.isfinite(float(fid)):
            return False
    return True

def resolve_config(campaign,wave,job,runs_root):
    if job.get('blocked_reason'):
        raise ValueError(f"{job['arm_id']}: {job['blocked_reason']}")
    golden=None
    if job.get('requires_golden_core'):
        gate=check_gate(runs_root,campaign['campaign_id'],'wave2_single_var_ablations')
        golden=gate.get('golden_checkpoint')
        if not gate.get('golden_config') or not golden or not (Path(golden)/'COMPLETED').is_file():
            raise ValueError('Golden Core selection/config/checkpoint is required')
        cfg=load_yaml(gate['golden_config'])
    else:
        base=Path(os.environ.get('LOOPDIT_BASE_CONFIG',ROOT/'configs/base_setting.yaml'))
        entries=compile_experiment_registry(base,ROOT/'configs/experiment_atlas.yaml')
        cfg=next(e['train_config'] for e in entries if e['id']==job['config_arm'])
    cfg=copy.deepcopy(cfg)
    if job.get('scale')=='B':
        # SiT-B width=768, heads=12; tall-thin preserves 320/384 width ratio.
        width=640 if job['config_arm']=='BASE-TALL-D12' else 768
        cfg['model'].update(size='B',hidden_size=width,final_hidden_size=width,num_heads=10 if width==640 else 12)
    cfg['training'].update(seed=job['seed'],global_batch_size=job['global_batch_size'],
        per_device_batch_size=job['per_gpu_batch_size'],grad_accumulation_steps=job['grad_accum_steps'])
    validate_config(cfg,require_resolved_assets=False)
    return cfg,golden

def evaluation(run,cfg,checkpoint,job,device):
    from generate import run_evaluation
    step=int(checkpoint.name.removeprefix('ckpt_step_'))
    grid=job.get('eval_grid',{})
    adm_python=os.environ.get('LOOPDIT_ADM_PYTHON') or job.get('adm_python')
    allow_placeholder=bool(job.get('allow_placeholder_metrics',False) or os.environ.get('LOOPDIT_ALLOW_PLACEHOLDER_EVAL')=='1')
    for preset in job['eval_presets']:
        for nfe in grid.get('num_steps',[None]):
            for guidance in grid.get('loop_guidance_scale',[1.0]):
                label=preset if nfe is None else f'{preset}_nfe{nfe}_lg{guidance}'
                dest=eval_dir(run,label,step)
                existing=read_json(dest/'eval_summary.json',None)
                if existing is not None and _summary_is_valid(existing,allow_placeholder=allow_placeholder):
                    continue
                if existing is not None:
                    (dest/'eval_summary.json').unlink(missing_ok=True)
                dest.mkdir(parents=True,exist_ok=True)
                ev=copy.deepcopy(cfg)
                # Resolve preset before grid override; run_evaluation must not reset NFE.
                from generate import resolve_eval_preset
                ev=resolve_eval_preset(ev,preset)
                if nfe is not None:ev['inference']['num_steps']=nfe
                if grid:ev['inference']['candidate_depths']=grid['candidate_depths']
                config=dest/'resolved_eval.yaml';save_yaml(ev,config)
                # Retrying an interrupted evaluation must not append duplicate depth records.
                (dest/'eval_results.jsonl').unlink(missing_ok=True)
                rows=run_evaluation(eval_config_path=config,checkpoint_dir=checkpoint,output_dir=dest,
                    num_samples=job.get('num_samples',50000),batch_size=job.get('eval_batch_size',16),device=device,
                    decode_vae=True,save_npz=True,adm_python=adm_python,loop_guidance_scale=guidance,
                    loop_guidance_ref_rounds=1 if guidance>1 else None)
                for row in rows:row['preset']=preset
                summary=build_eval_summary(label,step,rows)
                if not _summary_is_valid(summary,allow_placeholder=allow_placeholder):
                    raise ValueError(
                        f'Evaluation {label} at step {step} did not produce evaluated finite FID metrics '
                        f'(set LOOPDIT_ADM_PYTHON or allow_placeholder_metrics for smoke runs)'
                    )
                (dest/'eval_per_depth.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                atomic_json(dest/'eval_summary.json',summary)

def work(action,campaign,wave,job,runs_root,device='cuda',dry_run=False):
    cfg,golden=resolve_config(campaign,wave,job,runs_root)
    run=run_dir(runs_root,campaign['campaign_id'],wave,job['arm_id'],job['seed'])
    fp=job_fingerprint(cfg,job,golden)
    manifest=build_manifest(campaign['campaign_id'],wave,job,job['seed'],config_hash=canonical_config_hash(cfg),job_fingerprint=fp)
    if dry_run:return dict(manifest,run_dir=str(run),resume=str(latest_checkpoint(run)),golden_checkpoint=golden)
    import torch
    import torch.distributed as dist
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    if action=='train' and world!=job['gpus_per_run']:raise ValueError('WORLD_SIZE differs from job GPU topology')
    if device.startswith('cuda'):
        local=int(os.environ.get('LOCAL_RANK',0));torch.cuda.set_device(local);device=f'cuda:{local}'
    if world>1:dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo')
    from loopdit.storage.layout import exclusive_lock
    lock=exclusive_lock(run/'.worker.lock') if rank==0 else None
    if lock is not None:lock.__enter__()
    manifest_started=False
    try:
        previous=read_json(run/'run_manifest.json',{})
        if previous and previous.get('config_hash')!=manifest['config_hash']:raise ValueError('Existing run configuration mismatch')
        if previous and previous.get('job_fingerprint') and previous.get('job_fingerprint')!=manifest['job_fingerprint']:
            raise ValueError('Existing run job_fingerprint mismatch')
        if previous.get('status')=='completed':return previous
        if rank==0:
            run.mkdir(parents=True,exist_ok=True);manifest['status']='running';atomic_json(run/'run_manifest.json',manifest)
            manifest_started=True
            save_yaml(cfg,run/'resolved_train.yaml')
        if world>1:dist.barrier()
        if action=='train':
            from train import run_training
            resume=latest_checkpoint(run)
            final=int(resume.name[10:]) if resume else 0
            if final>job['train_steps']:raise ValueError('Checkpoint exceeds requested training budget')
            if rank==0:
                metrics=read_jsonl(run/'train_metrics.jsonl')
                (run/'train_metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in metrics if r['step']<=final))
            if world>1:dist.barrier()
            if final<job['train_steps']:
                run_training(cfg,output_dir=run,max_steps=job['train_steps'],device=device,
                    per_device_batch_size=job['per_gpu_batch_size'],grad_accumulation_steps=job['grad_accum_steps'],
                    save_every=job.get('save_every',10000),resume_from=resume,milestone_steps=job['milestone_steps'],
                    checkpoint_root=run/'checkpoints',metrics_path=run/'train_metrics.jsonl')
            if rank==0:
                # Lightweight inference payload is separate from the bundled optimizer checkpoint.
                for step in job['milestone_steps']:
                    cp=checkpoint_dir(run,step)
                    if (cp/'COMPLETED').is_file() and not (cp/'ema.pt').exists():
                        payload=torch.load(cp/'checkpoint.pt',map_location='cpu',weights_only=False)
                        tmp=cp/'.ema.pt.tmp';torch.save({'ema':payload['ema'],'step':step,'config':cfg},tmp);os.replace(tmp,cp/'ema.pt')
                    if (cp/'COMPLETED').is_file():evaluation(run,cfg,cp,job,device)
        elif rank==0:
            evaluation(run,cfg,Path(golden),job,device)
        # Nonzero ranks can wait hours during FID; avoid a collective timeout here.
        if rank==0:
            manifest['status']='completed';atomic_json(run/'run_manifest.json',manifest)
            if os.environ.get('LOOPDIT_SYNC_HF')=='1':
                try:
                    subprocess.run([sys.executable,str(ROOT/'scripts/sync_hf.py'),'--root',str(Path(runs_root)/campaign['campaign_id']),'--mode','metadata'],check=True)
                    manifest['hf_sync_status']='synced'
                except Exception as sync_err:
                    manifest['hf_sync_status']=f'deferred:{type(sync_err).__name__}'
                atomic_json(run/'run_manifest.json',manifest)
        return manifest
    except Exception as e:
        if rank==0 and manifest_started:
            manifest.update(status='failed',error_type=type(e).__name__);atomic_json(run/'run_manifest.json',manifest)
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
        if lock is not None:lock.__exit__(None,None,None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['train','eval'])
    p.add_argument('--manifest',type=Path,default=DEFAULT_WAVES);p.add_argument('--runs-root',type=Path,default=Path('runs'))
    p.add_argument('--wave',required=True);p.add_argument('--arm',required=True);p.add_argument('--device',default='cuda');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();cfg=load_campaign(a.manifest);wave=next(w for w in cfg['waves'] if w['id']==a.wave);job=next(j for j in wave['jobs'] if j['arm_id']==a.arm)
    if a.action!=job['kind']:p.error('Worker kind does not match manifest')
    print(json.dumps(work(a.action,cfg,a.wave,job,a.runs_root,a.device,a.dry_run),indent=2))

if __name__=='__main__':main()
