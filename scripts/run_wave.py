#!/usr/bin/env python3
"""Plan campaigns and submit one capacity-bounded slot per invocation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
from loopdit.config import load_yaml
from loopdit.storage.layout import SCHEMA, atomic_json, build_manifest, component, read_json, run_dir

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WAVES = ROOT / 'configs/waves_16gpu.yaml'

def load_campaign(path=DEFAULT_WAVES):
    cfg = load_yaml(path)
    seen = set()
    for wave in cfg['waves']:
        wid = component(wave['id'])
        if wid in seen or not set(wave['depends_on']) <= seen or wave['gpu_budget'] != 16:
            raise ValueError('Invalid wave dependency DAG/budget')
        slots = {}
        arms = set()
        for job in wave['jobs']:
            build_manifest(cfg['campaign_id'], wid, job, job['seed'])
            if job['arm_id'] in arms or job['depends_on'] != wave['depends_on']:
                raise ValueError('Duplicate arm or inconsistent dependency')
            arms.add(job['arm_id'])
            if job['milestone_steps'] != sorted(set(job['milestone_steps'])) or any(s <= 0 or s > job['train_steps'] for s in job['milestone_steps']):
                raise ValueError('Invalid milestones')
            slots[job['slot']] = slots.get(job['slot'], 0) + job['gpus_per_run']
        if any(v > 16 for v in slots.values()):
            raise ValueError('Slot exceeds 16 GPUs')
        seen.add(wid)
    return cfg

def gates_path(root, campaign):
    return Path(root) / component(campaign) / 'index/wave_gates.json'

def check_gate(root, campaign, wave):
    return read_json(gates_path(root, campaign), {}).get(wave, {'status':'pending'})

def enforce_gate(root, campaign, wave, force=False):
    blocked = [w for w in wave['depends_on'] if check_gate(root, campaign, w)['status'] != 'passed']
    if blocked and not force:
        raise ValueError(f'Prior wave gate not passed: {blocked}; use --force only for an intentional override')

def plan_wave(cfg, wave_id, root, force=False, check=True):
    wave = next(w for w in cfg['waves'] if w['id']==wave_id)
    if check:
        enforce_gate(root, cfg['campaign_id'], wave, force)
    return [dict(job, run_dir=str(run_dir(root,cfg['campaign_id'],wave_id,job['arm_id'],job['seed']))) for job in wave['jobs']]

def approve_gate(root, cfg, wave_id, evidence, golden_config=None, golden_checkpoint=None):
    from loopdit.config import canonical_config_hash
    from loopdit.storage.layout import eval_dir, exclusive_lock
    from scripts.campaign_worker import _summary_is_valid, job_fingerprint, resolve_config
    import torch

    wave = next(w for w in cfg['waves'] if w['id']==wave_id)
    enforce_gate(root,cfg['campaign_id'],wave)
    if not evidence.strip():
        raise ValueError('Gate approval requires --evidence explaining scientific review')
    allow_placeholder = os.environ.get('LOOPDIT_ALLOW_PLACEHOLDER_EVAL') == '1'
    for j in wave['jobs']:
        rdir = run_dir(root,cfg['campaign_id'],wave_id,j['arm_id'],j['seed'])
        m=read_json(rdir/'run_manifest.json',{})
        if m.get('status')!='completed':
            raise ValueError(f"Incomplete required run: {j['arm_id']}")
        if not j.get('blocked_reason'):
            resolved_cfg, golden_ckpt = resolve_config(cfg, wave_id, j, root)
            expected_fp = job_fingerprint(resolved_cfg, j, golden_ckpt)
            if m.get('job_fingerprint') and m.get('job_fingerprint') != expected_fp:
                raise ValueError(f"Stale job_fingerprint for {j['arm_id']}: {m.get('job_fingerprint')} != {expected_fp}")
        if not (j.get('allow_placeholder_metrics') or allow_placeholder):
            steps_to_check = list(j['milestone_steps']) if j['kind'] == 'train' else [int(Path(golden_ckpt).name.removeprefix('ckpt_step_'))]
            grid = j.get('eval_grid', {})
            for step in steps_to_check:
                for preset in j['eval_presets']:
                    for nfe in grid.get('num_steps', [None]):
                        for guidance in grid.get('loop_guidance_scale', [1.0]):
                            label = preset if nfe is None else f'{preset}_nfe{nfe}_lg{guidance}'
                            ev_sum = read_json(eval_dir(rdir, label, step) / 'eval_summary.json', None)
                            if not _summary_is_valid(ev_sum, allow_placeholder=False):
                                raise ValueError(f"Missing or unevaluated finite FID summary for {j['arm_id']} ({label} @ step {step})")
    gate=dict(status='passed', evidence=evidence, criteria=wave['go_no_go_gate'])
    if wave_id=='wave2_single_var_ablations':
        if not golden_config or not golden_checkpoint or not Path(golden_config).is_file() or not (Path(golden_checkpoint)/'COMPLETED').is_file():
            raise ValueError('Wave 2 requires --golden-config and --golden-checkpoint with COMPLETED marker')
        g_cfg_path = Path(golden_config).resolve()
        g_ckpt_path = Path(golden_checkpoint).resolve()
        g_cfg = load_yaml(g_cfg_path)
        g_hash = canonical_config_hash(g_cfg)
        ckpt_file = g_ckpt_path / 'checkpoint.pt'
        if not ckpt_file.is_file():
            raise ValueError(f'Golden checkpoint missing checkpoint.pt: {g_ckpt_path}')
        payload = torch.load(ckpt_file, map_location='cpu', weights_only=False)
        if payload.get('config_hash') != g_hash:
            raise ValueError(f"Golden checkpoint config_hash mismatch: {payload.get('config_hash')} != {g_hash}")
        gate.update(golden_config=str(g_cfg_path), golden_checkpoint=str(g_ckpt_path), golden_config_hash=g_hash)
    path=gates_path(root,cfg['campaign_id'])
    with exclusive_lock(path.with_suffix('.lock'), blocking=True):
        gates=read_json(path,{})
        prev=gates.get(wave_id,{})
        merged=dict(prev,**gate)
        gates[wave_id]=merged
        atomic_json(path,gates)
    return gate

def submit_slot(cfg,wave_id,root,manifest_path,force=False):
    from loopdit.storage.layout import exclusive_lock
    with exclusive_lock(Path(root)/component(cfg["campaign_id"])/".submission.lock"):
        return _submit_slot(cfg,wave_id,root,manifest_path,force)

def _submit_slot(cfg,wave_id,root,manifest_path,force=False):
    jobs=plan_wave(cfg,wave_id,root,force)
    # A campaign-wide reservation prevents --force from overbooking another wave.
    campaign_root=Path(root)/cfg['campaign_id']
    for reservation in campaign_root.glob('*/submission_*.json'):
        data=read_json(reservation)
        if any(read_json(Path(p)/'run_manifest.json',{}).get('status')!='completed' for p in data['runs']):
            raise ValueError(f'Existing slot reservation must complete or be explicitly reconciled: {reservation}')
    from scripts.campaign_worker import job_fingerprint, resolve_config
    pending=[]
    for j in jobs:
        prev=read_json(Path(j['run_dir'])/'run_manifest.json',{})
        if prev.get('status')=='completed':
            if not j.get('blocked_reason'):
                r_cfg, r_golden = resolve_config(cfg, wave_id, j, root)
                if prev.get('job_fingerprint') and prev.get('job_fingerprint') != job_fingerprint(r_cfg, j, r_golden):
                    raise ValueError(f"Completed run {j['arm_id']} has stale job_fingerprint; archive or clear before resubmitting")
            continue
        pending.append(j)
    if not pending:
        return []
    slot=min(j['slot'] for j in pending); selected=[j for j in pending if j['slot']==slot]
    for j in selected:
        resolve_config(cfg,wave_id,j,root)  # all preflight before any cluster mutation
    path=campaign_root/wave_id/f'submission_{slot}.json'
    atomic_json(path,dict(status='submitting',runs=[j['run_dir'] for j in selected]))
    submitted=[]
    for j in selected:
        entry=ROOT/'jobs/loopdit_lab'/('entry_eval_gpu.sh' if j['kind']=='eval' else 'entry_train_16gpu_2node.sh' if j['nodes']==2 else 'entry_train_ngpu.sh')
        wrapper=campaign_root/wave_id/f"submit_{component(j['arm_id'])}.sh"
        args=['--manifest',str(Path(manifest_path).resolve()),'--runs-root',str(Path(root).resolve()),'--wave',wave_id,'--arm',j['arm_id']]
        # SBATCH directives match installed kubectl kjob create slurm (--gpus-per-task).
        wrapper.write_text(
            '#!/usr/bin/env bash\n'
            f'#SBATCH --job-name=loopdit-{component(j["arm_id"]).lower()}\n'
            f'#SBATCH --nodes={j["nodes"]}\n'
            f'#SBATCH --ntasks={j["nodes"]}\n'
            f'#SBATCH --gpus-per-task=nvidia.com/gpu:{j["gpus_per_node"]}\n'
            'set -euo pipefail\n'
            f'export GPUS_PER_NODE={j["gpus_per_node"]}\n'
            'exec ' + shlex.join(['bash', str(entry), *args]) + '\n'
        )
        subprocess.run(['bash',str(ROOT/'jobs/loopdit_lab/submit_kjob.sh'),str(wrapper),'--submit'],check=True)
        submitted.append(j['arm_id'])
        atomic_json(path,dict(status='submitted',runs=[x['run_dir'] for x in selected],submitted=submitted))
    return submitted

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=DEFAULT_WAVES)
    p.add_argument('--runs-root',type=Path,default=Path(os.environ.get('LOOPDIT_RUNS_ROOT','runs')))
    p.add_argument('--wave');p.add_argument('--force',action='store_true')
    group=p.add_mutually_exclusive_group(required=True)
    for flag in ('list','plan','dry-run','submit'):group.add_argument('--'+flag,action='store_true')
    group.add_argument('--check-gate');group.add_argument('--approve-gate')
    p.add_argument('--evidence',default='');p.add_argument('--golden-config');p.add_argument('--golden-checkpoint')
    a=p.parse_args();cfg=load_campaign(a.manifest)
    try:
        if a.list: result=[{'id':w['id'],'depends_on':w['depends_on'],'jobs':len(w['jobs'])} for w in cfg['waves']]
        elif a.check_gate:result=check_gate(a.runs_root,cfg['campaign_id'],a.check_gate)
        elif a.approve_gate:result=approve_gate(a.runs_root,cfg,a.approve_gate,a.evidence,a.golden_config,a.golden_checkpoint)
        elif not a.wave:p.error('--wave is required')
        elif a.submit:result=submit_slot(cfg,a.wave,a.runs_root,a.manifest,a.force)
        else:result=plan_wave(cfg,a.wave,a.runs_root,a.force,check=not a.plan)
    except (ValueError,StopIteration) as e:p.error(str(e))
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
