"""Canonical campaign artifacts; only complete, local checkpoints may be pruned."""
from __future__ import annotations
import json
import os
import re
import shutil
from pathlib import Path

SCHEMA = 'loopdit_campaign_v1'

def component(value):
    value = str(value)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value) or value in {'.', '..'}:
        raise ValueError(f'Unsafe path component: {value!r}')
    return value

def run_dir(root, campaign, wave, arm, seed):
    if int(seed) < 0:
        raise ValueError('seed must be nonnegative')
    return Path(root) / component(campaign) / component(wave) / component(arm) / f'seed_{int(seed)}'

def checkpoint_dir(run, step):
    if int(step) < 0:
        raise ValueError('step must be nonnegative')
    return Path(run) / 'checkpoints' / f'ckpt_step_{int(step):07d}'

def eval_dir(run, preset, step):
    if int(step) < 0:
        raise ValueError('step must be nonnegative')
    return Path(run) / 'eval' / f'{component(preset)}_step_{int(step):07d}'

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)

def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default

def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []

def completed_checkpoints(run):
    root = Path(run) / 'checkpoints'
    if Path(run).is_symlink() or root.is_symlink():
        raise ValueError('Checkpoint root must not be a symlink')
    return sorted((p for p in root.glob('ckpt_step_*') if re.fullmatch(r'ckpt_step_\d{7,}', p.name)
                   and not p.is_symlink() and (p / 'COMPLETED').is_file()
                   and not (p / 'COMPLETED').is_symlink() and (p / 'checkpoint.pt').is_file()
                   and not (p / 'checkpoint.pt').is_symlink()), key=lambda p: int(p.name[10:]))

def latest_checkpoint(run):
    paths = completed_checkpoints(run)
    return paths[-1] if paths else None

def retain_checkpoints(run, milestones=None, best_steps=(), dry_run=True):
    paths = completed_checkpoints(run)
    if milestones is None:
        manifest = read_json(Path(run) / 'run_manifest.json', {})
        milestones = manifest.get('milestone_steps', ()) if isinstance(manifest, dict) else ()
    keep = set(map(int, milestones)) | set(map(int, best_steps))
    if paths:
        keep.add(int(paths[-1].name[10:]))
    stale = [p for p in paths if int(p.name[10:]) not in keep]
    if not dry_run:
        for p in stale:
            shutil.rmtree(p)
    return stale

def validate_manifest(row):
    for key in ('campaign_id', 'wave_id', 'arm_id'):
        component(row[key])
    if row.get('schema_version') != SCHEMA or int(row['seed']) < 0:
        raise ValueError('Invalid manifest schema/seed')
    for key in ('gpus_per_run', 'nodes', 'gpus_per_node', 'per_gpu_batch_size', 'grad_accum_steps', 'global_batch_size'):
        if not isinstance(row[key], int) or row[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if row['nodes'] * row['gpus_per_node'] != row['gpus_per_run']:
        raise ValueError('GPU topology mismatch')
    if row['gpus_per_run'] * row['per_gpu_batch_size'] * row['grad_accum_steps'] != row['global_batch_size']:
        raise ValueError('Global batch mismatch')
    if row.get('status') not in {'planned', 'running', 'completed', 'failed'}:
        raise ValueError('Invalid run status')
    return row

def build_manifest(campaign, wave, job, seed, **extra):
    return validate_manifest(dict(job, schema_version=SCHEMA, campaign_id=campaign, wave_id=wave,
                                  seed=int(seed), status='planned', **extra))

def build_eval_summary(preset, step, rows):
    return validate_eval_summary(dict(schema_version=SCHEMA, preset=component(preset), checkpoint_step=int(step),
                                     status='completed', num_depths=len(rows), records=rows))

def validate_eval_summary(row):
    if row.get('schema_version') != SCHEMA or row['checkpoint_step'] < 0 or row['num_depths'] != len(row['records']):
        raise ValueError('Invalid evaluation summary')
    component(row['preset'])
    return row

def validate_train_metric(row):
    if not isinstance(row.get('step'), int) or row['step'] < 0:
        raise ValueError('Invalid metric step')
    return row


def exclusive_lock(path, *, blocking=False):
    """Process lock for local/shared-filesystem writers."""
    from contextlib import contextmanager
    import fcntl

    @contextmanager
    def locked():
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with path_obj.open('a') as handle:
            flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(handle, flags)
            except BlockingIOError as error:
                raise ValueError(f'Another writer holds {path_obj}') from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    return locked()


def build_train_metric(step, **values):
    return validate_train_metric(dict(values, step=int(step)))
