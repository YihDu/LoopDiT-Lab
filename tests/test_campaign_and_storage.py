"""CPU campaign contracts: resource scheduling, actual training layout and private sync."""
import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import yaml
from loopdit.storage.layout import *
from scripts.compile_atlas import compile_atlas
from scripts.publish_results import publish_results
from scripts.run_wave import load_campaign, plan_wave, approve_gate, check_gate, submit_slot, ROOT
from scripts.collect_results import collect_results
from scripts.sync_hf import selected_files, sync
from scripts.campaign_worker import resolve_config, work


def fixture_run(tmp_path, status='completed'):
    cfg=load_campaign();wave=cfg['waves'][0];job=wave['jobs'][0]
    path=run_dir(tmp_path,cfg['campaign_id'],wave['id'],job['arm_id'],job['seed'])
    row=build_manifest(cfg['campaign_id'],wave['id'],job,job['seed']);row['status']=status
    atomic_json(path/'run_manifest.json',row)
    return cfg,wave,job,path

def make_checkpoint(run,step,complete=True):
    p=checkpoint_dir(run,step);p.mkdir(parents=True)
    (p/'checkpoint.pt').write_bytes(b'optimizer-containing payload')
    (p/'ema.pt').write_bytes(b'lightweight EMA')
    if complete:(p/'COMPLETED').write_text('{}')
    return p

def test_compile_all_25(tmp_path):
    rows=compile_atlas(output=tmp_path)
    assert len(rows)==25
    registry=read_jsonl(tmp_path/'ATLAS_REGISTRY.jsonl')
    assert len(registry)==25
    for entry in registry:
        assert Path(entry['train_config_path']).is_file()
        assert all(Path(e['config_path']).is_file() for e in entry['eval_configs'])
    assert len(list(tmp_path.glob('*.eval.*.yaml')))>25

def test_waves_and_budget():
    cfg=load_campaign();assert len(cfg['waves'])==5
    for i,wave in enumerate(cfg['waves']):
        assert wave['depends_on']==([] if i==0 else [cfg['waves'][i-1]['id']])
        for job in wave['jobs']:
            assert job['gpus_per_run']*job['per_gpu_batch_size']*job['grad_accum_steps']==256
            if i>=3:
                assert (job['nodes'],job['gpus_per_node'])==(2,8)
                assert job['milestone_steps']==[100000,200000,400000,800000]
    assert all(j['train_steps']==0 for j in cfg['waves'][2]['jobs'])

@pytest.mark.parametrize('mutation',['batch','dag','overbook'])
def test_invalid_manifest(tmp_path,mutation):
    cfg=load_campaign()
    if mutation=='batch':cfg['waves'][0]['jobs'][0]['global_batch_size']=255
    elif mutation=='dag':cfg['waves'][0]['depends_on']=[cfg['waves'][1]['id']]
    else:cfg['waves'][0]['jobs'][3]['slot']=0
    p=tmp_path/'waves.yaml';p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):load_campaign(p)

def test_gate_and_dry_plan(tmp_path):
    cfg=load_campaign();wid=cfg['waves'][1]['id']
    with pytest.raises(ValueError,match='not passed'):plan_wave(cfg,wid,tmp_path)
    assert len(plan_wave(cfg,wid,tmp_path,force=True))==10
    assert len(plan_wave(cfg,wid,tmp_path,check=False))==10
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError,match='Incomplete'):approve_gate(tmp_path,cfg,cfg['waves'][0]['id'],'reviewed')
    for job in cfg['waves'][0]['jobs']:
        rdir=run_dir(tmp_path,cfg['campaign_id'],cfg['waves'][0]['id'],job['arm_id'],job['seed'])
        row=build_manifest(cfg['campaign_id'],cfg['waves'][0]['id'],job,job['seed']);row['status']='completed'
        atomic_json(rdir/'run_manifest.json',row)
    with pytest.raises(ValueError,match='finite FID'):approve_gate(tmp_path,cfg,cfg['waves'][0]['id'],'missing evals')
    for job in cfg['waves'][0]['jobs']:
        rdir=run_dir(tmp_path,cfg['campaign_id'],cfg['waves'][0]['id'],job['arm_id'],job['seed'])
        for step in job['milestone_steps']:
            for preset in job['eval_presets']:
                atomic_json(
                    eval_dir(rdir,preset,step)/'eval_summary.json',
                    build_eval_summary(preset,step,[{'K':1,'preset':preset,'metrics':{'status':'evaluated','fid':11.5}}]),
                )
    approve_gate(tmp_path,cfg,cfg['waves'][0]['id'],'paired FID and crossover reviewed')
    assert len(plan_wave(cfg,wid,tmp_path))==10
    collect_results(tmp_path,cfg['campaign_id'])
    assert check_gate(tmp_path,cfg['campaign_id'],cfg['waves'][0]['id'])['status']=='passed'

def test_completed_retention_and_symlinks(tmp_path):
    for step in [1,2,3,4,5]:make_checkpoint(tmp_path,step)
    incomplete=make_checkpoint(tmp_path,6,False)
    assert latest_checkpoint(tmp_path)==checkpoint_dir(tmp_path,5)
    assert retain_checkpoints(tmp_path,[1],[3])==[checkpoint_dir(tmp_path,2),checkpoint_dir(tmp_path,4)]
    assert checkpoint_dir(tmp_path,2).exists()
    retain_checkpoints(tmp_path,[1],[3],dry_run=False)
    assert not checkpoint_dir(tmp_path,2).exists() and incomplete.exists()
    external=tmp_path/'external';external.mkdir();(external/'COMPLETED').touch();(external/'checkpoint.pt').touch()
    checkpoint_dir(tmp_path,7).symlink_to(external,target_is_directory=True)
    assert latest_checkpoint(tmp_path)==checkpoint_dir(tmp_path,5)
    assert external.exists()
    # Default milestones=None reads milestone_steps from run_manifest.json automatically
    cfg_r=load_campaign();j_r=cfg_r['waves'][0]['jobs'][0]
    m_r=build_manifest(cfg_r['campaign_id'],cfg_r['waves'][0]['id'],j_r,j_r['seed']);m_r['milestone_steps']=[1,3]
    atomic_json(tmp_path/'run_manifest.json',m_r)
    assert retain_checkpoints(tmp_path,dry_run=True)==[]

@pytest.mark.parametrize('bad',['../escape','/tmp','a/b','..',''])
def test_path_safety(tmp_path,bad):
    with pytest.raises(ValueError):run_dir(tmp_path,bad,'wave','arm',42)

def test_aggregation_and_export(tmp_path):
    cfg,wave,job,run=fixture_run(tmp_path)
    (run/'train_metrics.jsonl').write_text('{"step":25000,"loss_total":0.45}\n{"step":100000,"loss_total":0.2}\n')
    ev_early=eval_dir(run,'unguided_ode50',25000)
    atomic_json(ev_early/'eval_summary.json',build_eval_summary('unguided_ode50',25000,[{'K':1,'preset':'unguided_ode50','metrics':{'status':'evaluated','fid':18.7}}]))
    ev=eval_dir(run,'unguided_ode50',100000)
    atomic_json(ev/'eval_summary.json',build_eval_summary('unguided_ode50',100000,[{'K':1,'preset':'unguided_ode50','metrics':{'status':'evaluated','fid':12.3}}]))
    rows=collect_results(tmp_path,cfg['campaign_id'],tmp_path/'studies')
    assert rows[0]['last_metrics']['step']==100000
    csv_txt=(tmp_path/cfg['campaign_id']/'index/results_table.csv').read_text()
    assert ',25000,0.45,' in csv_txt and ',100000,0.2,' in csv_txt
    assert '12.3' in csv_txt and '18.7' in csv_txt
    assert read_jsonl(tmp_path/'studies/index.jsonl')[0]['study_id']==cfg['campaign_id']
    assert check_gate(tmp_path,cfg['campaign_id'],wave['id'])['status']=='pending'


def test_publish_results_end_to_end_pipeline(tmp_path):
    cfg, wave, job, run = fixture_run(tmp_path)
    (run / 'train_metrics.jsonl').write_text('{"step":100000,"loss_total":0.21}\n')
    ev = eval_dir(run, 'unguided_ode50', 100000)
    atomic_json(
        ev / 'eval_summary.json',
        build_eval_summary('unguided_ode50', 100000, [{'K': 1, 'preset': 'unguided_ode50', 'metrics': {'status': 'evaluated', 'fid': 9.8}}]),
    )
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True)
    site_out = tmp_path / 'dashboard.json'
    studies_out = tmp_path / 'studies'
    res = publish_results(
        runs_root=tmp_path,
        campaign=cfg['campaign_id'],
        repo_root=ROOT,
        studies_dir=studies_out,
        site_output=site_out,
        hf_repo='YihDu/LoopDiT-Lab-runs',
        hf_mode='metadata',
        dry_run=False,
        hf_api=api,
    )
    assert res['collected_runs'] == 1
    assert res['hf_repo'] == 'YihDu/LoopDiT-Lab-runs'
    api.create_repo.assert_called_once_with(repo_id='YihDu/LoopDiT-Lab-runs', repo_type='model', private=True, exist_ok=True)
    assert site_out.is_file()
    assert read_jsonl(studies_out / cfg['campaign_id'] / 'runs.jsonl')[0]['arm_id'] == job['arm_id']

def test_sync_private_incremental_and_modes(tmp_path):
    cfg,wave,job,run=fixture_run(tmp_path)
    root=tmp_path/cfg['campaign_id']; cp=make_checkpoint(run,25000);make_checkpoint(run,123)
    make_checkpoint(run,50000,False)
    (root/'token.json').write_text('never upload');(root/'.env').write_text('never upload')
    api=Mock();api.repo_info.return_value=SimpleNamespace(private=True)
    result=sync(root,dry_run=True,api=api)
    assert not api.mock_calls and not (root/'hf_sync_state.json').exists()
    assert not any('checkpoint' in p for p in result['upload'])
    sync(root,api=api)
    api.create_repo.assert_called_once_with(repo_id='YihDu/LoopDiT-Lab-runs',repo_type='model',private=True,exist_ok=True)
    api.upload_file.reset_mock();assert sync(root,api=api)['uploaded']==[];api.upload_file.assert_not_called()
    milestone=selected_files(root,'milestones');assert cp/'ema.pt' in milestone and cp/'checkpoint.pt' not in milestone
    assert cp/'checkpoint.pt' in selected_files(root,'milestones',True)
    full=selected_files(root,'full');assert cp/'checkpoint.pt' in full
    assert all(p.name not in {'token.json','.env','hf_sync_state.json'} for p in full)
    assert not any('0000123' in str(p) for p in milestone)
    assert not any('0050000' in str(p) for p in full)

def test_public_repo_refused(tmp_path):
    api=Mock();api.repo_info.return_value=SimpleNamespace(private=False)
    with pytest.raises(ValueError,match='not private'):sync(tmp_path,api=api)
    api.upload_file.assert_not_called()
    assert not (tmp_path/'hf_sync_state.json').exists()

def test_failed_upload_not_recorded(tmp_path):
    api=Mock();api.repo_info.return_value=SimpleNamespace(private=True);api.upload_file.side_effect=RuntimeError('offline')
    with pytest.raises(RuntimeError):sync(tmp_path,api=api)
    assert not (tmp_path/'hf_sync_state.json').exists()

def test_worker_dry_run_no_writes_and_roadmap_block(tmp_path):
    cfg=load_campaign();wave=cfg['waves'][0];job=wave['jobs'][0]
    result=work('train',cfg,wave['id'],job,tmp_path,dry_run=True)
    assert result['global_batch_size']==256 and not list(tmp_path.iterdir())
    with pytest.raises(ValueError,match='placeholder'):resolve_config(cfg,cfg['waves'][4]['id'],cfg['waves'][4]['jobs'][0],tmp_path)

def test_submit_one_slot_and_reservation(tmp_path,monkeypatch):
    cfg=load_campaign();wave=cfg['waves'][0];calls=[]
    monkeypatch.setattr('scripts.run_wave.subprocess.run',lambda args,**kw:calls.append(args))
    out=submit_slot(cfg,wave['id'],tmp_path,ROOT/'configs/waves_16gpu.yaml')
    assert len(out)==3 and len(calls)==3
    assert all(args[-1]=='--submit' for args in calls)
    script=(tmp_path/cfg['campaign_id']/wave['id']/'submit_BASE-D12.sh').read_text()
    assert '#SBATCH --gpus-per-task=nvidia.com/gpu:8' in script
    assert '#SBATCH --gpus-per-node=' not in script
    with pytest.raises(ValueError,match='reservation'):submit_slot(cfg,wave['id'],tmp_path,ROOT/'configs/waves_16gpu.yaml')

def test_shell_dry_run_without_cluster():
    result=subprocess.run(['bash',str(ROOT/'jobs/loopdit_lab/submit_kjob.sh'),str(ROOT/'jobs/loopdit_lab/entry_train_ngpu.sh'),'--dry-run'],capture_output=True,text=True,check=True)
    assert 'kubectl kjob create slurm --profile slurm-profile' in result.stdout

def test_training_writes_canonical_milestones(tmp_path):
    from test_checkpoint_resume import _make_tiny_loop_cfg
    from train import run_training
    cfg=_make_tiny_loop_cfg()
    run_training(cfg,output_dir=tmp_path,max_steps=3,device='cpu',synthetic=True,
                 milestone_steps=[1,3],checkpoint_root=tmp_path/'checkpoints',metrics_path=tmp_path/'train_metrics.jsonl')
    assert [int(p.name[10:]) for p in completed_checkpoints(tmp_path)]==[1,3]
    assert len(read_jsonl(tmp_path/'train_metrics.jsonl'))==3
    assert not (tmp_path/'train_log.jsonl').exists()

def test_concurrent_submission_lock(tmp_path):
    cfg=load_campaign()
    with exclusive_lock(tmp_path/cfg['campaign_id']/'.submission.lock'):
        with pytest.raises(ValueError,match='Another writer'):
            submit_slot(cfg,cfg['waves'][0]['id'],tmp_path,ROOT/'configs/waves_16gpu.yaml')

def test_worker_train_resume_and_idempotence(tmp_path,monkeypatch):
    import torch
    import train
    import scripts.campaign_worker as worker
    cfg=load_campaign();wave=cfg['waves'][0];job=copy.deepcopy(wave['jobs'][0])
    job.update(gpus_per_run=1,nodes=1,gpus_per_node=1,per_gpu_batch_size=256,train_steps=3,milestone_steps=[1,3])
    run=run_dir(tmp_path,cfg['campaign_id'],wave['id'],job['arm_id'],job['seed'])
    cp=make_checkpoint(run,1)
    torch.save({'ema':{},'step':1},cp/'checkpoint.pt')
    (run/'train_metrics.jsonl').write_text('{"step":1}\n{"step":2}\n')
    calls=[]
    def fake_train(config,**kw):
        calls.append(kw)
        assert kw['resume_from']==cp
        assert read_jsonl(run/'train_metrics.jsonl')==[{'step':1}]
        end=make_checkpoint(run,3);torch.save({'ema':{},'step':3},end/'checkpoint.pt')
    monkeypatch.setattr(train,'run_training',fake_train)
    monkeypatch.setattr(worker,'evaluation',lambda *args:None)
    worker.work('train',cfg,wave['id'],job,tmp_path,device='cpu')
    assert read_json(run/'run_manifest.json')['status']=='completed'
    worker.work('train',cfg,wave['id'],job,tmp_path,device='cpu')
    assert len(calls)==1
