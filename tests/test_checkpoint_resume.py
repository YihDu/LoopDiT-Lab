"""Tests for atomic checkpointing, exact resume (grad_accum > 1), and Single vs 2-rank CPU gloo DDP."""
from __future__ import annotations

import copy
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loopdit.config import load_yaml
from loopdit.training.checkpoint import COMPLETED_MARKER, is_checkpoint_complete, load_checkpoint
from train import run_training

ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_loop_cfg(global_bs: int = 8) -> dict:
    cfg = copy.deepcopy(load_yaml(ROOT / "configs/base_setting.yaml"))
    cfg["data"]["latent_shape"] = [4, 8, 8]
    cfg["data"]["stored_shape"] = [4, 8, 8]
    cfg["model"]["hidden_size"] = 32
    cfg["model"]["final_hidden_size"] = 32
    cfg["model"]["num_heads"] = 4
    cfg["model"]["num_classes"] = 10
    cfg["model"]["topology"] = {
        "kind": "sandwich",
        "prelude": 1,
        "core": 1,
        "coda": 1,
        "share_core": True,
    }
    cfg["model"]["residual"] = {
        "scope": "sublayer",
        "apply_to": "core_attention_and_ffn",
        "rule": "inv_total_rounds",
        "alpha": None,
    }
    cfg["loop_train"]["distribution"] = "uniform_discrete"
    cfg["loop_train"]["values"] = [1, 2, 3]
    cfg["inference"]["candidate_depths"] = [1, 2, 3]
    cfg["training"]["precision"] = "fp32"
    cfg["training"]["global_batch_size"] = global_bs
    cfg["training"]["learning_rate"] = 1e-3
    cfg["training"]["ema_decay"] = 0.9
    cfg["training"]["seed"] = 42
    return cfg


def test_continuous_vs_resumed_training_with_grad_accum(tmp_path: Path):
    cfg = _make_tiny_loop_cfg(global_bs=8)

    # Continuous 4 steps with grad_accum=2, per_device_bs=4
    res_cont = run_training(
        cfg,
        output_dir=tmp_path / "continuous",
        max_steps=4,
        device="cpu",
        per_device_batch_size=4,
        grad_accumulation_steps=2,
        save_every=2,
        synthetic=True,
        synthetic_samples=64,
    )

    ckpt_step2 = tmp_path / "continuous" / "ckpt_step_0000002"
    assert is_checkpoint_complete(ckpt_step2)

    # Resume from step 2 -> step 4
    res_resumed = run_training(
        cfg,
        output_dir=tmp_path / "resumed",
        max_steps=4,
        device="cpu",
        per_device_batch_size=4,
        grad_accumulation_steps=2,
        save_every=0,
        resume_from=ckpt_step2,
        synthetic=True,
        synthetic_samples=64,
    )

    assert res_cont["cost_ledger"]["seen_samples"] == res_resumed["cost_ledger"]["seen_samples"] == 32
    assert res_cont["cost_ledger"]["optimizer_updates"] == res_resumed["cost_ledger"]["optimizer_updates"] == 4
    assert res_cont["cost_ledger"]["estimated_total_train_flops"] == res_resumed["cost_ledger"]["estimated_total_train_flops"]

    for (n1, p1), (n2, p2) in zip(res_cont["model"].named_parameters(), res_resumed["model"].named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"Model mismatch after resume at {n1}"
    for (n1, p1), (n2, p2) in zip(
        res_cont["ema"].eval_model().named_parameters(),
        res_resumed["ema"].eval_model().named_parameters(),
    ):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6), f"EMA mismatch after resume at {n1}"

    # Verify missing COMPLETED marker is rejected
    (ckpt_step2 / COMPLETED_MARKER).unlink()
    assert not is_checkpoint_complete(ckpt_step2)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        load_checkpoint(ckpt_step2, require_completed=True)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int, cfg: dict, out_dir_str: str, ret_dict) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        res = run_training(
            cfg,
            output_dir=Path(out_dir_str),
            max_steps=3,
            device="cpu",
            per_device_batch_size=4,
            grad_accumulation_steps=1,
            save_every=0,
            synthetic=True,
            synthetic_samples=64,
        )
        ret_dict[rank] = {
            "num_rounds": res["last_metrics"]["num_rounds"],
            "seen_samples": res["cost_ledger"]["seen_samples"],
            "model_norm": float(sum(p.detach().float().norm().item() for p in res["model"].parameters())),
            "ema_norm": float(sum(p.detach().float().norm().item() for p in res["ema"].eval_model().parameters())),
        }
    finally:
        dist.destroy_process_group()


def test_ddp_2rank_cpu_gloo_synchronization(tmp_path: Path):
    cfg = _make_tiny_loop_cfg(global_bs=8)
    port = _find_free_port()
    manager = mp.Manager()
    ret = manager.dict()
    mp.spawn(_ddp_worker, args=(2, port, cfg, str(tmp_path / "ddp"), ret), nprocs=2, join=True)

    assert 0 in ret and 1 in ret
    # Both ranks must sample the exact same R, see the same global samples, and stay synchronized in model & EMA.
    assert ret[0]["num_rounds"] == ret[1]["num_rounds"]
    assert ret[0]["seen_samples"] == ret[1]["seen_samples"] == 24
    assert abs(ret[0]["model_norm"] - ret[1]["model_norm"]) < 1e-5
    assert abs(ret[0]["ema_norm"] - ret[1]["ema_norm"]) < 1e-5
