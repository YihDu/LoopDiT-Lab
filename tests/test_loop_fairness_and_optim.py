"""CPU tests for Loop-community fairness ledger, truncated BPTT (`grad_visits`), regional grads & core LR scale."""
from __future__ import annotations

from pathlib import Path

import torch

from loopdit.config import load_yaml
from loopdit.models.looped_sit import LoopedSiT
from scripts.compare_configs import compute_analytical_profile, count_model_parameters
from train import build_optimizer, compute_regional_grad_norms


def test_non_embedding_parameter_split_and_sampled_depth_quantiles() -> None:
    vr_cfg = load_yaml(Path("configs/compiled/LOOP-VR.train.yaml"))
    prof = compute_analytical_profile(vr_cfg)
    assert prof["unique_non_embedding_params"] < prof["unique_params"]
    assert prof["embedding_and_head_params"] > 0
    assert prof["train_flops_p50"] <= prof["train_flops_p95"]
    assert prof["train_flops_p95"] > prof["train_flops_per_update"]


def test_truncated_bptt_grad_visits_detaches_prefix_and_prelude() -> None:
    m = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=2,
        coda_depth=1,
        share_core=True,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=48,
        num_heads=4,
    )
    for blk in list(m.prelude) + list(m.core) + list(m.coda):
        torch.nn.init.normal_(blk.adaLN_modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(m.final_layer.adaLN_modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(m.final_layer.linear.weight, std=0.02)

    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.3, 0.7])
    y = torch.tensor([1, 2])
    plan = m.make_plan(num_rounds=4)

    # Only backprop through last 1 core visit: prelude must receive zero token-state gradient
    # (note: cond path still flows to t/y embedders, while prelude block weights have no path from detached state)
    out = m(x, t, y, loop_plan=plan, grad_visits=1)
    loss = (out.final_prediction ** 2).mean()
    loss.backward()

    reg_norms = compute_regional_grad_norms(m)
    assert reg_norms["grad_norm_prelude"] == 0.0
    assert reg_norms["grad_norm_core"] > 0.0
    assert reg_norms["grad_norm_coda"] > 0.0


def test_core_output_lr_scale_builds_compensated_weight_decay_groups() -> None:
    m = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=2,
        coda_depth=1,
        share_core=True,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=48,
        num_heads=4,
    )
    tr_cfg = {
        "learning_rate": 1e-4,
        "betas": [0.9, 0.999],
        "weight_decay": 0.02,
        "epsilon": 1e-8,
        "core_output_lr_scale": 0.5,
    }
    opt = build_optimizer(m, m, tr_cfg)
    assert len(opt.param_groups) == 2
    g0, g1 = opt.param_groups
    assert abs(g0["lr"] - 1e-4) < 1e-12
    assert abs(g1["lr"] - 5e-5) < 1e-12
    # lr * weight_decay product preserved across groups
    assert abs(g0["lr"] * g0["weight_decay"] - g1["lr"] * g1["weight_decay"]) < 1e-12
    counts = count_model_parameters(m)
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == counts["unique_params"]
