"""CPU tests for Q1-Q3 atomic loop primitives (sharing, loop cond, adaptive gate, reinjection, supervision)."""
from __future__ import annotations

import torch

from loopdit.models.looped_sit import LoopedSiT
from loopdit.objectives.prefix import compute_denoising_loss


def _unfreeze_backbone_for_test(m: LoopedSiT) -> None:
    g = torch.Generator(device="cpu").manual_seed(123)
    for blk in list(m.prelude) + list(m.core) + list(m.coda):
        blk.adaLN_modulation[-1].weight.data.copy_(
            torch.randn(blk.adaLN_modulation[-1].weight.shape, generator=g) * 0.02
        )
    m.final_layer.adaLN_modulation[-1].weight.data.copy_(
        torch.randn(m.final_layer.adaLN_modulation[-1].weight.shape, generator=g) * 0.02
    )
    m.final_layer.linear.weight.data.copy_(
        torch.randn(m.final_layer.linear.weight.shape, generator=g) * 0.02
    )


def test_zero_init_neutrality_and_grad_flow_for_gate_cond_and_reinjection() -> None:
    torch.manual_seed(7)
    base = LoopedSiT(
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
        default_alpha=0.5,
    )
    torch.manual_seed(7)
    aug = LoopedSiT(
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
        default_alpha=0.5,
        adaptive_gate=True,
        loop_condition_kind="round_sinusoidal",
        input_reinjection="add",
    )
    _unfreeze_backbone_for_test(base)
    _unfreeze_backbone_for_test(aug)
    base.eval()
    aug.eval()

    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.2, 0.8])
    y = torch.tensor([1, 5])

    out_base = base.full_rollout(x, t, y, num_rounds=3, record_trace=True)
    out_aug = aug.full_rollout(x, t, y, num_rounds=3, record_trace=True)
    # Exact step-0 neutrality (gate==1.0, loop_cond==0.0, reinject==0.0)
    assert torch.allclose(out_base.final_prediction, out_aug.final_prediction, atol=1e-6)
    assert abs(out_aug.trace_metadata["round_traces"][0]["gate_attn_mean"] - 1.0) < 1e-6

    loss = (out_aug.final_prediction ** 2).mean()
    loss.backward()
    assert aug.adaptive_gate_module is not None
    assert aug.adaptive_gate_module.net[3].weight.grad is not None
    assert aug.adaptive_gate_module.net[3].weight.grad.abs().sum() > 0
    assert aug.loop_cond_embedder is not None
    assert aug.loop_cond_embedder.mlp[2].weight.grad is not None
    assert aug.loop_cond_embedder.mlp[2].weight.grad.abs().sum() > 0
    assert aug.reinject_proj is not None
    assert aug.reinject_proj.weight.grad is not None
    assert aug.reinject_proj.weight.grad.abs().sum() > 0


def test_per_visit_specialization_extrapolates_beyond_visit_capacity() -> None:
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
        visit_capacity=3,
        adaln_per_visit=True,
        norm_per_visit=True,
    )
    assert m.visit_adaln is not None
    for v_list in m.visit_adaln:
        for mod in v_list:
            torch.nn.init.normal_(mod[-1].weight, std=0.02)
    torch.nn.init.normal_(m.final_layer.adaLN_modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(m.final_layer.linear.weight, std=0.02)

    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.3, 0.7])
    y = torch.tensor([2, 4])
    # Extrapolate to K=5 (> visit_capacity=3) without index error
    out = m.full_rollout(x, t, y, num_rounds=5)
    loss = (out.final_prediction ** 2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert m.visit_norms is not None
    assert m.visit_norms[0][0][0].weight.grad is not None


def test_trajectory_and_self_distillation_supervision_objectives() -> None:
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
    _unfreeze_backbone_for_test(m)
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.4, 0.6])
    y = torch.tensor([0, 9])
    target = torch.randn(2, 4, 8, 8)

    plan = m.make_plan(num_rounds=3, requested_prefix_rounds=(1, 2))
    out = m(x, t, y, loop_plan=plan, record_initial_readout=True)
    # 1 initial + 2 prefixes + 1 final = 4 readout calls
    assert out.cost_events["readout_calls"] == 4
    assert out.initial_prediction is not None

    loss_traj, m_traj = compute_denoising_loss(
        out,
        target,
        prefix_kind="depth_trajectory",
        terminal_weight=1.0,
        prefix_weight=0.5,
        denoising_weight_normalization="sum_to_one",
    )
    assert torch.isfinite(loss_traj)
    assert "loss_prefix_r1" in m_traj and "loss_prefix_r2" in m_traj

    loss_sd, m_sd = compute_denoising_loss(
        out,
        target,
        prefix_kind="intra_loop_self_distill",
        terminal_weight=1.0,
        prefix_weight=0.5,
        denoising_weight_normalization="sum_to_one",
    )
    assert torch.isfinite(loss_sd)
    assert m_sd["loss_prefix"] >= 0.0
