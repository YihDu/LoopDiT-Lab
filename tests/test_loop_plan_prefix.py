"""Tests for prefix_of vs full_rollout semantics and prefix_full_target loss normalization."""
from __future__ import annotations

import pytest
import torch

from loopdit.models.looped_sit import LoopedSiT
from loopdit.objectives.prefix import compute_denoising_loss


def _make_nonzero_loop(scale_rule: str, alpha: float | None) -> LoopedSiT:
    torch.manual_seed(13)
    m = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=2,
        coda_depth=1,
        share_core=True,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        num_heads=4,
        num_classes=10,
        class_dropout_prob=0.0,
        default_scale_scope="sublayer",
        default_scale_rule=scale_rule,
        default_alpha=alpha,
    )
    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in m.parameters():
            if torch.all(p == 0):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
    m.eval()
    return m


def test_budget_dependent_plan_forbids_prefix_reuse_as_standalone():
    m = _make_nonzero_loop("inv_total_rounds", None)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))

    with pytest.raises(ValueError, match="Cannot reuse prefix"):
        m.prefix_of(x, t, y, planned_rounds=4, exit_rounds=(2,), as_standalone_budget=True)

    # Reading prefix of planned K=4 is allowed as a trajectory diagnostic, and differs from standalone full_rollout(2)
    out_pref = m.prefix_of(x, t, y, planned_rounds=4, exit_rounds=(2,), as_standalone_budget=False)
    out_full2 = m.full_rollout(x, t, y, num_rounds=2)
    assert not torch.allclose(out_pref.prefix_predictions[2], out_full2.final_prediction, atol=1e-4)


def test_budget_independent_constant_plan_allows_prefix_reuse_and_matches():
    m = _make_nonzero_loop("constant", 0.5)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))

    out_pref = m.prefix_of(x, t, y, planned_rounds=4, exit_rounds=(2,), as_standalone_budget=True)
    out_full2 = m.full_rollout(x, t, y, num_rounds=2)
    assert torch.allclose(out_pref.prefix_predictions[2], out_full2.final_prediction, atol=1e-6, rtol=1e-6)


def test_prefix_full_target_sum_to_one_and_sum_normalization():
    m = _make_nonzero_loop("constant", 0.5)
    m.train()
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))
    target = torch.randn_like(x)

    out = m.prefix_of(x, t, y, planned_rounds=3, exit_rounds=(1, 2))
    loss_norm, parts_norm = compute_denoising_loss(
        out,
        target,
        prefix_kind="prefix_full_target",
        terminal_weight=1.0,
        prefix_weight=0.5,
        denoising_weight_normalization="sum_to_one",
    )
    expected_norm = (1.0 * parts_norm["loss_terminal"] + 0.5 * parts_norm["loss_prefix"]) / 1.5
    assert abs(loss_norm.item() - expected_norm) < 1e-6

    loss_sum, _ = compute_denoising_loss(
        out,
        target,
        prefix_kind="prefix_full_target",
        terminal_weight=1.0,
        prefix_weight=0.5,
        denoising_weight_normalization="sum",
    )
    expected_sum = 1.0 * parts_norm["loss_terminal"] + 0.5 * parts_norm["loss_prefix"]
    assert abs(loss_sum.item() - expected_sum) < 1e-6

    # Ensure prefix loss retains autograd graph (not detached by diagnostics)
    loss_norm.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.core.parameters())
