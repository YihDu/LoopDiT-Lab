"""CPU tests for modern_sit primitives (RMSNorm, SwiGLU, 2D-RoPE, QK-Norm) alongside classic_sit."""
from __future__ import annotations

import torch

from loopdit.models.looped_sit import LoopedSiT
from models.sit import RMSNorm, SwiGLUMlp, apply_2d_rope, build_2d_rope_cache


def test_2d_rope_preserves_norm_and_rotates_nontrivially() -> None:
    cos, sin = build_2d_rope_cache(grid_size=4, head_dim=16)
    q = torch.randn(2, 3, 16, 16)
    k = torch.randn(2, 3, 16, 16)
    qr, kr = apply_2d_rope(q, k, cos, sin)
    # Axial rotation is an isometry: per-token L2 norms are preserved
    assert torch.allclose(q.norm(dim=-1), qr.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), kr.norm(dim=-1), atol=1e-5)
    # Non-origin patches must change
    assert not torch.allclose(q[:, :, 1:], qr[:, :, 1:], atol=1e-4)


def test_modern_sit_forward_backward_finite_and_parameter_matched() -> None:
    classic = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=2,
        coda_depth=1,
        share_core=True,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        num_heads=4,
        norm_type="layernorm",
        ffn_type="gelu",
        pos_embed_type="sincos_2d",
        qk_norm=False,
    )
    modern = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=2,
        coda_depth=1,
        share_core=True,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        num_heads=4,
        norm_type="rmsnorm",
        ffn_type="swiglu",
        pos_embed_type="rope_2d",
        qk_norm=True,
    )
    # Non-zero AdaLN weights so gradients flow through all sublayers
    for m in (classic, modern):
        for blk in list(m.prelude) + list(m.core) + list(m.coda):
            torch.nn.init.normal_(blk.adaLN_modulation[-1].weight, std=0.02)
        torch.nn.init.normal_(m.final_layer.linear.weight, std=0.02)

    p_classic = sum(p.numel() for p in classic.parameters())
    p_modern = sum(p.numel() for p in modern.parameters())
    # SwiGLU 2/3 hidden rounding keeps total parameters within ~2% of classic GELU MLP
    assert abs(p_modern - p_classic) / p_classic < 0.03

    x = torch.randn(2, 4, 8, 8, requires_grad=True)
    t = torch.tensor([0.25, 0.75])
    y = torch.tensor([3, 7])
    out = modern.full_rollout(x, t, y, num_rounds=3)
    loss = (out.final_prediction ** 2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(isinstance(b.mlp, SwiGLUMlp) and isinstance(b.norm1, RMSNorm) for b in modern.core)
