"""Tests for Dense parity and R=1 parity using NON-ZERO fixtures (avoiding adaLN-Zero false positives)."""
from __future__ import annotations

import torch

from loopdit.models.looped_sit import LoopedSiT, copy_weights_from_dense_sit
from models.sit import SiT


def _make_nonzero_dense_sit(depth: int = 4, hidden_size: int = 32, seed: int = 7) -> SiT:
    torch.manual_seed(seed)
    m = SiT(
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=4,
        num_classes=10,
        class_dropout_prob=0.1,
        alignment_enabled=False,
    )
    # Perturb zero-initialized adaLN & final_layer weights so outputs and gradients are strictly non-zero.
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in m.parameters():
            if torch.all(p == 0):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))
    return m


def test_dense_parity_forward_and_gradients():
    dense_ref = _make_nonzero_dense_sit(depth=4)
    dense_new = LoopedSiT(
        topology_kind="dense",
        depth=4,
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        num_heads=4,
        num_classes=10,
        class_dropout_prob=0.1,
    )
    copy_weights_from_dense_sit(dense_new, dense_ref)

    torch.manual_seed(99)
    x = torch.randn(3, 4, 8, 8, requires_grad=True)
    x_clone = x.detach().clone().requires_grad_(True)
    t = torch.rand(3)
    y = torch.randint(0, 10, (3,))
    drop = torch.tensor([True, False, False])

    out_ref, _ = dense_ref(x, t, y, force_drop_ids=drop)
    out_new = dense_new(x_clone, t, y, num_rounds=1, force_drop_ids=drop).final_prediction

    assert out_ref.abs().max().item() > 1e-3, "Fixture must be non-zero"
    assert torch.allclose(out_ref, out_new, atol=1e-6, rtol=1e-6)

    target = torch.randn_like(out_ref)
    ((out_ref - target) ** 2).mean().backward()
    ((out_new - target) ** 2).mean().backward()

    assert torch.allclose(x.grad, x_clone.grad, atol=1e-6, rtol=1e-6)
    for (n1, p1), (n2, p2) in zip(dense_ref.blocks.named_parameters(), dense_new.prelude.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-6)


def test_r1_parity_alpha1_and_alpha05_no_silent_override():
    dense_4 = _make_nonzero_dense_sit(depth=4)
    loop_a1 = LoopedSiT(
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
        class_dropout_prob=0.1,
        default_scale_scope="sublayer",
        default_scale_rule="constant",
        default_alpha=1.0,
    )
    copy_weights_from_dense_sit(loop_a1, dense_4)

    loop_a05 = LoopedSiT(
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
        class_dropout_prob=0.1,
        default_scale_scope="sublayer",
        default_scale_rule="constant",
        default_alpha=0.5,
    )
    copy_weights_from_dense_sit(loop_a05, dense_4)

    torch.manual_seed(11)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))
    drop = torch.tensor([False, True])

    # 1. alpha=1.0 matches 4-block dense SiT exactly
    out_dense, _ = dense_4(x, t, y, force_drop_ids=drop)
    out_loop_a1 = loop_a1(x, t, y, num_rounds=1, force_drop_ids=drop).final_prediction
    assert torch.allclose(out_dense, out_loop_a1, atol=1e-6, rtol=1e-6)

    # 2. alpha=0.5 must NOT silently revert to alpha=1.0 at R=1; it must match manual 0.5-scaled core unroll
    out_loop_a05 = loop_a05(x, t, y, num_rounds=1, force_drop_ids=drop).final_prediction
    assert not torch.allclose(out_dense, out_loop_a05, atol=1e-4)

    with torch.no_grad():
        h = dense_4.x_embedder(x) + dense_4.pos_embed
        c = dense_4.t_embedder(t) + dense_4.y_embedder(y, dense_4.training, force_drop_ids=drop)
        h = dense_4.blocks[0](h, c)
        h = dense_4.blocks[1](h, c, residual_scale_attn=0.5, residual_scale_mlp=0.5)
        h = dense_4.blocks[2](h, c, residual_scale_attn=0.5, residual_scale_mlp=0.5)
        h = dense_4.blocks[3](h, c)
        manual_a05 = dense_4.unpatchify(dense_4.final_layer(h, c))
    assert torch.allclose(out_loop_a05, manual_a05, atol=1e-6, rtol=1e-6)
