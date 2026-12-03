"""Tests for true weight sharing: shared core gradient == sum of unrolled copy gradients."""
from __future__ import annotations

import copy

import torch

from loopdit.models.looped_sit import LoopedSiT


def _init_nonzero(model: LoopedSiT, seed: int = 21) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if torch.all(p == 0):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))


def test_shared_core_gradient_equals_sum_of_unrolled_copies():
    torch.manual_seed(3)
    looped = LoopedSiT(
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
        default_scale_rule="inv_total_rounds",
        default_alpha=None,
    )
    _init_nonzero(looped)

    # Parameter count does not grow with R.
    n_params_before = sum(p.numel() for p in looped.parameters())

    R = 3
    alpha = 1.0 / R
    torch.manual_seed(55)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))
    target = torch.randn_like(x)

    out_shared = looped.full_rollout(x, t, y, num_rounds=R).final_prediction
    assert sum(p.numel() for p in looped.parameters()) == n_params_before
    loss_shared = ((out_shared - target) ** 2).mean()
    loss_shared.backward()

    # Build unrolled explicit copies of core with identical initial weights
    unrolled_prelude = copy.deepcopy(looped.prelude)
    unrolled_cores = torch.nn.ModuleList([copy.deepcopy(looped.core) for _ in range(R)])
    unrolled_coda = copy.deepcopy(looped.coda)
    unrolled_x_emb = copy.deepcopy(looped.x_embedder)
    unrolled_t_emb = copy.deepcopy(looped.t_embedder)
    unrolled_y_emb = copy.deepcopy(looped.y_embedder)
    unrolled_final = copy.deepcopy(looped.final_layer)
    pos_embed = looped.pos_embed.detach().clone()

    h = unrolled_x_emb(x) + pos_embed
    c = unrolled_t_emb(t) + unrolled_y_emb(y, True)
    for b in unrolled_prelude:
        h = b(h, c)
    for r in range(R):
        for b in unrolled_cores[r]:
            h = b(h, c, residual_scale_attn=alpha, residual_scale_mlp=alpha)
    for b in unrolled_coda:
        h = b(h, c)
    out_unrolled = looped.unpatchify(unrolled_final(h, c))

    assert torch.allclose(out_shared, out_unrolled, atol=1e-6, rtol=1e-6)
    loss_unrolled = ((out_unrolled - target) ** 2).mean()
    loss_unrolled.backward()

    for name, p_shared in looped.core.named_parameters():
        grad_sum = sum(dict(unrolled_cores[r].named_parameters())[name].grad for r in range(R))
        assert torch.allclose(p_shared.grad, grad_sum, atol=1e-5, rtol=1e-5), f"Grad mismatch at {name}"


def test_sublayer_and_whole_core_scale_scopes_are_distinct():
    torch.manual_seed(7)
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
    )
    _init_nonzero(m)
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))

    out_sub = m.full_rollout(x, t, y, num_rounds=2, scale_scope="sublayer", scale_rule="constant", alpha=0.5).final_prediction
    out_whole = m.full_rollout(x, t, y, num_rounds=2, scale_scope="whole_core", scale_rule="constant", alpha=0.5).final_prediction
    assert not torch.allclose(out_sub, out_whole, atol=1e-4)
