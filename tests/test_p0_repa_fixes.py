"""Tests for P0 REPA upstream bug fixes (teacher-off, SiT-S head dim, class dropout)."""
from __future__ import annotations

import torch

from models.sit import SiT, SiT_B_2, SiT_S_2


def test_sit_s_decoder_hidden_size_matches_384():
    model = SiT_S_2(input_size=8, num_classes=10, alignment_enabled=False)
    assert model.hidden_size == 384
    assert model.decoder_hidden_size == 384
    assert model.projectors is None

    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))
    out, zs = model(x, t, y)
    assert out.shape == x.shape
    assert zs is None


def test_teacher_off_does_not_perturb_backbone_init_rng():
    torch.manual_seed(1234)
    m_off = SiT(
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        depth=2,
        num_heads=4,
        num_classes=10,
        alignment_enabled=False,
    )
    torch.manual_seed(1234)
    m_on = SiT(
        input_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        depth=2,
        num_heads=4,
        num_classes=10,
        alignment_enabled=True,
        encoder_depth=1,
        z_dims=[16],
        projector_dim=32,
    )
    assert m_off.projectors is None
    assert m_on.projectors is not None
    for (n1, p1), (n2, p2) in zip(m_off.named_parameters(), m_on.named_parameters()):
        if "projectors" in n2:
            continue
        assert n1 == n2
        assert torch.equal(p1, p2), f"Backbone init differed at {n1}"


def test_class_dropout_prob_and_single_force_drop():
    model = SiT(
        input_size=8,
        patch_size=2,
        depth=1,
        hidden_size=32,
        decoder_hidden_size=32,
        num_heads=4,
        num_classes=10,
        class_dropout_prob=0.2,
    )
    assert model.y_embedder.dropout_prob == 0.2
    assert model.y_embedder.embedding_table.num_embeddings == 11

    y = torch.tensor([1, 2, 3, 4])
    drop_mask = torch.tensor([True, False, True, False])
    emb1 = model.y_embedder(y, train=True, force_drop_ids=drop_mask)
    emb2 = model.y_embedder(torch.tensor([10, 2, 10, 4]), train=False)
    assert torch.equal(emb1, emb2)

    # Also verify SiT_B_2 factory constructs cleanly with matching head dim
    m_b = SiT_B_2(input_size=8, num_classes=10, alignment_enabled=False)
    assert m_b.hidden_size == 768 and m_b.decoder_hidden_size == 768
