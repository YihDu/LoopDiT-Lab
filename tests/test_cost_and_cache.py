"""Tests for Cost oracle and Cache parity (sampled_latent, posterior moments, and real disk shard read)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from loopdit.data.latent_dataset import LatentShardDataset, decode_cached_latent, scale_posterior_moments
from loopdit.data.manifest import load_manifest
from loopdit.models.looped_sit import LoopedSiT
from loopdit.training.budget import CostLedger, estimate_sit_forward_flops
from samplers import euler_sampler

ROOT = Path(__file__).resolve().parents[1]


def test_cost_oracle_blocks_readout_and_cfg_counts():
    model = LoopedSiT(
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
    )
    x = torch.randn(2, 4, 8, 8)
    t = torch.rand(2)
    y = torch.randint(0, 10, (2,))

    # Prefix readout at round 1 + terminal readout at round 3 => 2 coda passes:
    # prelude(1) + core(2*3=6) + coda(1*2=2) = 9 executed blocks
    out = model.prefix_of(x, t, y, planned_rounds=3, exit_rounds=(1,))
    assert out.cost_events["prelude_blocks"] == 1
    assert out.cost_events["core_blocks"] == 6
    assert out.cost_events["coda_blocks"] == 2
    assert out.cost_events["executed_blocks"] == 9
    assert out.cost_events["readout_calls"] == 2
    assert out.cost_events["prefix_readout_calls"] == 1

    # Ledger accounting with activation checkpointing adds exact 1x forward recompute
    fwd = estimate_sit_forward_flops(
        batch_size=2,
        num_tokens=model.x_embedder.num_patches,
        hidden_size=32,
        mlp_ratio=4.0,
        in_channels=4,
        patch_size=2,
        out_channels=4,
        prelude_blocks=1,
        core_blocks=6,
        coda_blocks=2,
        readout_calls=2,
    )
    ledger = CostLedger()
    ledger.record_train_microbatch(
        batch_size=2,
        cost_events=out.cost_events,
        forward_breakdown=fwd,
        activation_checkpointing=True,
    )
    assert ledger.estimated_forward_flops == fwd["total_forward_flops"]
    assert ledger.estimated_recompute_flops == fwd["total_forward_flops"]
    assert ledger.estimated_backward_flops == 2 * fwd["total_forward_flops"]

    # Sampler CFG accounting: 4 steps with cfg_scale=2.0 on [0, 1] => 4 denoiser calls, 4 cond + 4 uncond branches
    # Each branch executes 1 + 2*2 + 1 = 6 blocks => 8 * 6 = 48 block calls per sample
    model.eval()
    plan = model.make_plan(num_rounds=2)
    _, stats = euler_sampler(
        model,
        x,
        y,
        num_steps=4,
        cfg_scale=2.0,
        guidance_low=0.0,
        guidance_high=1.0,
        model_kwargs={"loop_plan": plan},
        return_stats=True,
    )
    assert stats.denoiser_calls == 4
    assert stats.conditional_branches == 4
    assert stats.unconditional_branches == 4
    assert stats.block_calls_per_sample == 48


def test_cache_parity_sampled_and_posterior_moments():
    scale = 0.18215
    torch.manual_seed(0)
    mean = torch.randn(4, 8, 8)
    std = torch.rand(4, 8, 8) * 0.5 + 0.1
    logvar = 2.0 * torch.log(std)
    eps = torch.randn(4, 8, 8)
    expected = (mean + std * eps) * scale

    # 1. sampled_latent (already scaled vs unscaled)
    z_scaled = decode_cached_latent(
        expected,
        cache_kind="sampled_latent",
        stored_shape=(4, 8, 8),
        latent_shape=(4, 8, 8),
        moments_layout=None,
        cache_is_scaled=True,
        latent_scale=scale,
    )
    assert torch.allclose(z_scaled, expected, atol=1e-6)

    z_unscaled = decode_cached_latent(
        mean + std * eps,
        cache_kind="sampled_latent",
        stored_shape=(4, 8, 8),
        latent_shape=(4, 8, 8),
        moments_layout=None,
        cache_is_scaled=False,
        latent_scale=scale,
    )
    assert torch.allclose(z_unscaled, expected, atol=1e-6)

    # 2. posterior_mean_std (unscaled -> scaled)
    moments_ms = torch.cat([mean, std], dim=0)
    z_ms = decode_cached_latent(
        moments_ms,
        cache_kind="posterior_mean_std",
        stored_shape=(8, 8, 8),
        latent_shape=(4, 8, 8),
        moments_layout="channel_concat_mean_std",
        cache_is_scaled=False,
        latent_scale=scale,
        posterior_noise=eps,
    )
    assert torch.allclose(z_ms, expected, atol=1e-6)

    # 3. posterior_mean_logvar (scaled moments use logvar + 2*log(scale), never logvar * scale)
    s_mean, s_logvar = scale_posterior_moments(mean, logvar, kind="posterior_mean_logvar", scale=scale)
    assert torch.allclose(s_logvar, logvar + 2.0 * math.log(scale), atol=1e-6)
    z_mlv = decode_cached_latent(
        torch.cat([s_mean, s_logvar], dim=0),
        cache_kind="posterior_mean_logvar",
        stored_shape=(8, 8, 8),
        latent_shape=(4, 8, 8),
        moments_layout="channel_concat_mean_logvar",
        cache_is_scaled=True,
        latent_scale=scale,
        posterior_noise=eps,
    )
    assert torch.allclose(z_mlv, expected, atol=1e-6)


def test_real_asset_manifest_reads_train_and_val_latents():
    assets_json = ROOT / "docs/ASSETS.json"
    if not assets_json.exists():
        pytest.skip("docs/ASSETS.json not present")
    train_manifest = load_manifest(assets_json, split="train")
    assert train_manifest.num_samples == 1281167
    if not train_manifest.shards or not Path(train_manifest.shards[0].path).exists():
        pytest.skip("Local cluster latent shards are not mounted on this runner")
    val_manifest = load_manifest(assets_json, split="val")
    assert val_manifest.num_samples == 1024
    ds = LatentShardDataset(train_manifest)
    sample = ds[0]
    assert tuple(sample["latent"].shape) == (4, 32, 32)
    assert torch.isfinite(sample["latent"]).all()
    assert 0 <= int(sample["class_id"].item()) < 1000
    assert sample["sample_id"] == "imagenet-train-shard0-000000"
    ds.close()

    ds_val = LatentShardDataset(val_manifest)
    v0 = ds_val[0]
    assert tuple(v0["latent"].shape) == (4, 32, 32)
    assert torch.isfinite(v0["latent"]).all()
    ds_val.close()
