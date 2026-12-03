"""Tests for objective oracle, single-step Euler recovery, paired probes, and sharding-invariant generation."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from generate import generate_samples_for_ids
from loopdit.config import load_yaml
from loopdit.evaluation.probes import run_paired_denoising_probe
from loopdit.models.looped_sit import LoopedSiT
from loopdit.objectives.flow import make_linear_flow_batch, reconstruct_x0_from_velocity
from samplers import euler_sampler

ROOT = Path(__file__).resolve().parents[1]


def test_linear_objective_oracle_and_one_step_euler_recovers_x0():
    torch.manual_seed(0)
    x0 = torch.randn(4, 4, 8, 8, dtype=torch.float64)
    eps = torch.randn_like(x0)
    t = torch.tensor([0.1, 0.4, 0.7, 0.9], dtype=torch.float64)

    batch = make_linear_flow_batch(x0, noise_time=t, noise=eps)
    # Check clean at t=0, noise at t=1
    x0_rec = reconstruct_x0_from_velocity(batch.x_t, batch.noise_time, batch.velocity_target)
    assert torch.allclose(x0_rec, x0, atol=1e-12)

    # Exact oracle velocity model v(x_t, t) = eps - x0 integrates in 1 Euler step from t=1 to t=0 back to x0
    class OracleModel:
        num_classes = 10

        def __call__(self, x_in, t_in, y=None):
            return (eps - x0), None

    y = torch.zeros(4, dtype=torch.long)
    recovered, stats = euler_sampler(
        OracleModel(),
        eps,
        y,
        num_steps=1,
        cfg_scale=1.0,
        accumulator_dtype="float64",
        return_stats=True,
    )
    assert stats.denoiser_calls == 1
    assert torch.allclose(recovered, x0, atol=1e-12)


def test_generation_determinism_across_sharding_ode_and_sde():
    cfg = copy.deepcopy(load_yaml(ROOT / "configs/base_setting.yaml"))
    cfg["data"]["latent_shape"] = [4, 8, 8]
    cfg["model"]["hidden_size"] = 32
    cfg["model"]["final_hidden_size"] = 32
    cfg["model"]["num_heads"] = 4
    cfg["model"]["num_classes"] = 10
    cfg["inference"]["num_steps"] = 3

    torch.manual_seed(7)
    model = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=1,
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
    g = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for p in model.parameters():
            if torch.all(p == 0):
                p.copy_(0.05 * torch.randn(p.shape, generator=g))

    sample_ids = list(range(6))
    for sampler_name in ("euler_ode", "euler_maruyama_sde"):
        z_single, y_single, _ = generate_samples_for_ids(
            model,
            cfg,
            sample_ids,
            num_rounds=2,
            eval_seed=101,
            batch_size=6,
            sampler_override=sampler_name,
        )
        # Simulate 3 different GPU shards of sizes [2, 1, 3]
        shards_z, shards_y = [], []
        for sl in (sample_ids[0:2], sample_ids[2:3], sample_ids[3:6]):
            zs, ys, _ = generate_samples_for_ids(
                model,
                cfg,
                sl,
                num_rounds=2,
                eval_seed=101,
                batch_size=len(sl),
                sampler_override=sampler_name,
            )
            shards_z.append(zs)
            shards_y.append(ys)
        assert torch.equal(y_single, torch.cat(shards_y, dim=0))
        assert torch.allclose(z_single, torch.cat(shards_z, dim=0), atol=1e-6, rtol=1e-6)


def test_paired_denoising_probe_runs_with_noise_bins():
    torch.manual_seed(1)
    model = LoopedSiT(
        topology_kind="sandwich",
        prelude_depth=1,
        core_depth=1,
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
    x0 = torch.randn(8, 4, 8, 8)
    y = torch.randint(0, 10, (8,))
    plan = model.make_plan(num_rounds=2)
    res = run_paired_denoising_probe(model, x0, y, list(range(8)), loop_plan=plan, probe_seed=101)
    assert res["num_samples"] == 8
    assert sum(b["count"] for b in res["noise_bins"].values()) == 8
    assert res["v_mse_mean"] >= 0.0
