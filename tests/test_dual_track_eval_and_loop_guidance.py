from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from generate import generate_samples_for_ids, resolve_eval_preset
from loopdit.config import load_yaml
from loopdit.models.looped_sit import build_model_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_sandwich_cfg() -> dict:
    base = load_yaml(REPO_ROOT / "configs" / "base_setting.yaml")
    cfg = copy.deepcopy(base)
    cfg["data"]["latent_shape"] = [4, 8, 8]
    cfg["model"]["hidden_size"] = 64
    cfg["model"]["final_hidden_size"] = 64
    cfg["model"]["num_heads"] = 4
    cfg["model"]["num_classes"] = 10
    cfg["model"]["topology"] = {
        "kind": "sandwich",
        "prelude": 1,
        "core": 2,
        "coda": 1,
        "share_core": True,
    }
    cfg["loop_train"]["values"] = [1, 2, 3]
    cfg["inference"] = {
        "sampler": "euler_ode",
        "num_steps": 4,
        "time_grid": "linear_1_to_0",
        "cfg_scale": 1.0,
        "guidance_interval": [0.0, 1.0],
        "cfg_channels": "all_prediction_channels",
        "accumulator_dtype": "float64",
        "model_weights": "ema",
        "image_quantization": "locked_eval_profile",
        "candidate_depths": [1, 3],
    }
    return cfg


def test_eval_presets_resolve_dual_track_protocols() -> None:
    cfg = _make_tiny_sandwich_cfg()
    p_ode = resolve_eval_preset(cfg, "unguided_ode50")
    assert p_ode["inference"]["sampler"] == "euler_ode"
    assert p_ode["inference"]["num_steps"] == 50
    assert p_ode["inference"]["cfg_scale"] == 1.0

    p_sde_un = resolve_eval_preset(cfg, "unguided_sde250")
    assert p_sde_un["inference"]["sampler"] == "euler_maruyama_sde"
    assert p_sde_un["inference"]["num_steps"] == 250
    assert p_sde_un["inference"]["cfg_scale"] == 1.0

    p_sde_cfg = resolve_eval_preset(cfg, "guided_sde250")
    assert p_sde_cfg["inference"]["sampler"] == "euler_maruyama_sde"
    assert p_sde_cfg["inference"]["num_steps"] == 250
    assert p_sde_cfg["inference"]["cfg_scale"] == 1.5
    assert p_sde_cfg["inference"]["guidance_interval"] == [0.0, 0.7]

    with pytest.raises(ValueError, match="Unknown eval preset"):
        resolve_eval_preset(cfg, "nonexistent_preset")


def test_loop_guidance_ode_and_sde_cost_and_difference() -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_sandwich_cfg()
    model = build_model_from_config(cfg)
    # Break zero-init on final readout so deep (K=3) and shallow (K=1) differ
    for name, p in model.named_parameters():
        if "adaLN_modulation.1.weight" in name or "final_layer.linear.weight" in name:
            torch.nn.init.normal_(p, std=0.02)

    z_base, _, rep_base = generate_samples_for_ids(
        model,
        cfg,
        sample_ids=[0, 1],
        num_rounds=3,
        batch_size=2,
        num_steps_override=4,
        loop_guidance_scale=1.0,
    )
    z_lg, _, rep_lg = generate_samples_for_ids(
        model,
        cfg,
        sample_ids=[0, 1],
        num_rounds=3,
        batch_size=2,
        num_steps_override=4,
        loop_guidance_scale=2.0,
        loop_guidance_ref_rounds=1,
    )
    # Main pass K=3 executes 1 + 2*3 + 1 = 8 blocks/step; ref pass K=1 executes 1 + 2*1 + 1 = 4 blocks/step
    assert rep_base["loop_guidance_ref_branches"] == 0
    assert rep_base["block_calls_per_sample"] == 4 * 8
    assert rep_lg["loop_guidance_ref_branches"] == 4
    assert rep_lg["block_calls_per_sample"] == 4 * (8 + 4)
    assert rep_lg["estimated_gen_flops_per_sample"] > rep_base["estimated_gen_flops_per_sample"]
    assert not torch.allclose(z_base, z_lg)

    # Also verify SDE path with Loop Guidance
    z_sde, _, rep_sde = generate_samples_for_ids(
        model,
        cfg,
        sample_ids=[0, 1],
        num_rounds=3,
        batch_size=2,
        sampler_override="euler_maruyama_sde",
        num_steps_override=4,
        loop_guidance_scale=1.8,
        loop_guidance_ref_rounds=1,
    )
    assert z_sde.shape == (2, 4, 8, 8)
    assert rep_sde["loop_guidance_ref_branches"] == 4
    assert rep_sde["block_calls_per_sample"] == 4 * (8 + 4)
