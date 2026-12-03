#!/usr/bin/env python3
"""Standalone evaluation & generation worker for LoopDiT-Lab.

- Consumes only checkpoints with a COMPLETED marker
- Uses EMA weights in eval() mode (zero class dropout)
- Deterministic per-sample_id (class, initial_noise, SDE step noise) independent of GPU sharding
- Runs complete independent rollouts for each candidate depth K
- Logs full metadata, cost estimates, wallclock latency, and paired probe/generation metrics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from loopdit.config import canonical_config_hash, load_yaml, validate_config
from loopdit.evaluation.metrics import evaluate_generation_placeholder
from loopdit.models.looped_sit import LoopedSiT, build_model_from_config
from loopdit.training.budget import estimate_sit_forward_flops
from loopdit.training.checkpoint import load_checkpoint
from loopdit.training.randomness import deterministic_sample_class_and_noise, deterministic_sde_step_noise
from samplers import euler_maruyama_sampler, euler_sampler


def generate_samples_for_ids(
    model: LoopedSiT,
    cfg: dict[str, Any],
    sample_ids: Sequence[int | str],
    *,
    num_rounds: int,
    eval_seed: int = 101,
    batch_size: int = 16,
    device: str = "cpu",
    sampler_override: Optional[str] = None,
    num_steps_override: Optional[int] = None,
    cfg_scale_override: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Deterministically generate latents for `sample_ids` under a specific K rollout."""
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)
    inf = cfg["inference"]
    sampler_name = sampler_override or str(inf["sampler"])
    num_steps = int(num_steps_override if num_steps_override is not None else inf["num_steps"])
    cfg_scale = float(cfg_scale_override if cfg_scale_override is not None else inf["cfg_scale"])
    g_lo, g_hi = float(inf["guidance_interval"][0]), float(inf["guidance_interval"][1])
    cfg_channels = inf.get("cfg_channels", "all_prediction_channels")
    acc_dtype = str(inf.get("accumulator_dtype", "float64"))
    latent_shape = tuple(int(x) for x in cfg["data"]["latent_shape"])
    num_classes = int(cfg["model"]["num_classes"])

    plan = model.make_plan(num_rounds=num_rounds, request_kind="full_rollout")

    all_latents: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    total_denoiser_calls = 0
    total_cond_branches = 0
    total_uncond_branches = 0
    total_block_calls_per_sample = 0
    total_readout_calls_per_sample = 0
    n_batches = 0

    t0 = time.perf_counter()
    for start in range(0, len(sample_ids), batch_size):
        chunk_ids = list(sample_ids[start : start + batch_size])
        y, z_init = deterministic_sample_class_and_noise(
            chunk_ids,
            base_seed=eval_seed,
            latent_shape=latent_shape,
            num_classes=num_classes,
            device=dev,
            dtype=torch.float32,
        )
        if sampler_name in {"euler_ode", "heun_ode"}:
            out_z, stats = euler_sampler(
                model,
                z_init,
                y,
                num_steps=num_steps,
                heun=(sampler_name == "heun_ode"),
                cfg_scale=cfg_scale,
                guidance_low=g_lo,
                guidance_high=g_hi,
                num_classes=num_classes,
                cfg_channels=cfg_channels,
                accumulator_dtype=acc_dtype,
                model_kwargs={"loop_plan": plan},
                return_stats=True,
            )
        elif sampler_name == "euler_maruyama_sde":
            out_z, stats = euler_maruyama_sampler(
                model,
                z_init,
                y,
                num_steps=num_steps,
                cfg_scale=cfg_scale,
                guidance_low=g_lo,
                guidance_high=g_hi,
                num_classes=num_classes,
                cfg_channels=cfg_channels,
                accumulator_dtype=acc_dtype,
                model_kwargs={"loop_plan": plan},
                step_noise_fn=lambda step_idx, shape, d, dt, sids=chunk_ids: deterministic_sde_step_noise(
                    sids, base_seed=eval_seed, step_idx=step_idx, shape=shape, device=d, dtype=dt
                ),
                return_stats=True,
            )
        else:
            raise ValueError(f"Unsupported sampler: {sampler_name!r}")

        all_latents.append(out_z.cpu())
        all_labels.append(y.cpu())
        total_denoiser_calls = stats.denoiser_calls
        total_cond_branches = stats.conditional_branches
        total_uncond_branches = stats.unconditional_branches
        total_block_calls_per_sample = stats.block_calls_per_sample
        total_readout_calls_per_sample = stats.readout_calls_per_sample
        n_batches += 1

    wall_sec = time.perf_counter() - t0
    latents_cat = torch.cat(all_latents, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    # Per-sample generation FLOPs estimate summing over all branches across all steps
    total_branches = total_cond_branches + total_uncond_branches
    per_branch_fwd = estimate_sit_forward_flops(
        batch_size=1,
        num_tokens=model.x_embedder.num_patches,
        hidden_size=model.hidden_size,
        mlp_ratio=model.mlp_ratio,
        in_channels=model.in_channels,
        patch_size=model.patch_size,
        out_channels=model.out_channels,
        prelude_blocks=model.prelude_depth,
        core_blocks=model.core_depth * (num_rounds if model.topology_kind == "sandwich" else 0),
        coda_blocks=model.coda_depth,
        readout_calls=1,
    )
    gen_flops_per_sample = per_branch_fwd["total_forward_flops"] * total_branches

    report = {
        "eval_seed": eval_seed,
        "sampler": sampler_name,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "guidance_interval": [g_lo, g_hi],
        "cfg_channels": cfg_channels,
        "K": num_rounds,
        "scale_scope": plan.scale_scope,
        "scale_rule": plan.scale_rule,
        "nominal_horizon": plan.nominal_horizon,
        "denoiser_calls": total_denoiser_calls,
        "conditional_branches": total_cond_branches,
        "unconditional_branches": total_uncond_branches,
        "block_calls_per_sample": total_block_calls_per_sample,
        "readout_calls_per_sample": total_readout_calls_per_sample,
        "generated_samples": len(sample_ids),
        "estimated_gen_flops_per_sample": gen_flops_per_sample,
        "measured_latency_sec_total": wall_sec,
        "measured_latency_sec_per_sample": wall_sec / max(1, len(sample_ids)),
    }
    return latents_cat, labels_cat, report


def run_evaluation(
    *,
    eval_config_path: str | Path,
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    num_samples: int = 64,
    batch_size: int = 16,
    device: str = "cpu",
    eval_seed: int = 101,
) -> list[dict[str, Any]]:
    cfg = load_yaml(eval_config_path)
    validate_config(cfg, require_resolved_assets=False)
    eval_hash = canonical_config_hash(cfg)

    ckpt = load_checkpoint(checkpoint_dir, map_location="cpu", require_completed=True)
    ckpt_sha = hashlib.sha256((Path(checkpoint_dir) / "checkpoint.pt").read_bytes()).hexdigest()[:16]

    model = build_model_from_config(cfg)
    if ckpt.get("ema") is not None and cfg["inference"].get("model_weights", "ema") == "ema":
        model.load_state_dict(ckpt["ema"]["shadow"])
    else:
        model.load_state_dict(ckpt["model"])
    model.eval()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "eval_results.jsonl"
    sample_ids = list(range(num_samples))

    records: list[dict[str, Any]] = []
    for k in cfg["inference"]["candidate_depths"]:
        _, _, gen_stats = generate_samples_for_ids(
            model,
            cfg,
            sample_ids,
            num_rounds=int(k),
            eval_seed=eval_seed,
            batch_size=batch_size,
            device=device,
        )
        metrics_stub = evaluate_generation_placeholder(
            reference_stats=cfg["metrics"].get("reference_stats"),
            evaluator_revision=cfg["metrics"].get("evaluator_revision"),
            num_generated=num_samples,
        )
        rec = {
            "checkpoint_dir": str(checkpoint_dir),
            "checkpoint_sha": ckpt_sha,
            "checkpoint_step": int(ckpt["step"]),
            "train_config_hash": ckpt["config_hash"],
            "eval_config_hash": eval_hash,
            "training_seed": int(cfg["training"]["seed"]),
            "data_protocol": cfg["data"]["cache_kind"],
            "prediction_type": cfg["objective"]["prediction"],
            "time_grid": cfg["inference"]["time_grid"],
            **gen_stats,
            "metrics": metrics_stub,
        }
        records.append(rec)
        with results_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone LoopDiT-Lab evaluation worker.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-seed", type=int, default=101)
    args = parser.parse_args()

    recs = run_evaluation(
        eval_config_path=args.config,
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=args.device,
        eval_seed=args.eval_seed,
    )
    print(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
