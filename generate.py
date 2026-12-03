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
from loopdit.evaluation.metrics import (
    decode_latents_to_uint8,
    evaluate_generation_placeholder,
    save_samples_npz,
)
from loopdit.models.looped_sit import LoopedSiT, build_model_from_config
from loopdit.training.budget import estimate_sit_forward_flops
from loopdit.training.checkpoint import load_checkpoint
from loopdit.training.randomness import deterministic_sample_class_and_noise, deterministic_sde_step_noise
from samplers import euler_maruyama_sampler, euler_sampler


# Standard DiT / SiT / REPA community evaluation presets
EVAL_PRESETS: dict[str, dict[str, Any]] = {
    "unguided_ode50": {"sampler": "euler_ode", "num_steps": 50, "cfg_scale": 1.0, "guidance_interval": [0.0, 1.0]},
    "unguided_sde250": {"sampler": "euler_maruyama_sde", "num_steps": 250, "cfg_scale": 1.0, "guidance_interval": [0.0, 1.0]},
    "guided_sde250": {"sampler": "euler_maruyama_sde", "num_steps": 250, "cfg_scale": 1.5, "guidance_interval": [0.0, 0.7]},
}


def resolve_eval_preset(cfg: dict[str, Any], preset: Optional[str]) -> dict[str, Any]:
    if not preset:
        return cfg
    if preset not in EVAL_PRESETS:
        raise ValueError(f"Unknown eval preset {preset!r}; valid={sorted(EVAL_PRESETS)}")
    import copy

    out = copy.deepcopy(cfg)
    for k, v in EVAL_PRESETS[preset].items():
        out["inference"][k] = copy.deepcopy(v)
    return out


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
    loop_guidance_scale: float = 1.0,
    loop_guidance_ref_rounds: Optional[int] = None,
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
    ref_kwargs: Optional[dict[str, Any]] = None
    if loop_guidance_scale > 1.0 and loop_guidance_ref_rounds is not None and model.topology_kind == "sandwich":
        ref_plan = model.make_plan(num_rounds=int(loop_guidance_ref_rounds), request_kind="full_rollout")
        ref_kwargs = {"loop_plan": ref_plan}

    all_latents: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    total_denoiser_calls = 0
    total_cond_branches = 0
    total_uncond_branches = 0
    total_ref_branches = 0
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
                loop_guidance_scale=loop_guidance_scale,
                ref_model_kwargs=ref_kwargs,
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
                loop_guidance_scale=loop_guidance_scale,
                ref_model_kwargs=ref_kwargs,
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
        total_ref_branches = stats.loop_guidance_ref_branches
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
    if total_ref_branches > 0 and loop_guidance_ref_rounds is not None and model.topology_kind == "sandwich":
        ref_branch_fwd = estimate_sit_forward_flops(
            batch_size=1,
            num_tokens=model.x_embedder.num_patches,
            hidden_size=model.hidden_size,
            mlp_ratio=model.mlp_ratio,
            in_channels=model.in_channels,
            patch_size=model.patch_size,
            out_channels=model.out_channels,
            prelude_blocks=model.prelude_depth,
            core_blocks=model.core_depth * int(loop_guidance_ref_rounds),
            coda_blocks=model.coda_depth,
            readout_calls=1,
        )
        gen_flops_per_sample += ref_branch_fwd["total_forward_flops"] * total_ref_branches

    report = {
        "eval_seed": eval_seed,
        "sampler": sampler_name,
        "num_steps": num_steps,
        "cfg_scale": cfg_scale,
        "guidance_interval": [g_lo, g_hi],
        "cfg_channels": cfg_channels,
        "loop_guidance_scale": loop_guidance_scale,
        "loop_guidance_ref_rounds": loop_guidance_ref_rounds,
        "K": num_rounds,
        "scale_scope": plan.scale_scope,
        "scale_rule": plan.scale_rule,
        "nominal_horizon": plan.nominal_horizon,
        "denoiser_calls": total_denoiser_calls,
        "conditional_branches": total_cond_branches,
        "unconditional_branches": total_uncond_branches,
        "loop_guidance_ref_branches": total_ref_branches,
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
    decode_vae: bool = False,
    vae: Any = None,
    vae_path: Optional[str | Path] = None,
    save_npz: bool = False,
    evaluator_script: Optional[str | Path] = None,
    adm_python: Optional[str | Path] = None,
    preset: Optional[str] = None,
    loop_guidance_scale: float = 1.0,
    loop_guidance_ref_rounds: Optional[int] = None,
) -> list[dict[str, Any]]:
    cfg = resolve_eval_preset(load_yaml(eval_config_path), preset)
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

    resolved_vae_path = vae_path
    if (decode_vae or save_npz) and vae is None and resolved_vae_path is None:
        asset_root = Path(cfg["paths"]["asset_root"])
        resolved_vae_path = asset_root / "models" / "stabilityai--sd-vae-ft-ema"

    resolved_eval_script = evaluator_script
    if resolved_eval_script is None:
        candidate = Path(cfg["paths"]["asset_root"]) / "eval" / "adm_evaluator.py"
        if candidate.exists():
            resolved_eval_script = candidate

    records: list[dict[str, Any]] = []
    for k in cfg["inference"]["candidate_depths"]:
        latents_cat, labels_cat, gen_stats = generate_samples_for_ids(
            model,
            cfg,
            sample_ids,
            num_rounds=int(k),
            eval_seed=eval_seed,
            batch_size=batch_size,
            device=device,
            loop_guidance_scale=loop_guidance_scale,
            loop_guidance_ref_rounds=loop_guidance_ref_rounds,
        )
        sample_npz_path: Optional[Path] = None
        if decode_vae or save_npz:
            images_uint8 = decode_latents_to_uint8(
                latents_cat,
                vae=vae,
                vae_path=resolved_vae_path,
                latent_scale=float(cfg["data"]["latent_scale"]),
                batch_size=batch_size,
                device=device,
                quantization_profile=str(cfg["inference"].get("image_quantization", "locked_eval_profile")),
            )
            if save_npz:
                sample_npz_path = save_samples_npz(
                    images_uint8,
                    labels_cat,
                    out_dir / f"samples_K{int(k)}_seed{eval_seed}.npz",
                )

        metrics_stub = evaluate_generation_placeholder(
            reference_stats=cfg["metrics"].get("reference_stats"),
            evaluator_revision=cfg["metrics"].get("evaluator_revision"),
            num_generated=num_samples,
            sample_npz=sample_npz_path,
            evaluator_script=resolved_eval_script,
            adm_python=adm_python,
        )
        rec = {
            "checkpoint_dir": str(checkpoint_dir),
            "checkpoint_sha": ckpt_sha,
            "checkpoint_step": int(ckpt["step"]),
            "train_config_hash": ckpt["config_hash"],
            "eval_config_hash": eval_hash,
            "preset": preset,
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
    parser.add_argument("--decode-vae", action="store_true", help="Decode generated latents with SD-VAE-ft-EMA.")
    parser.add_argument("--vae-path", type=Path, default=None, help="Override local AutoencoderKL path.")
    parser.add_argument("--save-npz", action="store_true", help="Export decoded uint8 images to ADM-format .npz.")
    parser.add_argument("--evaluator-script", type=Path, default=None, help="Pinned ADM evaluator.py path.")
    parser.add_argument("--adm-python", type=Path, default=None, help="Python executable with TensorFlow for ADM evaluator.")
    parser.add_argument("--preset", type=str, default=None, choices=sorted(EVAL_PRESETS.keys()), help="Standard DiT/SiT eval preset.")
    parser.add_argument("--loop-guidance-scale", type=float, default=1.0, help="Loop Guidance scale (>1.0 extrapolates deep vs shallow pass).")
    parser.add_argument("--loop-guidance-ref-rounds", type=int, default=None, help="Shallow reference round count K_ref for Loop Guidance.")
    args = parser.parse_args()

    recs = run_evaluation(
        eval_config_path=args.config,
        checkpoint_dir=args.checkpoint,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=args.device,
        eval_seed=args.eval_seed,
        decode_vae=args.decode_vae,
        vae_path=args.vae_path,
        save_npz=args.save_npz,
        evaluator_script=args.evaluator_script,
        adm_python=args.adm_python,
        preset=args.preset,
        loop_guidance_scale=args.loop_guidance_scale,
        loop_guidance_ref_rounds=args.loop_guidance_ref_rounds,
    )
    print(json.dumps(recs, indent=2))


if __name__ == "__main__":
    main()
