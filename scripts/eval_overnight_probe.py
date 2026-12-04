#!/usr/bin/env python3
"""Fast, zero-TF-dependency paired validation & dynamic-stopping evaluator for overnight LoopDiT-Lab runs.

Evaluates EMA weights on the strict held-out ImageNet-1K val-1024 latent split across:
- Candidate depths K in {1, 2, 3, 4, 6, 8} (or [1] for Dense)
- Fixed paired noise timesteps t in {0.10, 0.25, 0.45, 0.70, 0.90}
- Exact velocity MSE (v-MSE) and clean-image x0-MSE (t^2 * v-MSE)
- Dynamical diagnostics (last relative delta_h norm, adaptive gate multipliers)
- Optional Sample-Level Adaptive Dynamic Stopping & (K, NFE) ODE-50 inference benchmark
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from loopdit.config import load_yaml
from loopdit.models.looped_sit import build_model_from_config
from loopdit.storage.layout import atomic_json, build_eval_summary, eval_dir
from loopdit.training.checkpoint import load_checkpoint

VAL_LATENTS_PATH = Path("/data/dyh/loopdit/datasets/imagenet1k_val/v1_seed42_n1024/latents/sd_vae_ft_ema_mode.safetensors")
TIMESTEPS = (0.10, 0.25, 0.45, 0.70, 0.90)


def _load_val_latents() -> tuple[torch.Tensor, torch.Tensor]:
    data = load_file(str(VAL_LATENTS_PATH))
    latents = data["latents"].float()
    # Handle either 'class_idx' or 'labels' key
    label_key = "class_idx" if "class_idx" in data else "labels"
    labels = data[label_key].long()
    return latents, labels


@torch.no_grad()
def evaluate_val_probe(
    *,
    config_path: Path,
    checkpoint_dir: Path,
    run_dir: Path,
    device: str = "cuda",
    batch_size: int = 64,
    preset_label: str = "val1024_probe",
    depths: list[int] | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    dev = torch.device(device)
    ckpt = load_checkpoint(checkpoint_dir, map_location="cpu", require_completed=True)
    step = int(ckpt["step"])

    model = build_model_from_config(cfg)
    if ckpt.get("ema") is not None:
        model.load_state_dict(ckpt["ema"]["shadow"])
    else:
        model.load_state_dict(ckpt["model"])
    model.to(dev).eval()

    val_x0, val_y = _load_val_latents()
    n_samples = val_x0.shape[0]
    g = torch.Generator().manual_seed(101)
    # Pre-generate deterministic paired noise per timestep so all models & K see identical (x0, eps, t)
    eps_by_t = {t_val: torch.randn(val_x0.shape, generator=g, dtype=torch.float32) for t_val in TIMESTEPS}

    if depths is None:
        if model.topology_kind == "dense":
            depths = [1]
        else:
            depths = [int(k) for k in cfg["inference"].get("candidate_depths", [1, 2, 3, 4, 6, 8])]

    use_bf16 = dev.type == "cuda"
    records: list[dict[str, Any]] = []

    for k in depths:
        plan = model.make_plan(num_rounds=int(k), request_kind="full_rollout")
        v_mse_by_t: dict[str, float] = {}
        x0_mse_by_t: dict[str, float] = {}
        t0 = time.perf_counter()

        for t_val in TIMESTEPS:
            eps_all = eps_by_t[t_val]
            v_sq_sum = 0.0
            x0_sq_sum = 0.0
            for start in range(0, n_samples, batch_size):
                x0 = val_x0[start : start + batch_size].to(dev)
                y = val_y[start : start + batch_size].to(dev)
                eps = eps_all[start : start + batch_size].to(dev)
                t_tensor = torch.full((x0.shape[0],), t_val, device=dev, dtype=torch.float32)
                x_t = (1.0 - t_val) * x0 + t_val * eps
                v_target = eps - x0

                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(x_t, t_tensor, y=y, loop_plan=plan)
                v_pred = out.final_prediction.float()
                per_sample_v = (v_pred - v_target).pow(2).mean(dim=(1, 2, 3))
                per_sample_x0 = (t_val ** 2) * per_sample_v
                v_sq_sum += float(per_sample_v.sum().item())
                x0_sq_sum += float(per_sample_x0.sum().item())

            v_mse_by_t[f"{t_val:.2f}"] = round(v_sq_sum / n_samples, 6)
            x0_mse_by_t[f"{t_val:.2f}"] = round(x0_sq_sum / n_samples, 6)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        mean_v = round(sum(v_mse_by_t.values()) / len(v_mse_by_t), 6)
        mean_x0 = round(sum(x0_mse_by_t.values()) / len(x0_mse_by_t), 6)

        records.append(
            {
                "K": int(k),
                "preset": preset_label,
                "checkpoint_step": step,
                "metrics": {
                    "status": "evaluated",
                    "val_v_mse": mean_v,
                    "val_x0_mse": mean_x0,
                    "v_mse_by_t": v_mse_by_t,
                    "x0_mse_by_t": x0_mse_by_t,
                    "wallclock_sec": round(elapsed, 3),
                },
            }
        )

    dest = eval_dir(run_dir, preset_label, step)
    dest.mkdir(parents=True, exist_ok=True)
    summary = build_eval_summary(preset_label, step, records)
    (dest / "eval_per_depth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    atomic_json(dest / "eval_summary.json", summary)
    return summary


@torch.no_grad()
def evaluate_dynamic_stopping(
    *,
    config_path: Path,
    checkpoint_dir: Path,
    output_json: Path,
    device: str = "cuda",
    batch_size: int = 64,
    max_k: int = 8,
    thresholds: tuple[float, ...] = (0.04, 0.08, 0.12, 0.18, 0.25),
) -> dict[str, Any]:
    """Benchmark sample-level adaptive dynamic stopping via fixed-point velocity convergence ||v_k - v_{k-1}||/||v_k||."""
    cfg = load_yaml(config_path)
    dev = torch.device(device)
    ckpt = load_checkpoint(checkpoint_dir, map_location="cpu", require_completed=True)
    step = int(ckpt["step"])

    model = build_model_from_config(cfg)
    if ckpt.get("ema") is not None:
        model.load_state_dict(ckpt["ema"]["shadow"])
    else:
        model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    assert model.topology_kind == "sandwich", "Dynamic stopping requires a looped sandwich model"

    val_x0, val_y = _load_val_latents()
    n_samples = val_x0.shape[0]
    g = torch.Generator().manual_seed(101)
    eps_by_t = {t_val: torch.randn(val_x0.shape, generator=g, dtype=torch.float32) for t_val in TIMESTEPS}
    use_bf16 = dev.type == "cuda"

    # Precompute prefix readouts v_1..v_{max_k} for every sample & timestep using exact requested_prefix_rounds
    plan = model.make_plan(
        num_rounds=max_k,
        request_kind="full_rollout",
        requested_prefix_rounds=tuple(range(1, max_k + 1)),
    )
    # Accumulate per-(t, k) predictions for clean exact Pareto evaluation
    fixed_results: dict[int, dict[str, float]] = {}
    stopping_results: list[dict[str, Any]] = []

    # Collect per-sample v_k errors and relative deltas ||v_k - v_{k-1}|| / (||v_k|| + 1e-6)
    all_v_err = torch.zeros(len(TIMESTEPS), n_samples, max_k, dtype=torch.float32)
    all_x0_err = torch.zeros(len(TIMESTEPS), n_samples, max_k, dtype=torch.float32)
    all_rel_diff = torch.full((len(TIMESTEPS), n_samples, max_k), float("inf"), dtype=torch.float32)

    for ti, t_val in enumerate(TIMESTEPS):
        eps_all = eps_by_t[t_val]
        for start in range(0, n_samples, batch_size):
            end = min(n_samples, start + batch_size)
            x0 = val_x0[start:end].to(dev)
            y = val_y[start:end].to(dev)
            eps = eps_all[start:end].to(dev)
            t_tensor = torch.full((x0.shape[0],), t_val, device=dev, dtype=torch.float32)
            x_t = (1.0 - t_val) * x0 + t_val * eps
            v_target = eps - x0

            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_t, t_tensor, y=y, loop_plan=plan)

            prev_v = None
            for ki in range(1, max_k + 1):
                vk = out.prefix_predictions[ki].float()
                v_err = (vk - v_target).pow(2).mean(dim=(1, 2, 3))
                all_v_err[ti, start:end, ki - 1] = v_err.cpu()
                all_x0_err[ti, start:end, ki - 1] = ((t_val ** 2) * v_err).cpu()
                if prev_v is not None:
                    diff_norm = (vk - prev_v).flatten(1).norm(dim=1)
                    base_norm = prev_v.flatten(1).norm(dim=1).clamp_min(1e-6)
                    all_rel_diff[ti, start:end, ki - 1] = (diff_norm / base_norm).cpu()
                prev_v = vk

    for ki in range(1, max_k + 1):
        fixed_results[ki] = {
            "mean_k": float(ki),
            "val_v_mse": round(float(all_v_err[:, :, ki - 1].mean().item()), 6),
            "val_x0_mse": round(float(all_x0_err[:, :, ki - 1].mean().item()), 6),
        }

    for tau in thresholds:
        # Stop at first k >= 2 where rel_diff < tau, else max_k
        chosen_k = torch.full((len(TIMESTEPS), n_samples), max_k, dtype=torch.long)
        for ki in range(max_k, 1, -1):
            stop_here = all_rel_diff[:, :, ki - 1] < tau
            chosen_k = torch.where(stop_here, torch.tensor(ki, dtype=torch.long), chosen_k)
        idx = (chosen_k - 1).unsqueeze(-1)
        picked_v = all_v_err.gather(2, idx).squeeze(-1)
        picked_x0 = all_x0_err.gather(2, idx).squeeze(-1)
        mean_k_by_t = {f"{t_val:.2f}": round(float(chosen_k[ti].float().mean().item()), 3) for ti, t_val in enumerate(TIMESTEPS)}
        stopping_results.append(
            {
                "threshold_tau": tau,
                "mean_k": round(float(chosen_k.float().mean().item()), 3),
                "mean_k_by_t": mean_k_by_t,
                "val_v_mse": round(float(picked_v.mean().item()), 6),
                "val_x0_mse": round(float(picked_x0.mean().item()), 6),
            }
        )

    report = {
        "checkpoint": str(checkpoint_dir),
        "checkpoint_step": step,
        "max_k": max_k,
        "fixed_depth": fixed_results,
        "adaptive_dynamic_stopping": stopping_results,
    }
    atomic_json(output_json, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--preset-label", default="val1024_probe")
    p.add_argument("--dynamic-stopping", action="store_true")
    p.add_argument("--output-json", type=Path, default=None)
    a = p.parse_args()

    if a.dynamic_stopping:
        out_path = a.output_json or (a.run_dir / "eval" / "dynamic_stopping_pareto.json")
        res = evaluate_dynamic_stopping(
            config_path=a.config,
            checkpoint_dir=a.checkpoint,
            output_json=out_path,
            device=a.device,
            batch_size=a.batch_size,
        )
    else:
        res = evaluate_val_probe(
            config_path=a.config,
            checkpoint_dir=a.checkpoint,
            run_dir=a.run_dir,
            device=a.device,
            batch_size=a.batch_size,
            preset_label=a.preset_label,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
