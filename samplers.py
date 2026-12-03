"""ODE/SDE samplers for repa_sit_linear_v1 (clean at t=0, noise at t=1).

Fixes over upstream REPA@67f71450:
- Removes hard-coded null class index 1000 (reads num_classes explicitly)
- Explicit CFG channel selection (all_prediction_channels or first N channels)
- Tracks exact denoiser_calls, conditional_branches, unconditional_branches, and block_calls
- Supports per-sample deterministic SDE noise injection independent of world size/sharding
- Supports unified LoopOutput / tuple model return conventions
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch


@dataclass
class SamplingStats:
    sampler: str
    num_steps: int
    denoiser_calls: int = 0
    conditional_branches: int = 0
    unconditional_branches: int = 0
    loop_guidance_ref_branches: int = 0
    block_calls_per_sample: int = 0
    readout_calls_per_sample: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampler": self.sampler,
            "num_steps": self.num_steps,
            "denoiser_calls": self.denoiser_calls,
            "conditional_branches": self.conditional_branches,
            "unconditional_branches": self.unconditional_branches,
            "loop_guidance_ref_branches": self.loop_guidance_ref_branches,
            "block_calls_per_sample": self.block_calls_per_sample,
            "readout_calls_per_sample": self.readout_calls_per_sample,
        }


def expand_t_like_x(t: torch.Tensor, x_cur: torch.Tensor) -> torch.Tensor:
    dims = [1] * (len(x_cur.size()) - 1)
    return t.view(t.size(0), *dims)


def get_score_from_velocity(
    vt: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, path_type: str = "linear"
) -> torch.Tensor:
    t = expand_t_like_x(t, xt)
    if path_type == "linear":
        alpha_t = 1.0 - t
        d_alpha_t = -torch.ones_like(xt)
        sigma_t = t
        d_sigma_t = torch.ones_like(xt)
    elif path_type == "cosine":
        alpha_t = torch.cos(t * np.pi / 2)
        sigma_t = torch.sin(t * np.pi / 2)
        d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
        d_sigma_t = np.pi / 2 * torch.cos(t * np.pi / 2)
    else:
        raise NotImplementedError(f"Unsupported path_type: {path_type}")

    reverse_alpha_ratio = alpha_t / d_alpha_t
    var = sigma_t**2 - reverse_alpha_ratio * d_sigma_t * sigma_t
    return (reverse_alpha_ratio * vt - xt) / var


def compute_diffusion(t_cur: torch.Tensor) -> torch.Tensor:
    return 2.0 * t_cur


def _apply_cfg(
    pred_cond: torch.Tensor,
    pred_uncond: torch.Tensor,
    cfg_scale: float,
    cfg_channels: str | int = "all_prediction_channels",
) -> torch.Tensor:
    if cfg_channels == "all_prediction_channels":
        return pred_uncond + cfg_scale * (pred_cond - pred_uncond)
    if isinstance(cfg_channels, int):
        guided = pred_uncond[:, :cfg_channels] + cfg_scale * (
            pred_cond[:, :cfg_channels] - pred_uncond[:, :cfg_channels]
        )
        return torch.cat([guided, pred_cond[:, cfg_channels:]], dim=1)
    raise ValueError(f"Unsupported cfg_channels: {cfg_channels}")


def _extract_prediction_and_blocks(raw_output: Any) -> tuple[torch.Tensor, int, int]:
    if hasattr(raw_output, "final_prediction"):
        cost = getattr(raw_output, "cost_events", {}) or {}
        return (
            raw_output.final_prediction,
            int(cost.get("executed_blocks", 0)),
            int(cost.get("readout_calls", 1)),
        )
    if isinstance(raw_output, tuple):
        return raw_output[0], 0, 1
    return raw_output, 0, 1


def _resolve_acc_dtype(accumulator_dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(accumulator_dtype, torch.dtype):
        return accumulator_dtype
    if accumulator_dtype == "float64":
        return torch.float64
    if accumulator_dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported accumulator_dtype: {accumulator_dtype}")


def euler_sampler(
    model,
    latents: torch.Tensor,
    y: torch.Tensor,
    num_steps: int = 50,
    heun: bool = False,
    cfg_scale: float = 1.0,
    guidance_low: float = 0.0,
    guidance_high: float = 1.0,
    path_type: str = "linear",
    num_classes: Optional[int] = None,
    cfg_channels: str | int = "all_prediction_channels",
    accumulator_dtype: str | torch.dtype = "float64",
    model_kwargs: Optional[dict[str, Any]] = None,
    loop_guidance_scale: float = 1.0,
    ref_model_kwargs: Optional[dict[str, Any]] = None,
    return_stats: bool = False,
):
    del path_type
    acc_dtype = _resolve_acc_dtype(accumulator_dtype)
    extra_kwargs = dict(model_kwargs or {})
    resolved_num_classes = (
        int(num_classes) if num_classes is not None else int(getattr(model, "num_classes", 1000))
    )
    y_null = torch.full_like(y, resolved_num_classes) if cfg_scale > 1.0 else None

    _dtype = latents.dtype
    t_steps = torch.linspace(1.0, 0.0, num_steps + 1, dtype=acc_dtype, device=latents.device)
    x_next = latents.to(acc_dtype)
    device = x_next.device
    stats = SamplingStats(sampler="heun_ode" if heun else "euler_ode", num_steps=num_steps)

    def _eval_model(x_in: torch.Tensor, t_val: torch.Tensor, use_cfg_step: bool) -> torch.Tensor:
        if use_cfg_step:
            assert y_null is not None
            model_input = torch.cat([x_in, x_in], dim=0)
            y_cur = torch.cat([y, y_null], dim=0)
            branches = 2
            stats.conditional_branches += 1
            stats.unconditional_branches += 1
        else:
            model_input = x_in
            y_cur = y
            branches = 1
            stats.conditional_branches += 1
        stats.denoiser_calls += 1

        time_input = torch.full((model_input.size(0),), float(t_val.item()), device=device, dtype=_dtype)
        out = model(model_input.to(dtype=_dtype), time_input, y=y_cur, **extra_kwargs)
        pred, blocks, readouts = _extract_prediction_and_blocks(out)
        stats.block_calls_per_sample += blocks * branches
        stats.readout_calls_per_sample += readouts * branches
        pred = pred.to(acc_dtype)
        if use_cfg_step:
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            pred = _apply_cfg(pred_cond, pred_uncond, cfg_scale, cfg_channels=cfg_channels)

        if loop_guidance_scale > 1.0 and ref_model_kwargs is not None:
            ref_time = torch.full((x_in.size(0),), float(t_val.item()), device=device, dtype=_dtype)
            ref_out = model(x_in.to(dtype=_dtype), ref_time, y=y, **ref_model_kwargs)
            pred_ref, ref_blocks, ref_readouts = _extract_prediction_and_blocks(ref_out)
            stats.loop_guidance_ref_branches += 1
            stats.block_calls_per_sample += ref_blocks
            stats.readout_calls_per_sample += ref_readouts
            pred_ref_acc = pred_ref.to(acc_dtype)
            pred = pred_ref_acc + loop_guidance_scale * (pred - pred_ref_acc)
        return pred

    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            use_cfg_cur = cfg_scale > 1.0 and (guidance_low <= float(t_cur.item()) <= guidance_high)
            d_cur = _eval_model(x_cur, t_cur, use_cfg_cur)
            x_next = x_cur + (t_next - t_cur) * d_cur
            if heun and (i < num_steps - 1):
                use_cfg_next = cfg_scale > 1.0 and (guidance_low <= float(t_next.item()) <= guidance_high)
                d_prime = _eval_model(x_next, t_next, use_cfg_next)
                x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

    if return_stats:
        return x_next, stats
    return x_next


def euler_maruyama_sampler(
    model,
    latents: torch.Tensor,
    y: torch.Tensor,
    num_steps: int = 50,
    heun: bool = False,
    cfg_scale: float = 1.0,
    guidance_low: float = 0.0,
    guidance_high: float = 1.0,
    path_type: str = "linear",
    num_classes: Optional[int] = None,
    cfg_channels: str | int = "all_prediction_channels",
    accumulator_dtype: str | torch.dtype = "float64",
    model_kwargs: Optional[dict[str, Any]] = None,
    loop_guidance_scale: float = 1.0,
    ref_model_kwargs: Optional[dict[str, Any]] = None,
    step_noise_fn: Optional[Callable[[int, torch.Size, torch.device, torch.dtype], torch.Tensor]] = None,
    return_stats: bool = False,
):
    del heun
    acc_dtype = _resolve_acc_dtype(accumulator_dtype)
    extra_kwargs = dict(model_kwargs or {})
    resolved_num_classes = (
        int(num_classes) if num_classes is not None else int(getattr(model, "num_classes", 1000))
    )
    y_null = torch.full_like(y, resolved_num_classes) if cfg_scale > 1.0 else None

    _dtype = latents.dtype
    device = latents.device
    t_steps = torch.linspace(1.0, 0.04, num_steps, dtype=acc_dtype, device=device)
    t_steps = torch.cat([t_steps, torch.tensor([0.0], dtype=acc_dtype, device=device)])
    x_next = latents.to(acc_dtype)
    stats = SamplingStats(sampler="euler_maruyama_sde", num_steps=num_steps)

    def _drift(x_in: torch.Tensor, t_val: torch.Tensor, use_cfg_step: bool) -> torch.Tensor:
        if use_cfg_step:
            assert y_null is not None
            model_input = torch.cat([x_in, x_in], dim=0)
            y_cur = torch.cat([y, y_null], dim=0)
            branches = 2
            stats.conditional_branches += 1
            stats.unconditional_branches += 1
        else:
            model_input = x_in
            y_cur = y
            branches = 1
            stats.conditional_branches += 1
        stats.denoiser_calls += 1

        time_input_model = torch.full((model_input.size(0),), float(t_val.item()), device=device, dtype=_dtype)
        time_input_acc = torch.full((model_input.size(0),), float(t_val.item()), device=device, dtype=acc_dtype)
        out = model(model_input.to(dtype=_dtype), time_input_model, y=y_cur, **extra_kwargs)
        v_cur, blocks, readouts = _extract_prediction_and_blocks(out)
        stats.block_calls_per_sample += blocks * branches
        stats.readout_calls_per_sample += readouts * branches
        v_cur = v_cur.to(acc_dtype)
        s_cur = get_score_from_velocity(v_cur, model_input, time_input_acc, path_type=path_type)
        diffusion = compute_diffusion(t_val)
        d_cur = v_cur - 0.5 * diffusion * s_cur
        if use_cfg_step:
            d_cond, d_uncond = d_cur.chunk(2, dim=0)
            d_cur = _apply_cfg(d_cond, d_uncond, cfg_scale, cfg_channels=cfg_channels)

        if loop_guidance_scale > 1.0 and ref_model_kwargs is not None:
            ref_t_model = torch.full((x_in.size(0),), float(t_val.item()), device=device, dtype=_dtype)
            ref_t_acc = torch.full((x_in.size(0),), float(t_val.item()), device=device, dtype=acc_dtype)
            ref_out = model(x_in.to(dtype=_dtype), ref_t_model, y=y, **ref_model_kwargs)
            v_ref, ref_blocks, ref_readouts = _extract_prediction_and_blocks(ref_out)
            stats.loop_guidance_ref_branches += 1
            stats.block_calls_per_sample += ref_blocks
            stats.readout_calls_per_sample += ref_readouts
            v_ref = v_ref.to(acc_dtype)
            s_ref = get_score_from_velocity(v_ref, x_in, ref_t_acc, path_type=path_type)
            d_ref = v_ref - 0.5 * diffusion * s_ref
            d_cur = d_ref + loop_guidance_scale * (d_cur - d_ref)
        return d_cur

    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-2], t_steps[1:-1])):
            dt = t_next - t_cur
            x_cur = x_next
            use_cfg_cur = cfg_scale > 1.0 and (guidance_low <= float(t_cur.item()) <= guidance_high)
            diffusion = compute_diffusion(t_cur)
            if step_noise_fn is not None:
                eps_i = step_noise_fn(i, x_cur.shape, device, acc_dtype)
            else:
                eps_i = torch.randn(x_cur.shape, device=device, dtype=acc_dtype)
            deps = eps_i * torch.sqrt(torch.abs(dt))
            d_cur = _drift(x_cur, t_cur, use_cfg_cur)
            x_next = x_cur + d_cur * dt + torch.sqrt(diffusion) * deps

        # Final deterministic step to t=0
        t_cur, t_next = t_steps[-2], t_steps[-1]
        dt = t_next - t_cur
        use_cfg_cur = cfg_scale > 1.0 and (guidance_low <= float(t_cur.item()) <= guidance_high)
        d_cur = _drift(x_next, t_cur, use_cfg_cur)
        mean_x = x_next + dt * d_cur

    if return_stats:
        return mean_x, stats
    return mean_x
