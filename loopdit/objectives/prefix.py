"""Intermediate & terminal denoising supervision (Q3 atomic supervision family).

Supported `prefix_kind` modes:
  - `none`: terminal loss only (DyLoMo style)
  - `prefix_full_target`: each intermediate round regresses the final velocity target (Looped-DiT deep supervision)
  - `depth_trajectory`: round r regresses linear interpolation (1 - r/K)*v_0.detach() + (r/K)*v* (LiFT trajectory style)
  - `intra_loop_self_distill`: round r < K regresses final_prediction.detach() (ELT ILSD self-distillation)
"""
from __future__ import annotations

import torch

from loopdit.models.readout import ModelOutput
from loopdit.objectives.flow import mean_flat


def compute_denoising_loss(
    output: ModelOutput,
    velocity_target: torch.Tensor,
    *,
    prefix_kind: str = "none",
    terminal_weight: float = 1.0,
    prefix_weight: float = 0.0,
    denoising_weight_normalization: str = "sum_to_one",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute scalar denoising loss and detailed component breakdown."""
    terminal_per_sample = mean_flat((output.final_prediction - velocity_target) ** 2)
    l_terminal = terminal_per_sample.mean()

    metrics: dict[str, float] = {
        "loss_terminal": float(l_terminal.detach().item()),
    }

    if prefix_kind == "none" or prefix_weight <= 0.0 or not output.prefix_predictions:
        metrics["loss_prefix"] = 0.0
        metrics["loss_total"] = float(l_terminal.detach().item())
        return l_terminal, metrics

    total_rounds = int(output.trace_metadata.get("total_K", max(output.prefix_predictions.keys())))
    teacher_final = output.final_prediction.detach()

    if prefix_kind == "depth_trajectory" and output.initial_prediction is None:
        raise ValueError("depth_trajectory supervision requires output.initial_prediction (set record_initial_readout=True)")

    prefix_losses = []
    for round_id, pred in sorted(output.prefix_predictions.items()):
        if round_id >= total_rounds:
            continue
        if prefix_kind == "prefix_full_target":
            target_r = velocity_target
        elif prefix_kind == "depth_trajectory":
            assert output.initial_prediction is not None
            frac = float(round_id) / float(total_rounds)
            target_r = (1.0 - frac) * output.initial_prediction.detach() + frac * velocity_target
        elif prefix_kind == "intra_loop_self_distill":
            target_r = teacher_final
        else:
            raise ValueError(f"Unsupported prefix_kind: {prefix_kind!r}")

        l_r = mean_flat((pred - target_r) ** 2).mean()
        prefix_losses.append(l_r)
        metrics[f"loss_prefix_r{round_id}"] = float(l_r.detach().item())

    if not prefix_losses:
        metrics["loss_prefix"] = 0.0
        metrics["loss_total"] = float(l_terminal.detach().item())
        return l_terminal, metrics

    l_prefix = torch.stack(prefix_losses).mean()
    metrics["loss_prefix"] = float(l_prefix.detach().item())

    if denoising_weight_normalization == "sum_to_one":
        denom = float(terminal_weight) + float(prefix_weight)
        if denom <= 0:
            raise ValueError("terminal_weight + prefix_weight must be positive")
        total = (float(terminal_weight) * l_terminal + float(prefix_weight) * l_prefix) / denom
    elif denoising_weight_normalization == "sum":
        total = float(terminal_weight) * l_terminal + float(prefix_weight) * l_prefix
    else:
        raise ValueError(f"Unsupported denoising_weight_normalization: {denoising_weight_normalization!r}")

    metrics["loss_total"] = float(total.detach().item())
    return total, metrics
