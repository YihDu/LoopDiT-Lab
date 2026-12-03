"""Terminal and prefix_full_target denoising supervision with explicit weight normalization."""
from __future__ import annotations

from typing import Any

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

    if prefix_kind != "prefix_full_target":
        raise ValueError(f"Unsupported prefix_kind in P2: {prefix_kind!r}")

    prefix_losses = []
    for round_id, pred in sorted(output.prefix_predictions.items()):
        l_r = mean_flat((pred - velocity_target) ** 2).mean()
        prefix_losses.append(l_r)
        metrics[f"loss_prefix_r{round_id}"] = float(l_r.detach().item())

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
