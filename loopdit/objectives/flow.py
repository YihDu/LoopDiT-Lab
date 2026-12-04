"""Linear flow-matching objective (repa_sit_linear_v1: clean at t=0, noise at t=1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


def mean_flat(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x, dim=list(range(1, x.ndim)))


@dataclass(frozen=True)
class LinearFlowBatch:
    x_t: torch.Tensor
    noise_time: torch.Tensor  # shape (B,)
    velocity_target: torch.Tensor  # eps - x0
    noise: torch.Tensor
    x0: torch.Tensor


def make_linear_flow_batch(
    x0: torch.Tensor,
    *,
    time_sampling: str = "uniform",
    noise_time: Optional[torch.Tensor] = None,
    noise: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> LinearFlowBatch:
    """Construct x_t = (1 - t) * x0 + t * eps and velocity target v = eps - x0."""
    bsz = x0.shape[0]
    gen_dev = generator.device if generator is not None else x0.device
    if noise_time is None:
        if time_sampling == "uniform":
            t = torch.rand((bsz,), device=gen_dev, dtype=torch.float32, generator=generator).to(device=x0.device, dtype=x0.dtype)
        elif time_sampling == "lognormal":
            rnd = torch.randn((bsz,), device=gen_dev, dtype=torch.float32, generator=generator).to(device=x0.device, dtype=x0.dtype)
            sigma = rnd.exp()
            t = sigma / (1.0 + sigma)
        else:
            raise ValueError(f"Unsupported time_sampling: {time_sampling!r}")
    else:
        t = noise_time.to(device=x0.device, dtype=x0.dtype).reshape(bsz)

    if noise is None:
        eps = torch.randn(x0.shape, device=gen_dev, dtype=torch.float32, generator=generator).to(device=x0.device, dtype=x0.dtype)
    else:
        eps = noise.to(device=x0.device, dtype=x0.dtype)

    t_view = t.view(bsz, *([1] * (x0.ndim - 1)))
    x_t = (1.0 - t_view) * x0 + t_view * eps
    v_target = eps - x0
    return LinearFlowBatch(x_t=x_t, noise_time=t, velocity_target=v_target, noise=eps, x0=x0)


def reconstruct_x0_from_velocity(
    x_t: torch.Tensor, noise_time: torch.Tensor, v_pred: torch.Tensor
) -> torch.Tensor:
    """Under x_t = (1-t)x0 + t*eps and v = eps - x0, x0 = x_t - t * v."""
    t_view = noise_time.view(x_t.shape[0], *([1] * (x_t.ndim - 1))).to(dtype=x_t.dtype, device=x_t.device)
    return x_t - t_view * v_pred
