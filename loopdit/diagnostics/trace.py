"""Side-effect-free residual write diagnostics."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_residual_step_stats(state_in: torch.Tensor, state_out: torch.Tensor) -> dict[str, float]:
    """Compute norm, relative delta norm, and cosine similarity without perturbing autograd."""
    h_in = state_in.detach().float()
    h_out = state_out.detach().float()
    delta = h_out - h_in

    in_norm = h_in.norm(dim=-1).mean().item()
    out_norm = h_out.norm(dim=-1).mean().item()
    delta_norm = delta.norm(dim=-1).mean().item()
    rel_delta = delta_norm / max(in_norm, 1e-12)
    cos_in_out = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
    cos_in_delta = F.cosine_similarity(h_in, delta, dim=-1).mean().item()

    return {
        "in_norm": float(in_norm),
        "out_norm": float(out_norm),
        "delta_norm": float(delta_norm),
        "rel_delta_norm": float(rel_delta),
        "cos_in_out": float(cos_in_out),
        "cos_in_delta": float(cos_in_delta),
    }
