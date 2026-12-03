"""Paired denoising probes with fixed sample_id -> (x0, noise, noise_time) and noise-bin breakdown."""
from __future__ import annotations

from typing import Any, Sequence

import torch

from loopdit.models.loop_plan import LoopPlan
from loopdit.models.looped_sit import LoopedSiT
from loopdit.objectives.flow import make_linear_flow_batch, mean_flat, reconstruct_x0_from_velocity
from loopdit.training.randomness import sample_id_to_seed

DEFAULT_NOISE_BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


@torch.no_grad()
def run_paired_denoising_probe(
    model: LoopedSiT,
    x0: torch.Tensor,
    y: torch.Tensor,
    sample_ids: Sequence[int | str],
    *,
    loop_plan: LoopPlan,
    probe_seed: int = 101,
    noise_bins: Sequence[tuple[float, float]] = DEFAULT_NOISE_BINS,
) -> dict[str, Any]:
    """Evaluate velocity MSE, relative error, and x0-reconstruction probe on paired noise/time."""
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x0_dev = x0.to(device=device, dtype=dtype)
    y_dev = y.to(device=device, dtype=torch.long)

    bsz = x0_dev.shape[0]
    assert len(sample_ids) == bsz

    noises = []
    times = []
    for sid in sample_ids:
        g_t = torch.Generator(device="cpu").manual_seed(sample_id_to_seed(probe_seed, sid, "probe_t"))
        g_n = torch.Generator(device="cpu").manual_seed(sample_id_to_seed(probe_seed, sid, "probe_noise"))
        times.append(torch.rand((1,), generator=g_t, dtype=torch.float32))
        noises.append(torch.randn(x0.shape[1:], generator=g_n, dtype=torch.float32))

    noise_time = torch.cat(times, dim=0).to(device=device, dtype=dtype)
    noise = torch.stack(noises, dim=0).to(device=device, dtype=dtype)
    flow_batch = make_linear_flow_batch(x0_dev, noise_time=noise_time, noise=noise)

    out = model(flow_batch.x_t, flow_batch.noise_time, y_dev, loop_plan=loop_plan, record_trace=True)
    v_pred = out.final_prediction.float()
    v_tgt = flow_batch.velocity_target.float()
    v_mse_per = mean_flat((v_pred - v_tgt) ** 2)
    v_rel_per = v_mse_per / mean_flat(v_tgt**2).clamp_min(1e-12)

    x0_hat = reconstruct_x0_from_velocity(flow_batch.x_t.float(), flow_batch.noise_time.float(), v_pred)
    x0_mse_per = mean_flat((x0_hat - x0_dev.float()) ** 2)

    t_cpu = flow_batch.noise_time.float().cpu()
    bins_report: dict[str, Any] = {}
    for lo, hi in noise_bins:
        if hi >= 1.0:
            mask = (t_cpu >= lo) & (t_cpu <= hi)
        else:
            mask = (t_cpu >= lo) & (t_cpu < hi)
        count = int(mask.sum().item())
        key = f"[{lo:.2f},{hi:.2f})"
        if count > 0:
            bins_report[key] = {
                "count": count,
                "v_mse": float(v_mse_per.cpu()[mask].mean().item()),
                "v_rel_mse": float(v_rel_per.cpu()[mask].mean().item()),
                "x0_recon_mse": float(x0_mse_per.cpu()[mask].mean().item()),
            }
        else:
            bins_report[key] = {"count": 0, "v_mse": None, "v_rel_mse": None, "x0_recon_mse": None}

    return {
        "target_definition": "velocity_eps_minus_x0_linear_clean0_noise1",
        "num_samples": bsz,
        "probe_seed": probe_seed,
        "v_mse_mean": float(v_mse_per.mean().item()),
        "v_rel_mse_mean": float(v_rel_per.mean().item()),
        "x0_recon_mse_mean": float(x0_mse_per.mean().item()),
        "noise_bins": bins_report,
        "trace_metadata": out.trace_metadata,
        "cost_events": out.cost_events,
    }
