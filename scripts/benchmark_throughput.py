#!/usr/bin/env python3
"""Measure per-config training & generation throughput, peak memory, and per-update/sample cost -> THROUGHPUT.csv.

Usage (GPU):
  PYTHONPATH=. python scripts/benchmark_throughput.py \
    --device cuda --precision bf16 --world-size 1 \
    --per-device-batch-size 32 --train-steps 10 --warmup-steps 2 \
    --gen-samples 16 --gen-batch-size 16 --output docs/THROUGHPUT.csv

Usage (CPU dry-run smoke):
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python scripts/benchmark_throughput.py \
    --device cpu --precision fp32 --configs BASE-D8 LOOP-S2 \
    --per-device-batch-size 2 --train-steps 2 --warmup-steps 1 \
    --gen-samples 2 --gen-batch-size 2 --gen-steps 2 --output /tmp/throughput_cpu_smoke.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from generate import generate_samples_for_ids
from loopdit.config import load_yaml, validate_config
from loopdit.models.looped_sit import build_model_from_config
from loopdit.objectives.flow import make_linear_flow_batch
from loopdit.objectives.prefix import compute_denoising_loss
from loopdit.training.budget import estimate_sit_forward_flops
from loopdit.training.randomness import RNGStreams, sample_training_rounds

DEFAULT_CONFIG_IDS = ["BASE-D12", "BASE-D8", "LOOP-U2", "LOOP-S2", "LOOP-VR", "LOOP-VH"]

CSV_COLUMNS = [
    "config_id",
    "device",
    "device_name",
    "world_size",
    "precision",
    "physical_blocks",
    "mean_executed_blocks",
    "params_m",
    "global_batch_size",
    "per_device_batch_size",
    "grad_accum_steps",
    "train_steps_measured",
    "train_sec_per_step",
    "train_samples_per_sec",
    "train_est_gflops_per_sample",
    "train_est_tflops_per_update",
    "train_achieved_tflops",
    "train_peak_mem_mb",
    "eval_K",
    "eval_num_steps",
    "eval_cfg_scale",
    "gen_samples_measured",
    "gen_sec_per_sample",
    "gen_est_gflops_per_sample",
    "gen_peak_mem_mb",
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def benchmark_single_config(
    config_id: str,
    train_yaml: Path,
    *,
    device_str: str = "cpu",
    precision: str = "bf16",
    world_size: int = 1,
    per_device_batch_size: int = 4,
    grad_accum_override: Optional[int] = None,
    warmup_steps: int = 2,
    train_steps: int = 5,
    gen_samples: int = 8,
    gen_batch_size: int = 8,
    gen_steps_override: Optional[int] = None,
    eval_k_override: Optional[int] = None,
) -> dict[str, Any]:
    cfg = load_yaml(train_yaml)
    validate_config(cfg, require_resolved_assets=False)

    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for benchmark_throughput.py, but torch.cuda.is_available() is False.")
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"

    use_bf16 = precision == "bf16" and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    model = build_model_from_config(cfg).to(dev)
    model.train()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    global_bs = int(cfg["training"]["global_batch_size"])
    if grad_accum_override is not None:
        grad_accum = int(grad_accum_override)
    else:
        denom = world_size * per_device_batch_size
        grad_accum = max(1, global_bs // denom) if global_bs % denom == 0 else 1

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        betas=tuple(cfg["training"]["betas"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        eps=float(cfg["training"]["epsilon"]),
    )

    latent_shape = tuple(int(x) for x in cfg["data"]["latent_shape"])
    num_classes = int(cfg["model"]["num_classes"])
    rng = RNGStreams(int(cfg["training"]["seed"]), rank=0)
    loop_values = [int(v) for v in cfg["loop_train"]["values"]]
    mean_r = sum(loop_values) / len(loop_values)
    phys_blocks = model.prelude_depth + model.core_depth + model.coda_depth
    mean_exec_blocks = (
        model.prelude_depth + model.core_depth * mean_r + model.coda_depth
        if model.topology_kind == "sandwich"
        else phys_blocks
    )
    obj_cfg = cfg["objective"]
    prefix_cfg = obj_cfg["prefix"]

    def _run_one_update(step_idx: int) -> float:
        optimizer.zero_grad(set_to_none=True)
        r_rounds = sample_training_rounds(
            loop_values,
            rng.get("loop_r"),
            synchronized_across_ranks=False,
            device=dev,
        )
        plan = model.make_plan(num_rounds=r_rounds, request_kind="full_rollout")
        total_step_flops = 0.0
        for _ in range(grad_accum):
            x0_cpu = torch.randn((per_device_batch_size, *latent_shape), dtype=torch.float32)
            y = torch.randint(0, num_classes, (per_device_batch_size,), device=dev, dtype=torch.long)
            batch = make_linear_flow_batch(
                x0_cpu,
                time_sampling=str(obj_cfg.get("time_sampling", "uniform")),
                generator=rng.get("diffusion"),
            )
            x_t = batch.x_t.to(dev)
            t = batch.noise_time.to(dev)
            target = batch.velocity_target.to(dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_bf16):
                out = model(x_t, t, y, loop_plan=plan)
                loss, _ = compute_denoising_loss(
                    out,
                    target,
                    prefix_kind=str(prefix_cfg.get("kind", "none")),
                    terminal_weight=float(obj_cfg.get("terminal_weight", 1.0)),
                    prefix_weight=float(prefix_cfg.get("weight", 0.0)),
                    denoising_weight_normalization=str(obj_cfg.get("denoising_weight_normalization", "sum_to_one")),
                )
                (loss / grad_accum).backward()
            fwd_info = estimate_sit_forward_flops(
                batch_size=per_device_batch_size,
                num_tokens=model.x_embedder.num_patches,
                hidden_size=model.hidden_size,
                mlp_ratio=model.mlp_ratio,
                in_channels=model.in_channels,
                patch_size=model.patch_size,
                out_channels=model.out_channels,
                prelude_blocks=model.prelude_depth,
                core_blocks=model.core_depth * (r_rounds if model.topology_kind == "sandwich" else 0),
                coda_blocks=model.coda_depth,
                readout_calls=1,
            )
            # Standard 3x forward (1x fwd + 2x bwd) training FLOPs approximation
            total_step_flops += 3.0 * fwd_info["total_forward_flops"] * world_size
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
        optimizer.step()
        return total_step_flops

    for s in range(warmup_steps):
        _run_one_update(s)

    _sync(dev)
    _reset_peak_mem(dev)
    t0 = time.perf_counter()
    measured_flops_total = 0.0
    for s in range(train_steps):
        measured_flops_total += _run_one_update(warmup_steps + s)
    _sync(dev)
    train_elapsed = time.perf_counter() - t0
    train_peak_mem = _peak_mem_mb(dev)

    effective_batch = world_size * per_device_batch_size * grad_accum
    sec_per_step = train_elapsed / max(1, train_steps)
    samples_per_sec = effective_batch / max(sec_per_step, 1e-12)
    tflops_per_update = (measured_flops_total / max(1, train_steps)) / 1e12
    gflops_per_sample = (tflops_per_update * 1e3) / max(1, effective_batch)
    achieved_tflops = tflops_per_update / max(sec_per_step, 1e-12)

    # Generation throughput measurement at representative K
    eval_k = int(eval_k_override) if eval_k_override is not None else int(round(mean_r))
    if model.topology_kind == "dense":
        eval_k = 1
    eval_steps = int(gen_steps_override) if gen_steps_override is not None else int(cfg["inference"]["num_steps"])

    _sync(dev)
    _reset_peak_mem(dev)
    with torch.no_grad():
        _, _, gen_report = generate_samples_for_ids(
            model,
            cfg,
            list(range(gen_samples)),
            num_rounds=eval_k,
            eval_seed=101,
            batch_size=min(gen_batch_size, gen_samples),
            device=device_str,
            num_steps_override=eval_steps,
        )
    _sync(dev)
    gen_peak_mem = _peak_mem_mb(dev)

    return {
        "config_id": config_id,
        "device": device_str,
        "device_name": dev_name,
        "world_size": world_size,
        "precision": "bf16" if use_bf16 else "fp32",
        "physical_blocks": phys_blocks,
        "mean_executed_blocks": round(mean_exec_blocks, 2),
        "params_m": round(params_m, 3),
        "global_batch_size": effective_batch,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum_steps": grad_accum,
        "train_steps_measured": train_steps,
        "train_sec_per_step": round(sec_per_step, 6),
        "train_samples_per_sec": round(samples_per_sec, 4),
        "train_est_gflops_per_sample": round(gflops_per_sample, 4),
        "train_est_tflops_per_update": round(tflops_per_update, 6),
        "train_achieved_tflops": round(achieved_tflops, 4),
        "train_peak_mem_mb": round(train_peak_mem, 2),
        "eval_K": eval_k,
        "eval_num_steps": eval_steps,
        "eval_cfg_scale": float(cfg["inference"]["cfg_scale"]),
        "gen_samples_measured": gen_samples,
        "gen_sec_per_sample": round(float(gen_report["measured_latency_sec_per_sample"]), 6),
        "gen_est_gflops_per_sample": round(float(gen_report["estimated_gen_flops_per_sample"]) / 1e9, 4),
        "gen_peak_mem_mb": round(gen_peak_mem, 2),
    }


def write_throughput_csv(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LoopDiT-Lab training & generation throughput.")
    parser.add_argument("--compiled-dir", type=Path, default=Path("configs/compiled"))
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIG_IDS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--per-device-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=10)
    parser.add_argument("--gen-samples", type=int, default=16)
    parser.add_argument("--gen-batch-size", type=int, default=16)
    parser.add_argument("--gen-steps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("docs/THROUGHPUT.csv"))
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for cid in args.configs:
        yaml_path = args.compiled_dir / f"{cid}.train.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(f"Compiled train config not found: {yaml_path}")
        row = benchmark_single_config(
            cid,
            yaml_path,
            device_str=args.device,
            precision=args.precision,
            world_size=args.world_size,
            per_device_batch_size=args.per_device_batch_size,
            grad_accum_override=args.grad_accum_steps,
            warmup_steps=args.warmup_steps,
            train_steps=args.train_steps,
            gen_samples=args.gen_samples,
            gen_batch_size=args.gen_batch_size,
            gen_steps_override=args.gen_steps,
        )
        rows.append(row)
        print(
            f"{cid:10s} | train={row['train_sec_per_step']:.4f}s/step ({row['train_samples_per_sec']:.1f} img/s, "
            f"{row['train_peak_mem_mb']:.0f} MB) | gen(K={row['eval_K']})={row['gen_sec_per_sample']:.4f}s/img"
        )

    write_throughput_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
