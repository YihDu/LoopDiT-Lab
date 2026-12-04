#!/usr/bin/env python3
"""4-GPU DDP overnight worker for LoopDiT-Lab: trains with exact resume, extracts EMA milestones,
runs val-1024 paired multi-depth probes + adaptive dynamic stopping Pareto evaluation.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from loopdit.config import canonical_config_hash, save_yaml, validate_config
from loopdit.evaluation.registry import compile_experiment_registry
from loopdit.storage.layout import (
    atomic_json,
    build_manifest,
    checkpoint_dir,
    latest_checkpoint,
    read_json,
    read_jsonl,
    run_dir,
)
from scripts.eval_overnight_probe import evaluate_dynamic_stopping, evaluate_val_probe
from train import run_training

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", default="overnight_20261204")
    p.add_argument("--phase", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--atlas-arm", required=True)
    p.add_argument("--base-config", type=Path, required=True)
    p.add_argument("--runs-root", type=Path, default=Path("/data/dyh/loopdit/runs"))
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--milestones", type=str, required=True, help="Comma-separated milestone steps")
    p.add_argument("--per-gpu-bs", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--modern", action="store_true", help="Apply Modern SiT primitives (RMSNorm, SwiGLU, 2D-RoPE, QK-Norm)")
    p.add_argument("--scale", choices=["S", "B"], default="S", help="Model scale (S=384d, B=768d/640d)")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    milestones = sorted({int(x.strip()) for x in a.milestones.split(",") if x.strip()})
    entries = compile_experiment_registry(a.base_config, ROOT / "configs/experiment_atlas.yaml", require_resolved_assets=False)
    cfg = copy.deepcopy(next(e["train_config"] for e in entries if e["id"] == a.atlas_arm))
    if a.modern:
        cfg["model"].update(norm="rmsnorm", ffn="swiglu", pos_embed="rope_2d", qk_norm=True)
    if a.scale == "B":
        width = 640 if a.atlas_arm == "BASE-TALL-D12" else 768
        cfg["model"].update(size="B", hidden_size=width, final_hidden_size=width, num_heads=10 if width == 640 else 12)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    global_bs = world * a.per_gpu_bs * a.grad_accum
    cfg["training"].update(
        seed=a.seed,
        global_batch_size=global_bs,
        per_device_batch_size=a.per_gpu_bs,
        grad_accumulation_steps=a.grad_accum,
    )
    validate_config(cfg, require_resolved_assets=False)
    cfg_hash = canonical_config_hash(cfg)

    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    if world > 1:
        dist.init_process_group("nccl")

    rdir = run_dir(a.runs_root, a.campaign, a.phase, a.arm, a.seed)
    job_meta = {
        "arm_id": a.arm,
        "atlas_arm": a.atlas_arm,
        "gpus_per_run": world,
        "nodes": 1,
        "gpus_per_node": world,
        "per_gpu_batch_size": a.per_gpu_bs,
        "grad_accum_steps": a.grad_accum,
        "global_batch_size": global_bs,
        "train_steps": a.steps,
        "milestone_steps": milestones,
    }
    manifest = build_manifest(a.campaign, a.phase, job_meta, a.seed, config_hash=cfg_hash)

    try:
        prev = read_json(rdir / "run_manifest.json", {})
        if prev.get("status") == "completed" and prev.get("config_hash") == cfg_hash:
            if rank == 0:
                print(f"[SKIP] {a.arm} already completed at {rdir}", flush=True)
            return

        if rank == 0:
            rdir.mkdir(parents=True, exist_ok=True)
            manifest["status"] = "running"
            atomic_json(rdir / "run_manifest.json", manifest)
            save_yaml(cfg, rdir / "resolved_train.yaml")
        if world > 1:
            dist.barrier()

        resume = latest_checkpoint(rdir)
        done_steps = int(resume.name.removeprefix("ckpt_step_")) if resume else 0
        if rank == 0 and done_steps > 0:
            rows = read_jsonl(rdir / "train_metrics.jsonl")
            (rdir / "train_metrics.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows if int(r.get("step", 0)) <= done_steps),
                encoding="utf-8",
            )
            print(f"[RESUME] {a.arm} from step {done_steps} -> {a.steps}", flush=True)
        if world > 1:
            dist.barrier()

        if done_steps < a.steps:
            run_training(
                cfg,
                output_dir=rdir,
                max_steps=a.steps,
                device=device,
                per_device_batch_size=a.per_gpu_bs,
                grad_accumulation_steps=a.grad_accum,
                save_every=0,
                resume_from=resume,
                milestone_steps=milestones,
                checkpoint_root=rdir / "checkpoints",
                metrics_path=rdir / "train_metrics.jsonl",
            )

        if rank == 0:
            resolved_cfg_path = rdir / "resolved_train.yaml"
            for ms in milestones:
                cp = checkpoint_dir(rdir, ms)
                if not (cp / "COMPLETED").is_file():
                    continue
                if not (cp / "ema.pt").is_file():
                    payload = torch.load(cp / "checkpoint.pt", map_location="cpu", weights_only=False)
                    tmp = cp / ".ema.pt.tmp"
                    torch.save({"ema": payload["ema"], "step": ms, "config_hash": cfg_hash}, tmp)
                    os.replace(tmp, cp / "ema.pt")
                print(f"[EVAL] {a.arm} val-1024 probe @ step {ms}", flush=True)
                evaluate_val_probe(
                    config_path=resolved_cfg_path,
                    checkpoint_dir=cp,
                    run_dir=rdir,
                    device=device,
                    batch_size=64,
                )

            final_cp = checkpoint_dir(rdir, milestones[-1])
            if cfg["model"]["topology"]["kind"] == "sandwich" and (final_cp / "COMPLETED").is_file():
                print(f"[EVAL] {a.arm} adaptive dynamic stopping Pareto @ step {milestones[-1]}", flush=True)
                evaluate_dynamic_stopping(
                    config_path=resolved_cfg_path,
                    checkpoint_dir=final_cp,
                    output_json=rdir / "eval" / "dynamic_stopping_pareto.json",
                    device=device,
                    batch_size=64,
                )

            manifest["status"] = "completed"
            atomic_json(rdir / "run_manifest.json", manifest)
            print(f"[DONE] {a.arm} completed successfully!", flush=True)
    except Exception as exc:
        if rank == 0:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            atomic_json(rdir / "run_manifest.json", manifest)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
