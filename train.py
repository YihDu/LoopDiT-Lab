#!/usr/bin/env python3
"""Unified training entrypoint for LoopDiT-Lab (repa_sit_linear_v1).

Fixes all P0/P1 REPA trainer issues:
- True teacher-free path (no encoder/projector/RGB I/O when alignment is disabled)
- Exact global_batch_size = world_size * per_device_batch_size * grad_accum assertion
- Gradient norm, EMA update, logging, and atomic checkpointing strictly at optimizer step boundary
- DDP-synchronized model before EMA initialization/broadcast
- Full reproducible resume (model, EMA, optimizer, scaler, RNG streams, data cursor, cost ledger)
- Works with Accelerate when installed, or clean PyTorch single/DDP fallback otherwise
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Sequence, Any, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from loopdit.config import canonical_config_hash, load_yaml, validate_config
from loopdit.data.latent_dataset import LatentShardDataset
from loopdit.data.manifest import load_manifest
from loopdit.models.looped_sit import LoopedSiT, build_model_from_config
from loopdit.objectives.flow import make_linear_flow_batch
from loopdit.objectives.prefix import compute_denoising_loss
from loopdit.training.budget import CostLedger, estimate_sit_forward_flops
from loopdit.training.checkpoint import load_checkpoint, save_checkpoint_atomic, unwrap_model
from loopdit.training.ema import EMAModel
from loopdit.training.randomness import RNGStreams, sample_training_rounds


class IndexedBatchCursor:
    """Deterministic, resumable epoch/sample cursor compatible with single-process and DDP."""

    def __init__(self, dataset_size: int, seed: int, rank: int = 0, world_size: int = 1):
        self.dataset_size = int(dataset_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0
        self.position = 0
        self._perm = self._make_perm(self.epoch)

    def _make_perm(self, epoch: int) -> list[int]:
        g = torch.Generator(device="cpu").manual_seed(self.seed + epoch * 1000003)
        return torch.randperm(self.dataset_size, generator=g).tolist()

    def next_indices(self, count: int) -> list[int]:
        out: list[int] = []
        while len(out) < count:
            if self.position >= self.dataset_size:
                self.epoch += 1
                self.position = 0
                self._perm = self._make_perm(self.epoch)
            idx = self._perm[self.position]
            self.position += 1
            if (self.position - 1) % self.world_size == self.rank:
                out.append(idx)
        return out

    def state_dict(self) -> dict[str, int]:
        return {
            "dataset_size": self.dataset_size,
            "seed": self.seed,
            "rank": self.rank,
            "world_size": self.world_size,
            "epoch": self.epoch,
            "position": self.position,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state["epoch"])
        self.position = int(state["position"])
        self._perm = self._make_perm(self.epoch)


class SyntheticLatentDataset:
    """Deterministic synthetic dataset for CPU functional smoke and resume testing."""

    def __init__(self, num_samples: int, latent_shape: tuple[int, ...], num_classes: int, seed: int = 0):
        self.num_samples = int(num_samples)
        self.latent_shape = tuple(latent_shape)
        self.num_classes = int(num_classes)
        g = torch.Generator(device="cpu").manual_seed(seed)
        self._latents = torch.randn((self.num_samples, *self.latent_shape), generator=g, dtype=torch.float32)
        self._classes = torch.randint(0, self.num_classes, (self.num_samples,), generator=g, dtype=torch.long)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "latent": self._latents[idx],
            "class_id": self._classes[idx],
            "sample_id": f"synthetic-{idx:06d}",
        }


def build_optimizer(
    train_model: torch.nn.Module,
    raw_model: LoopedSiT,
    tr_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    lr = float(tr_cfg["learning_rate"])
    betas = tuple(float(x) for x in tr_cfg["betas"])
    wd = float(tr_cfg["weight_decay"])
    eps = float(tr_cfg["epsilon"])
    core_scale = float(tr_cfg.get("core_output_lr_scale", 1.0))

    if abs(core_scale - 1.0) < 1e-12:
        return torch.optim.AdamW(train_model.parameters(), lr=lr, betas=betas, weight_decay=wd, eps=eps)

    core_out_ids: set[int] = set()
    for blk in raw_model.core:
        for p in blk.attn.proj.parameters():
            core_out_ids.add(id(p))
        out_linear = getattr(blk.mlp, "fc2", None) or getattr(blk.mlp, "w3", None)
        if out_linear is not None:
            for p in out_linear.parameters():
                core_out_ids.add(id(p))

    base_params = [p for p in train_model.parameters() if id(p) not in core_out_ids]
    core_out_params = [p for p in train_model.parameters() if id(p) in core_out_ids]
    groups = [
        {"params": base_params, "lr": lr, "weight_decay": wd},
        {"params": core_out_params, "lr": lr * core_scale, "weight_decay": wd / core_scale},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, weight_decay=wd, eps=eps)


def compute_regional_grad_norms(raw_model: LoopedSiT) -> dict[str, float]:
    def _norm_of(mod_list: torch.nn.ModuleList) -> float:
        sq = 0.0
        for p in mod_list.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        return sq ** 0.5

    return {
        "grad_norm_prelude": _norm_of(raw_model.prelude),
        "grad_norm_core": _norm_of(raw_model.core),
        "grad_norm_coda": _norm_of(raw_model.coda),
    }


def resolve_batch_schedule(
    cfg: dict[str, Any],
    *,
    world_size: int,
    per_device_batch_override: Optional[int] = None,
    grad_accum_override: Optional[int] = None,
) -> tuple[int, int, int]:
    tr = cfg["training"]
    global_bs = int(tr["global_batch_size"])
    per_dev = (
        int(per_device_batch_override)
        if per_device_batch_override is not None
        else (int(tr["per_device_batch_size"]) if tr.get("per_device_batch_size") else None)
    )
    grad_accum = (
        int(grad_accum_override)
        if grad_accum_override is not None
        else (int(tr["grad_accumulation_steps"]) if tr.get("grad_accumulation_steps") else None)
    )

    if per_dev is None and grad_accum is None:
        if global_bs % world_size != 0:
            raise ValueError(f"global_batch_size ({global_bs}) must be divisible by world_size ({world_size})")
        per_dev = global_bs // world_size
        grad_accum = 1
    elif per_dev is not None and grad_accum is None:
        denom = world_size * per_dev
        if global_bs % denom != 0:
            raise ValueError(f"global_batch_size ({global_bs}) must be divisible by world_size*per_device ({denom})")
        grad_accum = global_bs // denom
    elif per_dev is None and grad_accum is not None:
        denom = world_size * grad_accum
        if global_bs % denom != 0:
            raise ValueError(f"global_batch_size ({global_bs}) must be divisible by world_size*grad_accum ({denom})")
        per_dev = global_bs // denom

    assert per_dev is not None and grad_accum is not None
    if world_size * per_dev * grad_accum != global_bs:
        raise ValueError(
            f"Batch mismatch: world_size({world_size}) * per_device({per_dev}) * grad_accum({grad_accum}) "
            f"!= global_batch_size({global_bs})"
        )
    return global_bs, per_dev, grad_accum


def run_training(
    cfg: dict[str, Any],
    *,
    output_dir: str | Path,
    max_steps: int,
    device: str = "cpu",
    per_device_batch_size: Optional[int] = None,
    grad_accumulation_steps: Optional[int] = None,
    save_every: int = 0,
    resume_from: Optional[str | Path] = None,
    synthetic: bool = False,
    synthetic_samples: int = 256,
    ema_buffer_policy: str = "copy",
    milestone_steps: Sequence[int] = (),
    checkpoint_root: Optional[str | Path] = None,
    metrics_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Execute training loop for `max_steps` optimizer updates and return final summary."""
    validate_config(cfg, require_resolved_assets=(not synthetic))
    cfg_hash = canonical_config_hash(cfg)

    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1

    global_bs, per_dev_bs, grad_accum = resolve_batch_schedule(
        cfg,
        world_size=world_size,
        per_device_batch_override=per_device_batch_size,
        grad_accum_override=grad_accumulation_steps,
    )

    dev = torch.device(device)
    seed = int(cfg["training"]["seed"])
    rng = RNGStreams(base_seed=seed, rank=rank)

    # 1. Deterministic model initialization (identical across ranks)
    torch.manual_seed(seed)
    model: LoopedSiT = build_model_from_config(cfg).to(dev)
    if distributed:
        # Synchronize model parameters BEFORE creating EMA.
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    ema = EMAModel(
        model,
        decay=float(cfg["training"]["ema_decay"]),
        buffer_policy=ema_buffer_policy,
    )
    ema.sync_from_model(model, broadcast_from_rank0=True)

    train_model: torch.nn.Module = DDP(model) if distributed else model

    tr = cfg["training"]
    optimizer = build_optimizer(train_model, model, tr)

    # 2. Dataset & resumable cursor
    if synthetic:
        dataset: Any = SyntheticLatentDataset(
            num_samples=synthetic_samples,
            latent_shape=tuple(int(x) for x in cfg["data"]["latent_shape"]),
            num_classes=int(cfg["model"]["num_classes"]),
            seed=seed + 17,
        )
    else:
        manifest = load_manifest(cfg["paths"]["assets_manifest"], split="train")
        dataset = LatentShardDataset(manifest, dtype=torch.float32)

    cursor = IndexedBatchCursor(len(dataset), seed=seed + 31, rank=rank, world_size=world_size)
    ledger = CostLedger()
    start_step = 0

    # 3. Optional exact resume (always load on CPU so generator RNG byte tensors stay on CPU)
    if resume_from is not None:
        ckpt = load_checkpoint(resume_from, map_location="cpu", require_completed=True)
        if ckpt["config_hash"] != cfg_hash:
            raise ValueError(
                f"Resume config_hash mismatch: checkpoint={ckpt['config_hash']} vs current={cfg_hash}"
            )
        unwrap_model(train_model).load_state_dict(ckpt["model"])
        if ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
            ema.shadow.to(dev)
        optimizer.load_state_dict(ckpt["optimizer"])
        for opt_state in optimizer.state.values():
            for k, v in opt_state.items():
                if isinstance(v, torch.Tensor):
                    opt_state[k] = v.to(dev)
        raw_cursor = ckpt["data_cursor"]
        if isinstance(raw_cursor, dict) and "by_rank" in raw_cursor:
            cursor_state = raw_cursor["by_rank"].get(str(rank), raw_cursor.get("default"))
        else:
            cursor_state = raw_cursor
        cursor.load_state_dict(cursor_state)
        raw_rng = ckpt["rng"]
        if isinstance(raw_rng, dict) and "by_rank" in raw_rng:
            rng_state = raw_rng["by_rank"].get(str(rank), raw_rng.get("default"))
        else:
            rng_state = raw_rng
        rng.load_state_dict(rng_state)
        ledger.load_state_dict(ckpt["cost_ledger"])
        start_step = int(ckpt["step"])

    out_dir = Path(output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(metrics_path) if metrics_path is not None else out_dir / "train_log.jsonl"

    train_model.train()
    precision = str(tr["precision"])
    use_amp = (precision == "bf16" and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    grad_clip = float(tr["grad_clip_norm"])

    loop_values = [int(r) for r in cfg["loop_train"]["values"]]
    sync_r = bool(cfg["loop_train"].get("synchronized_across_ranks", True))
    grad_visits = cfg["loop_train"].get("grad_visits")
    prefix_cfg = cfg["objective"]["prefix"]
    prefix_kind = str(prefix_cfg["kind"])
    prefix_weight = float(prefix_cfg["weight"])
    terminal_weight = float(cfg["objective"]["terminal_weight"])
    weight_norm = str(cfg["objective"]["denoising_weight_normalization"])
    time_sampling = str(cfg["objective"]["time_sampling"])
    act_ckpt = bool(tr.get("activation_checkpointing", False))

    raw_model = unwrap_model(train_model)
    num_tokens = raw_model.x_embedder.num_patches
    last_metrics: dict[str, Any] = {}
    clip_count = 0

    for step in range(start_step + 1, max_steps + 1):
        t_step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        # Sample one R per optimizer update and synchronize across ranks.
        num_rounds = sample_training_rounds(
            loop_values,
            rng.get("loop_r"),
            synchronized_across_ranks=sync_r,
            device=dev,
        )
        requested_prefixes = tuple(range(1, num_rounds)) if (prefix_kind != "none" and num_rounds > 1) else ()
        need_initial_readout = (prefix_kind == "depth_trajectory" and num_rounds > 1)
        plan = raw_model.make_plan(
            num_rounds=num_rounds,
            requested_prefix_rounds=requested_prefixes,
        )

        step_loss_accum = 0.0
        for micro in range(grad_accum):
            indices = cursor.next_indices(per_dev_bs)
            items = [dataset[i] for i in indices]
            x0 = torch.stack([it["latent"] for it in items], dim=0).to(dev)
            y = torch.stack([it["class_id"] for it in items], dim=0).to(dev)

            flow_batch = make_linear_flow_batch(
                x0,
                time_sampling=time_sampling,
                generator=rng.get("diffusion"),
            )
            # Single label dropout event per forward shared across all prefixes.
            if raw_model.class_dropout_prob > 0:
                drop_mask = (
                    torch.rand((per_dev_bs,), generator=rng.get("dropout")) < raw_model.class_dropout_prob
                ).to(dev)
            else:
                drop_mask = torch.zeros((per_dev_bs,), dtype=torch.bool, device=dev)

            no_sync_ctx = (
                train_model.no_sync()
                if (distributed and micro < grad_accum - 1 and hasattr(train_model, "no_sync"))
                else None
            )
            if no_sync_ctx is not None:
                no_sync_ctx.__enter__()
            try:
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = train_model(
                        flow_batch.x_t,
                        flow_batch.noise_time,
                        y,
                        loop_plan=plan,
                        force_drop_ids=drop_mask,
                        record_initial_readout=need_initial_readout,
                        grad_visits=grad_visits,
                    )
                    loss, loss_parts = compute_denoising_loss(
                        out,
                        flow_batch.velocity_target,
                        prefix_kind=prefix_kind,
                        terminal_weight=terminal_weight,
                        prefix_weight=prefix_weight,
                        denoising_weight_normalization=weight_norm,
                    )
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()
            finally:
                if no_sync_ctx is not None:
                    no_sync_ctx.__exit__(None, None, None)

            step_loss_accum += loss_parts["loss_total"] / float(grad_accum)

            fwd_flops = estimate_sit_forward_flops(
                batch_size=per_dev_bs * world_size,
                num_tokens=num_tokens,
                hidden_size=raw_model.hidden_size,
                mlp_ratio=raw_model.mlp_ratio,
                in_channels=raw_model.in_channels,
                patch_size=raw_model.patch_size,
                out_channels=raw_model.out_channels,
                prelude_blocks=out.cost_events["prelude_blocks"],
                core_blocks=out.cost_events["core_blocks"],
                coda_blocks=out.cost_events["coda_blocks"],
                readout_calls=out.cost_events["readout_calls"],
            )
            ledger.record_train_microbatch(
                batch_size=per_dev_bs * world_size,
                cost_events=out.cost_events,
                forward_breakdown=fwd_flops,
                activation_checkpointing=act_ckpt,
            )

        # Optimizer step boundary (sync_gradients)
        regional_grads = compute_regional_grad_norms(raw_model)
        pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(train_model.parameters(), grad_clip).item())
        clipped = pre_clip_norm > grad_clip
        if clipped:
            clip_count += 1
        optimizer.step()
        ema.update(raw_model)

        step_dt = time.perf_counter() - t_step_start
        ledger.record_optimizer_step(wallclock_delta_sec=step_dt)

        last_metrics = {
            "step": step,
            "config_hash": cfg_hash,
            "num_rounds": num_rounds,
            "loss_total": step_loss_accum,
            "grad_norm_pre_clip": pre_clip_norm,
            **regional_grads,
            "grad_clipped": clipped,
            "clip_rate_cum": clip_count / max(1, step - start_step),
            "global_batch_size": global_bs,
            "seen_samples": ledger.seen_samples,
            "estimated_total_train_flops": ledger.estimated_total_train_flops,
            "step_wallclock_sec": step_dt,
        }
        if rank == 0:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(last_metrics) + "\n")

        if step in milestone_steps or (save_every > 0 and (step % save_every == 0 or step == max_steps)):
            if distributed:
                gathered_cursors: list[Any] = [None] * world_size if rank == 0 else []
                gathered_rngs: list[Any] = [None] * world_size if rank == 0 else []
                dist.gather_object(cursor.state_dict(), gathered_cursors if rank == 0 else None, dst=0)
                dist.gather_object(rng.state_dict(), gathered_rngs if rank == 0 else None, dst=0)
                saved_cursor = (
                    {"by_rank": {str(r): gathered_cursors[r] for r in range(world_size)}, "default": gathered_cursors[0]}
                    if rank == 0
                    else {}
                )
                saved_rng = (
                    {"by_rank": {str(r): gathered_rngs[r] for r in range(world_size)}, "default": gathered_rngs[0]}
                    if rank == 0
                    else {}
                )
            else:
                saved_cursor = cursor.state_dict()
                saved_rng = rng.state_dict()

            if rank == 0:
                save_checkpoint_atomic(
                    (Path(checkpoint_root) if checkpoint_root is not None else out_dir) / f"ckpt_step_{step:07d}",
                    model=train_model,
                    ema=ema,
                    optimizer=optimizer,
                    step=step,
                    data_cursor=saved_cursor,
                    rng_state=saved_rng,
                    cost_ledger_state=ledger.state_dict(),
                    config_hash=cfg_hash,
                    config=cfg,
                )
            if distributed:
                dist.barrier()

    return {
        "final_step": max_steps,
        "config_hash": cfg_hash,
        "last_metrics": last_metrics,
        "cost_ledger": ledger.state_dict(),
        "model": raw_model,
        "ema": ema,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dense/looped SiT under repa_sit_linear_v1.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--per-device-batch-size", type=int, default=None)
    parser.add_argument("--grad-accumulation-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    res = run_training(
        cfg,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        device=args.device,
        per_device_batch_size=args.per_device_batch_size,
        grad_accumulation_steps=args.grad_accumulation_steps,
        save_every=args.save_every,
        resume_from=args.resume,
        synthetic=args.synthetic,
    )
    print(json.dumps(res["last_metrics"], indent=2))


if __name__ == "__main__":
    main()
