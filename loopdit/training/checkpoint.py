"""Atomic checkpointing with unwrap_model, completed markers, and full resume state."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

COMPLETED_MARKER = "COMPLETED"
WEIGHTS_FILENAME = "checkpoint.pt"


def unwrap_model(model: nn.Module, accelerator: Any = None) -> nn.Module:
    if accelerator is not None and hasattr(accelerator, "unwrap_model"):
        model = accelerator.unwrap_model(model)
    while hasattr(model, "module") and isinstance(getattr(model, "module"), nn.Module):
        model = model.module
    return model


def is_checkpoint_complete(ckpt_dir: str | Path) -> bool:
    d = Path(ckpt_dir)
    return (d / WEIGHTS_FILENAME).is_file() and (d / COMPLETED_MARKER).is_file()


def save_checkpoint_atomic(
    ckpt_dir: str | Path,
    *,
    model: nn.Module,
    ema: Any,
    optimizer: torch.optim.Optimizer,
    step: int,
    data_cursor: dict[str, Any],
    rng_state: dict[str, Any],
    cost_ledger_state: dict[str, Any],
    config_hash: str,
    config: dict[str, Any],
    scaler: Optional[Any] = None,
    accelerator: Any = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically write checkpoint.pt and a COMPLETED marker so eval workers never read partial files."""
    target_dir = Path(ckpt_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_model = unwrap_model(model, accelerator=accelerator)

    payload: dict[str, Any] = {
        "schema_version": "loopdit_checkpoint_v1",
        "step": int(step),
        "config_hash": config_hash,
        "config": config,
        "model": raw_model.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "data_cursor": data_cursor,
        "rng": rng_state,
        "cost_ledger": cost_ledger_state,
        "extra": extra or {},
    }

    final_pt = target_dir / WEIGHTS_FILENAME
    tmp_pt = target_dir / f".{WEIGHTS_FILENAME}.tmp.{os.getpid()}"
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, final_pt)

    marker = target_dir / COMPLETED_MARKER
    tmp_marker = target_dir / f".{COMPLETED_MARKER}.tmp.{os.getpid()}"
    tmp_marker.write_text(
        json.dumps({"step": int(step), "config_hash": config_hash}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_marker, marker)
    return target_dir


def load_checkpoint(
    ckpt_dir: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    require_completed: bool = True,
) -> dict[str, Any]:
    d = Path(ckpt_dir)
    if require_completed and not is_checkpoint_complete(d):
        raise FileNotFoundError(
            f"Checkpoint directory {d} is incomplete (missing {WEIGHTS_FILENAME} or {COMPLETED_MARKER})"
        )
    return torch.load(d / WEIGHTS_FILENAME, map_location=map_location, weights_only=False)
