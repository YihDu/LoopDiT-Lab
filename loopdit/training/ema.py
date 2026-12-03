"""FP32 EMA shadow model with explicit buffer policy and DDP broadcast support."""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

VALID_BUFFER_POLICIES = {"copy", "average", "exclude"}


class EMAModel:
    """Maintains an FP32 exponential moving average of a model's parameters and buffers."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.9999,
        buffer_policy: str = "copy",
    ):
        if buffer_policy not in VALID_BUFFER_POLICIES:
            raise ValueError(f"Invalid buffer_policy {buffer_policy!r}; expected one of {VALID_BUFFER_POLICIES}")
        self.decay = float(decay)
        self.buffer_policy = buffer_policy
        self.num_updates = 0
        self.shadow = copy.deepcopy(model).to(dtype=torch.float32)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def sync_from_model(self, model: nn.Module, *, broadcast_from_rank0: bool = True) -> None:
        """Initialize/reset EMA shadow from model AFTER DDP model synchronization."""
        src_params = dict(model.named_parameters())
        for name, dst in self.shadow.named_parameters():
            dst.data.copy_(src_params[name].detach().to(device=dst.device, dtype=torch.float32))
        src_bufs = dict(model.named_buffers())
        for name, dst in self.shadow.named_buffers():
            if self.buffer_policy != "exclude":
                dst.data.copy_(src_bufs[name].detach().to(device=dst.device, dtype=dst.dtype))
        if broadcast_from_rank0 and dist.is_available() and dist.is_initialized():
            for p in self.shadow.parameters():
                dist.broadcast(p.data, src=0)
            for b in self.shadow.buffers():
                dist.broadcast(b.data, src=0)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Call ONLY at optimizer step boundaries (sync_gradients)."""
        self.num_updates += 1
        d = self.decay
        src_params = dict(model.named_parameters())
        for name, dst in self.shadow.named_parameters():
            src = src_params[name].detach().to(device=dst.device, dtype=torch.float32)
            dst.data.mul_(d).add_(src, alpha=1.0 - d)

        if self.buffer_policy == "exclude":
            return
        src_bufs = dict(model.named_buffers())
        for name, dst in self.shadow.named_buffers():
            src = src_bufs[name].detach().to(device=dst.device)
            if self.buffer_policy == "copy" or not dst.is_floating_point():
                dst.data.copy_(src.to(dtype=dst.dtype))
            elif self.buffer_policy == "average":
                dst.data.mul_(d).add_(src.to(dtype=dst.dtype), alpha=1.0 - d)

    def eval_model(self) -> nn.Module:
        self.shadow.eval()
        return self.shadow

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "buffer_policy": self.buffer_policy,
            "num_updates": self.num_updates,
            "shadow": self.shadow.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.buffer_policy = str(state["buffer_policy"])
        self.num_updates = int(state["num_updates"])
        self.shadow.load_state_dict(state["shadow"])
        self.shadow.eval()
