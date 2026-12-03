"""Separated RNG streams, cross-rank round synchronization, and per-sample_id deterministic generation."""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import torch
import torch.distributed as dist

STREAM_OFFSETS = {
    "init": 1009,
    "data": 2017,
    "posterior": 3023,
    "diffusion": 4027,
    "dropout": 5039,
    "loop_r": 6047,
    "router": 7057,
}


def sample_id_to_seed(base_seed: int, sample_id: int | str, salt: str = "") -> int:
    """Deterministically map (base_seed, sample_id, salt) to a 63-bit positive integer seed."""
    key = f"{base_seed}:{sample_id}:{salt}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & ((1 << 63) - 1)


def deterministic_sample_class_and_noise(
    sample_ids: Sequence[int | str],
    *,
    base_seed: int,
    latent_shape: tuple[int, ...],
    num_classes: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate (labels, initial_noise) strictly as a function of each sample_id,
    independent of batching, world size, or GPU sharding."""
    labels: list[int] = []
    noises: list[torch.Tensor] = []
    for sid in sample_ids:
        g_cls = torch.Generator(device="cpu").manual_seed(sample_id_to_seed(base_seed, sid, "class"))
        cls_val = int(torch.randint(0, num_classes, (1,), generator=g_cls).item())
        labels.append(cls_val)

        g_noise = torch.Generator(device="cpu").manual_seed(sample_id_to_seed(base_seed, sid, "init_noise"))
        z = torch.randn(latent_shape, generator=g_noise, dtype=torch.float32)
        noises.append(z)

    y = torch.tensor(labels, dtype=torch.long, device=device)
    x = torch.stack(noises, dim=0).to(device=device, dtype=dtype)
    return y, x


def deterministic_sde_step_noise(
    sample_ids: Sequence[int | str],
    *,
    base_seed: int,
    step_idx: int,
    shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate per-sample, per-step SDE noise independent of sharding."""
    assert len(sample_ids) == shape[0]
    per_sample_shape = shape[1:]
    chunks = []
    for sid in sample_ids:
        g = torch.Generator(device="cpu").manual_seed(
            sample_id_to_seed(base_seed, sid, f"sde_step_{step_idx}")
        )
        chunks.append(torch.randn(per_sample_shape, generator=g, dtype=torch.float32))
    return torch.stack(chunks, dim=0).to(device=device, dtype=dtype)


class RNGStreams:
    """Manages independent CPU torch.Generator streams with full checkpoint state."""

    def __init__(self, base_seed: int, rank: int = 0):
        self.base_seed = int(base_seed)
        self.rank = int(rank)
        self._generators: dict[str, torch.Generator] = {}
        for name, offset in STREAM_OFFSETS.items():
            # `init` and `loop_r` are identical across ranks; data/diffusion/dropout vary by rank.
            rank_salt = 0 if name in {"init", "loop_r"} else (self.rank * 1000003)
            g = torch.Generator(device="cpu")
            g.manual_seed((self.base_seed + offset + rank_salt) & ((1 << 63) - 1))
            self._generators[name] = g

    def get(self, name: str) -> torch.Generator:
        if name not in self._generators:
            raise KeyError(f"Unknown RNG stream: {name!r}")
        return self._generators[name]

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_seed": self.base_seed,
            "rank": self.rank,
            "streams": {k: g.get_state() for k, g in self._generators.items()},
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for k, s in state["streams"].items():
            if k in self._generators:
                self._generators[k].set_state(s)
        if state.get("torch_cpu") is not None:
            torch.set_rng_state(state["torch_cpu"])
        if state.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])


def sample_training_rounds(
    values: Sequence[int],
    generator: torch.Generator,
    *,
    synchronized_across_ranks: bool = True,
    device: torch.device | str = "cpu",
) -> int:
    """Sample one round count R for an optimizer update and broadcast from rank 0 when distributed."""
    if len(values) == 1:
        return int(values[0])
    idx = int(torch.randint(0, len(values), (1,), generator=generator).item())
    r_val = int(values[idx])
    if synchronized_across_ranks and dist.is_available() and dist.is_initialized():
        t = torch.tensor([r_val], dtype=torch.long, device=device)
        dist.broadcast(t, src=0)
        r_val = int(t.item())
    return r_val
