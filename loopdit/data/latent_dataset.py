"""Teacher-off latent dataset supporting sampled_latent and posterior moments caches."""
from __future__ import annotations

import math
from typing import Any, Optional

import torch
from safetensors import safe_open
from torch.utils.data import Dataset

from loopdit.data.manifest import DatasetManifest


def decode_cached_latent(
    raw_tensor: torch.Tensor,
    *,
    cache_kind: str,
    stored_shape: tuple[int, ...],
    latent_shape: tuple[int, ...],
    moments_layout: Optional[str],
    cache_is_scaled: bool,
    latent_scale: float,
    posterior_noise: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Convert a stored cache tensor into a scaled model-ready latent tensor.

    Enforces exact shape & scaling contracts:
    - Never reshapes 8-channel posterior moments into 4-channel latents.
    - Never double-applies `latent_scale` when `cache_is_scaled=True`.
    - Never multiplies logvar by `latent_scale` (uses +2*log(scale) if transforming logvar).
    """
    if tuple(raw_tensor.shape[-len(stored_shape):]) != tuple(stored_shape):
        raise ValueError(
            f"Stored tensor trailing shape {tuple(raw_tensor.shape[-len(stored_shape):])} "
            f"does not match manifest stored_shape {tuple(stored_shape)}"
        )

    x = raw_tensor.float()
    if cache_kind == "sampled_latent":
        if tuple(stored_shape) != tuple(latent_shape):
            raise ValueError(f"sampled_latent expects stored_shape == latent_shape ({stored_shape} != {latent_shape})")
        return x if cache_is_scaled else (x * float(latent_scale))

    c = int(latent_shape[0])
    if cache_kind == "posterior_mean_std":
        if moments_layout != "channel_concat_mean_std":
            raise ValueError(f"Unsupported moments_layout for posterior_mean_std: {moments_layout!r}")
        mean, std = torch.split(x, c, dim=-3)
        eps = (
            posterior_noise.to(device=mean.device, dtype=mean.dtype)
            if posterior_noise is not None
            else torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        )
        z = mean + std * eps
        return z if cache_is_scaled else (z * float(latent_scale))

    if cache_kind == "posterior_mean_logvar":
        if moments_layout != "channel_concat_mean_logvar":
            raise ValueError(f"Unsupported moments_layout for posterior_mean_logvar: {moments_layout!r}")
        mean, logvar = torch.split(x, c, dim=-3)
        std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        eps = (
            posterior_noise.to(device=mean.device, dtype=mean.dtype)
            if posterior_noise is not None
            else torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        )
        z = mean + std * eps
        if cache_is_scaled:
            # Stored mean was already scaled by s and logvar already shifted by +2*log(s).
            return z
        return z * float(latent_scale)

    raise ValueError(f"Unsupported cache_kind: {cache_kind!r}")


def scale_posterior_moments(
    mean: torch.Tensor,
    second: torch.Tensor,
    *,
    kind: str,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale posterior parameters consistently (mean*s, std*s or logvar + 2*log(s))."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    if kind == "posterior_mean_std":
        return mean * scale, second * scale
    if kind == "posterior_mean_logvar":
        return mean * scale, second + 2.0 * math.log(scale)
    raise ValueError(f"Unsupported posterior moments kind: {kind!r}")


class LatentShardDataset(Dataset):
    """Alignment-off dataset reading only (latent, class_id, sample_id) from safetensors shards."""

    def __init__(self, manifest: DatasetManifest, *, dtype: torch.dtype = torch.float32):
        self.manifest = manifest
        self.dtype = dtype
        self._handles: dict[int, Any] = {}

    def _get_handle(self, shard_index: int, path) -> Any:
        if shard_index not in self._handles:
            self._handles[shard_index] = safe_open(str(path), framework="pt", device="cpu")
        return self._handles[shard_index]

    def __len__(self) -> int:
        return self.manifest.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shard, local_idx = self.manifest.locate(idx)
        handle = self._get_handle(shard.shard_index, shard.path)
        raw_latent = handle.get_slice(shard.latents_key)[local_idx]
        class_id = int(handle.get_slice(shard.class_key)[local_idx].item())
        latent = decode_cached_latent(
            raw_latent,
            cache_kind=self.manifest.cache_kind,
            stored_shape=self.manifest.stored_shape,
            latent_shape=self.manifest.latent_shape,
            moments_layout=self.manifest.moments_layout,
            cache_is_scaled=self.manifest.cache_is_scaled,
            latent_scale=self.manifest.latent_scale,
        ).to(self.dtype)
        return {
            "latent": latent,
            "class_id": torch.tensor(class_id, dtype=torch.long),
            "sample_id": self.manifest.sample_id_for_index(idx),
        }

    def close(self) -> None:
        self._handles.clear()
