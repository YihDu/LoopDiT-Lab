"""Explicit sample_id manifest definitions and validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class ShardSpec:
    shard_index: int
    path: Path
    num_samples: int
    global_offset: int
    sample_id_prefix: str
    latents_key: str = "latents"
    class_key: str = "class_idx"


@dataclass(frozen=True)
class DatasetManifest:
    split: str
    cache_kind: str
    stored_shape: tuple[int, ...]
    latent_shape: tuple[int, ...]
    moments_layout: Optional[str]
    cache_is_scaled: bool
    latent_scale: float
    vae_repo: str
    vae_revision: str
    crop_version: str
    shards: tuple[ShardSpec, ...]
    sample_ids: Optional[tuple[str, ...]] = None

    @property
    def num_samples(self) -> int:
        return sum(s.num_samples for s in self.shards)

    def sample_id_for_index(self, idx: int) -> str:
        if self.sample_ids is not None:
            return self.sample_ids[idx]
        for s in self.shards:
            if s.global_offset <= idx < s.global_offset + s.num_samples:
                local_idx = idx - s.global_offset
                return f"{s.sample_id_prefix}-{local_idx:06d}"
        raise IndexError(f"Index {idx} out of range [0, {self.num_samples})")

    def locate(self, idx: int) -> tuple[ShardSpec, int]:
        for s in self.shards:
            if s.global_offset <= idx < s.global_offset + s.num_samples:
                return s, idx - s.global_offset
        raise IndexError(f"Index {idx} out of range [0, {self.num_samples})")


def load_manifest(assets_manifest_path: str | Path, split: str = "train") -> DatasetManifest:
    """Load DatasetManifest from `docs/ASSETS.json`."""
    p = Path(assets_manifest_path)
    raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    proto = raw["data_protocol"]
    splits = raw["splits"]

    if split == "train":
        train_info = splits["train"]
        shards = tuple(
            ShardSpec(
                shard_index=int(s["shard_index"]),
                path=Path(s["path"]),
                num_samples=int(s["num_samples"]),
                global_offset=int(s["global_offset"]),
                sample_id_prefix=str(s["sample_id_prefix"]),
            )
            for s in train_info["shards"]
        )
        return DatasetManifest(
            split="train",
            cache_kind=str(proto["cache_kind"]),
            stored_shape=tuple(int(x) for x in proto["stored_shape"]),
            latent_shape=tuple(int(x) for x in proto["latent_shape"]),
            moments_layout=proto.get("moments_layout"),
            cache_is_scaled=bool(proto["cache_is_scaled"]),
            latent_scale=float(proto["latent_scale"]),
            vae_repo=str(proto["vae_repo"]),
            vae_revision=str(proto["vae_revision"]),
            crop_version=str(proto["crop_version"]),
            shards=shards,
        )

    if split in {"val", "cal"}:
        sp = splits[split]
        latent_file = Path(sp["latent_file"])
        manifest_jsonl = Path(sp["manifest_path"])
        sample_ids: list[str] = []
        with manifest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sample_ids.append(f"imagenet-{split}-row{int(row['val_row_idx'])}-{int(row['sample_idx']):05d}")
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"Duplicate sample_ids detected in {manifest_jsonl}")
        shard = ShardSpec(
            shard_index=0,
            path=latent_file,
            num_samples=len(sample_ids),
            global_offset=0,
            sample_id_prefix=f"imagenet-{split}",
        )
        return DatasetManifest(
            split=split,
            cache_kind=str(proto["cache_kind"]),
            stored_shape=tuple(int(x) for x in proto["stored_shape"]),
            latent_shape=tuple(int(x) for x in proto["latent_shape"]),
            moments_layout=proto.get("moments_layout"),
            cache_is_scaled=bool(proto["cache_is_scaled"]),
            latent_scale=float(proto["latent_scale"]),
            vae_repo=str(proto["vae_repo"]),
            vae_revision=str(proto["vae_revision"]),
            crop_version=str(proto["crop_version"]),
            shards=(shard,),
            sample_ids=tuple(sample_ids),
        )

    raise ValueError(f"Unsupported split: {split!r}")
