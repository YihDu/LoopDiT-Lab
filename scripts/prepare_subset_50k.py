#!/usr/bin/env python3
"""Create a stratified 50,000-sample ImageNet-1K latent subset (50/class x 1000 classes)
for fast high-repetition multi-epoch crossover screening, plus resolved overnight base configs.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from loopdit.config import load_yaml, save_yaml

ROOT = Path(__file__).resolve().parents[1]
SUBSET_DIR = Path("/data/dyh/loopdit/datasets/imagenet1k_train_50k_subset")
SHARD0 = Path("/data/dyh/loopdit/datasets/imagenet1k_train/latents/train_shard_0_bf16.safetensors")
ASSETS_FULL = ROOT / "docs" / "ASSETS.json"


def build_50k_subset(per_class: int = 50, seed: int = 42) -> Path:
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    out_st = SUBSET_DIR / "train_50k_bf16.safetensors"
    out_assets = SUBSET_DIR / "ASSETS_50K.json"

    if not out_st.is_file():
        print(f"Loading {SHARD0} ...")
        data = load_file(str(SHARD0))
        latents = data["latents"]  # [N, 4, 32, 32] bf16
        labels = data["class_idx"].long()  # [N]

        g = torch.Generator().manual_seed(seed)
        selected_indices = []
        for cls in range(1000):
            cls_idx = torch.nonzero(labels == cls, as_tuple=False).squeeze(1)
            perm = cls_idx[torch.randperm(cls_idx.numel(), generator=g)]
            take = perm[:per_class]
            selected_indices.append(take)
        all_idx = torch.cat(selected_indices, dim=0)
        # Shuffle combined 50K deterministically
        all_idx = all_idx[torch.randperm(all_idx.numel(), generator=g)]

        sub_latents = latents[all_idx].contiguous()
        sub_labels = labels[all_idx].to(torch.int64).contiguous()
        save_file({"latents": sub_latents, "class_idx": sub_labels}, str(out_st))
        print(f"Saved {sub_latents.shape} ({sub_labels.unique().numel()} classes) -> {out_st}")
    else:
        print(f"Subset already exists: {out_st}")

    # Build ASSETS_50K.json matching docs/ASSETS.json schema
    full_assets = json.loads(ASSETS_FULL.read_text(encoding="utf-8"))
    sub_assets = copy.deepcopy(full_assets)
    sub_assets["splits"]["train"] = {
        "num_shards": 1,
        "num_samples": int(per_class * 1000),
        "shards": [
            {
                "shard_index": 0,
                "path": str(out_st),
                "size_bytes": out_st.stat().st_size,
                "num_samples": int(per_class * 1000),
                "global_offset": 0,
                "sample_id_prefix": "imagenet-train-50k-subset",
                "sidecar": {
                    "shard_id": 0,
                    "num_images": int(per_class * 1000),
                    "unique_classes": 1000,
                    "per_class": per_class,
                    "seed": seed,
                },
            }
        ],
    }
    out_assets.write_text(json.dumps(sub_assets, indent=2) + "\n", encoding="utf-8")

    # Write resolved base configs for overnight full & 50k runs
    ov_cfg_dir = ROOT / "configs" / "overnight"
    ov_cfg_dir.mkdir(parents=True, exist_ok=True)
    base = load_yaml(ROOT / "configs" / "base_setting.yaml")

    base_full = copy.deepcopy(base)
    base_full["paths"]["assets_manifest"] = str(ASSETS_FULL.resolve())
    save_yaml(base_full, ov_cfg_dir / "base_full.yaml")

    base_50k = copy.deepcopy(base)
    base_50k["paths"]["assets_manifest"] = str(out_assets.resolve())
    save_yaml(base_50k, ov_cfg_dir / "base_50k.yaml")
    print(f"Wrote {ov_cfg_dir / 'base_full.yaml'} and {ov_cfg_dir / 'base_50k.yaml'}")
    return out_assets


if __name__ == "__main__":
    build_50k_subset()
